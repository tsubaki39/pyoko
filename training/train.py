#!/usr/bin/env python3
"""Train the 150×96×48×8 causal EMA-CMN student on aligned Mandarin and Japanese PCM."""
import argparse
import ctypes
import hashlib
import io
import json
import math
import os
import shutil
import struct
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
import torchaudio
from scipy.ndimage import median_filter, uniform_filter1d
from scipy.signal import resample_poly
from torch import nn
from transformers import AutoTokenizer, WhisperFeatureExtractor, WhisperModel

from hub import (
    AITUBER_JA,
    CSEMOTIONS_ZH,
    CV8_JA,
    FLEURS,
    JAPANESE_TEACHER,
    LANGUAGES,
    PHONE_TEACHER,
    THCHS,
    THCHS_TRAIN,
    THCHS_VALIDATION,
    WHISPER,
)
from phones import (
    JapanesePhoneTeacher,
    MandarinG2P,
    MandarinPhoneTeacher,
    japanese_pronunciation,
    labeled_phones,
    select_device,
)

RATE = 16_000
FEATURES = 30
STRIDED_LAGS = (6, 4, 2, 1, 0)
INPUTS = FEATURES * len(STRIDED_LAGS)
HIDDEN1 = 96
HIDDEN2 = 48
OUTPUTS = 8
VOWELS = "aiueo"
SEED = 1729
TIMED_DATA = ("thchs30", "csemotions_zh", "cv8_ja", "aituber_ja")
HELD_OUT_DATA = ("ja_phone_ctc",)
CSEMOTIONS_VAL_SPEAKERS = frozenset({"female005", "male004"})
CV8_VAL_RESERVE = 600
FEATURE_ARRAYS = ("x", "vowel", "confidence", "controls", "closure_mask")
CACHE_VERSION = 5


def default_library_path():
    if os.name == "nt":
        name = "pyoko_c.dll"
    elif sys.platform == "darwin":
        name = "libpyoko_c.dylib"
    else:
        name = "libpyoko_c.so"
    return Path("target/release") / name


class RustFrontend:
    """Calls pyoko-c directly via ctypes as the single source of truth for DSP and EMA-CMVN."""

    def __init__(self, library_path):
        resolved = Path(library_path).resolve()
        if not resolved.is_file():
            raise FileNotFoundError(
                f"missing {resolved}; run `cargo build -p pyoko-c --release` first"
            )
        self.lib = ctypes.CDLL(str(resolved))
        self.lib.pyoko_extract_features.argtypes = [
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
        ]
        self.lib.pyoko_extract_features.restype = ctypes.c_ssize_t
        self.lib.pyoko_ema_strided.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
        ]
        self.lib.pyoko_ema_strided.restype = ctypes.c_int32
        self.lib.pyoko_dsp_vowels.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint8),
        ]
        self.lib.pyoko_dsp_vowels.restype = ctypes.c_int32
        self.lib.pyoko_create_with_weights.argtypes = [
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_size_t,
            ctypes.c_uint32,
        ]
        self.lib.pyoko_create_with_weights.restype = ctypes.c_void_p
        self.lib.pyoko_destroy.argtypes = [ctypes.c_void_p]
        self.lib.pyoko_destroy.restype = None

    def extract_features(self, audio, sample_rate=RATE):
        pcm = np.ascontiguousarray(audio, dtype=np.float32)
        rows = len(pcm) // (sample_rate // 100)
        if rows == 0:
            return np.empty((0, FEATURES), dtype=np.float32)
        out = np.empty((rows, FEATURES), dtype=np.float32)
        written = self.lib.pyoko_extract_features(
            sample_rate,
            pcm.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            len(pcm),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            rows,
        )
        if written < 0:
            raise RuntimeError("pyoko_extract_features failed")
        return out[:written]

    def ema_strided(self, raw_x, lengths):
        total = len(raw_x)
        out = np.empty((total, INPUTS), dtype=np.float32)
        cursor = 0
        for length in lengths:
            n = int(length)
            if n == 0:
                continue
            seg = np.ascontiguousarray(raw_x[cursor:cursor + n], dtype=np.float32)
            dst = out[cursor:cursor + n]
            rc = self.lib.pyoko_ema_strided(
                seg.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                n,
                dst.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                dst.size,
            )
            if rc != 0:
                raise RuntimeError("pyoko_ema_strided failed")
            cursor += n
        return out

    def dsp_vowels(self, raw_x):
        if len(raw_x) == 0:
            return np.empty((0,), dtype=np.uint8)
        arr = np.ascontiguousarray(raw_x, dtype=np.float32)
        out = np.empty((len(arr),), dtype=np.uint8)
        rc = self.lib.pyoko_dsp_vowels(
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            len(arr),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        )
        if rc != 0:
            raise RuntimeError("pyoko_dsp_vowels failed")
        return out

    def verify_weights(self, payload):
        buf = (ctypes.c_uint8 * len(payload)).from_buffer_copy(payload)
        handle = self.lib.pyoko_create_with_weights(RATE, buf, len(payload), 0)
        if not handle:
            raise RuntimeError("pyoko_create_with_weights rejected trained PYK2 payload")
        self.lib.pyoko_destroy(handle)


def pronunciation(text, lang, mandarin):
    """Return reference character spans and their sequences of mouth gestures."""
    if lang == "cmn_hans_cn":
        return mandarin.pronunciation(text)
    return japanese_pronunciation(text)


def token_boundaries(scores):
    """Find a monotone maximum-attention path from first token to last."""
    tokens, bins = scores.shape
    if bins <= 1 or tokens <= 1:
        return np.zeros(tokens, dtype=np.int32)
    values = np.full((tokens + 1, bins + 1), -np.inf, dtype=np.float32)
    moves = np.zeros((tokens + 1, bins + 1), dtype=np.uint8)
    values[0, 0] = 0
    rows = np.arange(1, min(tokens, bins) + 1)
    for diagonal in range(2, tokens + bins + 1):
        valid = np.arange(max(1, diagonal - bins), min(tokens, diagonal - 1) + 1)
        times = diagonal - valid
        paths = np.stack((values[valid - 1, times - 1], values[valid, times - 1], values[valid - 1, times]))
        choice = paths.argmax(axis=0)
        moves[valid, times] = choice
        values[valid, times] = paths[choice, rows[:len(valid)] - 1] + scores[valid - 1, times - 1]
    output = np.full(tokens, bins - 1, dtype=np.int32)
    token, time = tokens, bins
    while token and time:
        output[token - 1] = time - 1
        move = moves[token, time]
        token -= move != 1
        time -= move != 2
    return output


def timed_visemes(reading, offsets, times):
    spans = []
    for start, end, shapes in reading:
        covering = [i for i, (a, b) in enumerate(offsets) if a < end and b > start]
        if not covering:
            continue
        begin, finish = times[covering[0]], times[covering[-1] + 1]
        covered_start = min(offsets[i][0] for i in covering)
        covered_end = max(offsets[i][1] for i in covering)
        width = max(1, covered_end - covered_start)
        lower = begin + (finish - begin) * (max(start, covered_start) - covered_start) / width
        upper = begin + (finish - begin) * (min(end, covered_end) - covered_start) / width
        for i, shape in enumerate(shapes):
            spans.append((lower + (upper - lower) * i / len(shapes),
                          lower + (upper - lower) * (i + 1) / len(shapes), shape))
    return spans


class Aligner:
    def __init__(self, directory, device=None, data_dir=None):
        self.device = device if device is not None else select_device()
        self.extract = WhisperFeatureExtractor.from_pretrained(directory, local_files_only=True)
        self.tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True, use_fast=True)
        self.model = (
            WhisperModel.from_pretrained(directory, local_files_only=True, attn_implementation="eager")
            .eval()
            .to(self.device)
        )
        config = json.loads((directory / "generation_config.json").read_text(encoding="utf-8"))
        self.heads = config["alignment_heads"]
        self.prefix = {lang: [self.model.config.decoder_start_token_id, config["lang_to_id"][f"<|{lang}|>"],
                              config["task_to_id"]["transcribe"], config["no_timestamps_token_id"]]
                       for lang in ("zh", "ja")}
        resolved_data = Path(data_dir) if data_dir is not None else Path(directory).parent
        if not (resolved_data / "g2pw" / "version").is_file():
            resolved_data = Path("training/data")
        self.mandarin = MandarinG2P(resolved_data)

    @torch.inference_mode()
    def __call__(self, audio, text, language):
        encoded = self.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        tokens, offsets = encoded.input_ids, encoded.offset_mapping
        if not tokens or len(tokens) > 220:
            return []
        prompt = self.prefix["ja" if language == "ja_jp" else "zh"]
        features = self.extract(audio, sampling_rate=RATE, return_tensors="pt").input_features.to(self.device)
        decoder_ids = torch.tensor([prompt + tokens], device=self.device)
        out = self.model(input_features=features, decoder_input_ids=decoder_ids,
                         output_attentions=True, use_cache=False)
        frames = min(features.shape[-1] // 2, math.ceil(len(audio) / 320))
        weights = torch.stack([out.cross_attentions[layer][0, head, len(prompt) - 1:, :frames].cpu()
                               for layer, head in self.heads])
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        weights = (weights - weights.mean(dim=-2, keepdim=True)) / weights.std(dim=-2, keepdim=True).clamp_min(1e-6)
        smooth = median_filter(weights.numpy(), size=(1, 1, 5)).mean(axis=0)
        times = token_boundaries(smooth) * 0.02
        return timed_visemes(pronunciation(text, language, self.mandarin), offsets, times)


def labels(features, spans):
    level, crossings, periodic, delta, high, drop = features[:, 24:].T
    activity = np.clip((level - 0.16) * 2.3, 0, 1)
    local = uniform_filter1d(level, size=31, mode="nearest")
    closure = np.zeros(len(features), dtype=np.float32)
    closure_mask = np.where((activity > 0.15) | (drop > 0.20), 1.0, 0.25).astype(np.float32)
    accent = np.clip((level - local) * 4 + np.maximum(delta, 0) * 2 + periodic * 0.20, 0, 1)
    noise = (crossings + high * 3) * (1 - periodic)
    breath = np.clip((noise - 0.05) * 3, 0, 1) * np.clip(1.5 - activity * 1.75, 0, 1)
    target = np.full(len(features), -1, dtype=np.int64)
    confidence = np.zeros(len(features), dtype=np.float32)
    # A trailing Hann spectrum centers 12.5 ms behind the tick endpoint.
    seconds = (np.arange(len(features)) + 1) * 0.01 - 0.0125
    for start, end, shape in spans:
        duration = end - start
        if duration < 0.025:
            continue
        center = (start + end) / 2
        distance = np.abs(seconds - center) / duration
        if shape == "closed":
            closed_hit = distance < 0.50
            closure[closed_hit] = 1.0
            closure_mask[closed_hit] = 1.0
        else:
            valid = (distance < 0.38) & (activity > 0.26) & (periodic > 0.42)
            score = (1.0 - np.minimum(1.0, distance * 2)) * periodic
            take = valid & (score > confidence)
            target[take] = VOWELS.index(shape)
            confidence[take] = score[take]
    control = np.stack((closure, accent, breath), axis=1).astype(np.float32)
    return features.astype(np.float32, copy=False), target, confidence, control, closure_mask


def read_audio(raw):
    audio, rate = sf.read(io.BytesIO(raw["bytes"]), dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if rate != RATE:
        divisor = math.gcd(rate, RATE)
        audio = resample_poly(audio, RATE // divisor, rate // divisor)
    return audio


def extract_examples(sources, columns, extract, align, limit, rng, status, keep=None, allowed_rows=None):
    files = [pq.ParquetFile(path) for path in sources]
    chunks = []
    offset = 0
    for file_idx, parquet in enumerate(files):
        for group_idx in range(parquet.num_row_groups):
            chunks.append((file_idx, group_idx, offset))
            offset += parquet.metadata.row_group(group_idx).num_rows
    rows = []
    for chunk_idx in rng.permutation(len(chunks)):
        file_idx, group_idx, base_row = chunks[int(chunk_idx)]
        batch = files[file_idx].read_row_group(group_idx, columns=columns)
        for index in rng.permutation(len(batch)):
            local_idx = int(index)
            if allowed_rows is not None and (base_row + local_idx) not in allowed_rows:
                continue
            row = {name: batch[name][local_idx].as_py() for name in columns}
            if keep is not None and not keep(row):
                continue
            audio = read_audio(row["audio"])
            if not RATE * 0.3 <= len(audio) <= RATE * 24:
                continue
            item = labels(extract(audio), align(row, audio))
            if (item[1] >= 0).sum() < 10:
                continue
            rows.append(item)
            if len(rows) % 50 == 0:
                print(f"{status}: {len(rows)}/{limit}", flush=True)
            if len(rows) == limit:
                return rows
    raise RuntimeError(f"only {len(rows)} suitable samples in {sources} (requested {limit})")


def prepare(args, device, rust, validation_only=False):
    splits = (("validation", args.validation_count),) if validation_only else (
        ("train", args.train_count), ("validation", args.validation_count)
    )
    files = [args.output / f"{language}-{split}.npz" for language in LANGUAGES for split, _ in splits]
    limits = [limit for _ in LANGUAGES for _, limit in splits]
    if all(cache_matches(path, count) for path, count in zip(files, limits)):
        print("Using the prepared Whisper features", flush=True)
        return
    rng = np.random.default_rng(SEED)
    align = Aligner(args.data / "whisper-tiny", device=device, data_dir=args.data)
    for language in LANGUAGES:
        for split, limit in splits:
            cache = args.output / f"{language}-{split}.npz"
            if cache_matches(cache, limit):
                print(f"Using {cache}", flush=True)
                continue
            source = args.data / f"fleurs/{language}/{split}/0000.parquet"

            def align_reference(row, audio):
                text = row["transcription"]
                return align(audio, text, language) if text else []

            rows = extract_examples([source], ["audio", "transcription"], rust.extract_features,
                                    align_reference, limit, rng, f"{language} {split}")
            save_features(cache, rows)


def save_features(cache, rows):
    lengths = np.array([len(row[0]) for row in rows], dtype=np.int32)
    arrays = dict(zip(FEATURE_ARRAYS, map(np.concatenate, zip(*rows))))
    temporary = cache.with_suffix(".tmp.npz")
    np.savez_compressed(
        temporary,
        **arrays,
        lengths=lengths,
        utterances=len(rows),
        version=CACHE_VERSION,
    )
    temporary.replace(cache)
    print(f"Saved {cache} with {len(arrays['vowel'])} frames", flush=True)


def cache_matches(path, count):
    if not path.exists():
        return False
    with np.load(path) as data:
        return (
            "version" in data
            and int(data["version"]) == CACHE_VERSION
            and int(data["utterances"]) == count
        )


def _cv8_split_rows(cv8_path, reserve_val):
    total = pq.ParquetFile(cv8_path).metadata.num_rows
    perm = np.random.default_rng(SEED + 30).permutation(total)
    return {
        "validation": frozenset(perm[:reserve_val].tolist()),
        "train": frozenset(perm[reserve_val:].tolist()),
    }


def prepare_timed(args, device, rust):
    japanese = None
    mandarin = None
    cv8_path = args.data / "cv8_ja/data/test-00000-of-00001.parquet"
    cv8_rows = None
    specs = (
        ("thchs30", (("train", args.thchs_count), ("validation", args.phone_validation_count))),
        ("csemotions_zh", (("train", args.csemotions_count), ("validation", args.rich_validation_count))),
        ("cv8_ja", (("train", args.cv8_count), ("validation", args.rich_validation_count))),
        ("aituber_ja", (("train", args.aituber_count), ("validation", args.rich_validation_count))),
        ("ja_phone_ctc", (("validation", args.phone_validation_count),)),
    )
    for data_index, (corpus, split_limits) in enumerate(specs):
        for split_index, (split, limit) in enumerate(split_limits):
            cache = args.output / f"{corpus}-{split}.npz"
            if cache_matches(cache, limit):
                print(f"Using {cache}", flush=True)
                continue
            keep = None
            allowed_rows = None
            if corpus == "thchs30":
                sources = [args.data / "thchs30" / (THCHS_TRAIN if split == "train" else THCHS_VALIDATION)]
                columns = ["audio", "phones", "phone_starts", "phone_ends"]
                align = lambda row, _: labeled_phones(row)
            elif corpus == "csemotions_zh":
                sources = sorted((args.data / "csemotions/data").glob("*.parquet"))
                columns = ["audio", "text", "speaker"]
                want_val = split == "validation"
                keep = lambda row, want_val=want_val: bool(row["text"]) and (
                    (row["speaker"] in CSEMOTIONS_VAL_SPEAKERS) == want_val
                )
                if mandarin is None:
                    mandarin = MandarinPhoneTeacher(
                        args.data / "phone-teacher", data_dir=args.data, device=device
                    )
                align = lambda row, audio, strict=(split == "train"): mandarin.align(
                    audio, row["text"], strict=strict
                )
            elif corpus == "cv8_ja":
                if cv8_rows is None:
                    cv8_rows = _cv8_split_rows(cv8_path, CV8_VAL_RESERVE)
                sources = [cv8_path]
                columns = ["audio", "transcription"]
                allowed_rows = cv8_rows[split]
                keep = lambda row: bool(row["transcription"])
                if japanese is None:
                    japanese = JapanesePhoneTeacher(args.data / "japanese-hubert-v2", device=device)
                align = lambda row, audio, strict=(split == "train"): japanese.align(
                    audio, row["transcription"], strict=strict
                )
            elif corpus == "aituber_ja":
                sources = sorted((args.data / "aituber_ja/data").glob("*.parquet"))
                columns = ["audio", "utterance_text", "utterance_category", "persona_index"]
                want_val = split == "validation"
                keep = lambda row, want_val=want_val: (
                    row["utterance_category"] != "reference"
                    and bool(row["utterance_text"])
                    and ((row["persona_index"] % 6 == 0) == want_val)
                )
                if japanese is None:
                    japanese = JapanesePhoneTeacher(args.data / "japanese-hubert-v2", device=device)
                align = lambda row, audio, strict=(split == "train"): japanese.align(
                    audio, row["utterance_text"], strict=strict
                )
            else:
                sources = [args.data / f"fleurs/ja_jp/{split}/0000.parquet"]
                columns = ["audio", "transcription"]
                if japanese is None:
                    japanese = JapanesePhoneTeacher(args.data / "japanese-hubert-v2", device=device)

                def align(row, audio):
                    text = row["transcription"]
                    return japanese.align(audio, text, strict=False) if text else japanese(audio)

            rng = np.random.default_rng(SEED + 10 + data_index * 2 + split_index)
            rows = extract_examples(
                sources, columns, rust.extract_features, align, limit, rng, f"{corpus} {split}",
                keep=keep, allowed_rows=allowed_rows,
            )
            save_features(cache, rows)


def training_arrays(data, name, rust):
    raw_x, y, confidence, controls, closure_mask = [data[key] for key in FEATURE_ARRAYS]
    x = rust.ema_strided(raw_x, data["lengths"])
    if name in LANGUAGES:
        closure_mask = closure_mask * 0.15
    return x, y, confidence, controls, closure_mask


def pearson(a, b):
    a_c = a - a.mean()
    b_c = b - b.mean()
    denom = float(np.sqrt((a_c * a_c).sum() * (b_c * b_c).sum()))
    return float((a_c * b_c).sum() / denom) if denom > 1e-8 else 0.0


def train(args, device, rust):
    torch.manual_seed(SEED)
    train_corpora = LANGUAGES if args.weak_only else TIMED_DATA
    eval_corpora = LANGUAGES if args.weak_only else TIMED_DATA + HELD_OUT_DATA + LANGUAGES
    train_data = {name: np.load(args.output / f"{name}-train.npz") for name in train_corpora}
    arrays = [training_arrays(data, name, rust) for name, data in train_data.items()]
    x_np, y_np, conf_np, ctrl_np, cmask_np = map(np.concatenate, zip(*arrays))
    del arrays
    if not args.weak_only:
        corpus_weights = {
            "thchs30": 0.80,
            "csemotions_zh": 0.98,
            "cv8_ja": 1.45,
            "aituber_ja": 1.65,
        }
        mandarin_e_scales = {
            "thchs30": 0.74,
            "csemotions_zh": 0.85,
        }
        cursor = 0
        for name, data in train_data.items():
            length = len(data["vowel"])
            sl = slice(cursor, cursor + length)
            conf_np[sl] *= corpus_weights[name]
            if (e_scale := mandarin_e_scales.get(name)) is not None:
                conf_np[sl][y_np[sl] == 3] *= e_scale
            mass = float(conf_np[sl].sum())
            valid = int((y_np[sl] >= 0).sum())
            print(f"Corpus {name:14s}: frames={length:6d}, valid_vowels={valid:6d}, weight_mass={mass:9.1f}", flush=True)
            cursor += length

    x = torch.from_numpy(x_np).to(device)
    y = torch.from_numpy(y_np).to(device)
    confidence = torch.from_numpy(conf_np).to(device)
    controls = torch.from_numpy(ctrl_np).to(device)
    closure_mask = torch.from_numpy(cmask_np).to(device)

    pos_cl = float(((ctrl_np[:, 0] > 0.8) * cmask_np).sum())
    neg_cl = float(((ctrl_np[:, 0] <= 0.8) * cmask_np).sum())
    cl_pos_weight = torch.tensor([min(8.0, max(1.8, neg_cl / max(1.0, pos_cl) * 0.30))], device=device)
    ctrl_pos_weight = torch.tensor([1.1, 1.7], device=device)

    network = nn.Sequential(
        nn.Linear(INPUTS, HIDDEN1),
        nn.ReLU(),
        nn.Linear(HIDDEN1, HIDDEN2),
        nn.ReLU(),
        nn.Linear(HIDDEN2, OUTPUTS),
    ).to(device)
    batch_size = 16384 if device.type != "cpu" else 2048
    lr = 0.006 if device.type != "cpu" else 0.004
    optimizer = torch.optim.AdamW(network.parameters(), lr=lr, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=0.0003)

    for epoch in range(args.epochs):
        network.train()
        running = 0.0
        for index in torch.randperm(len(x), device=device).split(batch_size):
            pred = network(x[index])
            vowel = nn.functional.cross_entropy(
                pred[:, :5], y[index], ignore_index=-1, reduction="none"
            )
            reliability = confidence[index]
            loss = (vowel * reliability).sum() / reliability.sum().clamp_min(1.0)

            cl_loss = nn.functional.binary_cross_entropy_with_logits(
                pred[:, 5:6], controls[index, 0:1], pos_weight=cl_pos_weight, reduction="none"
            ).squeeze(1)
            cm = closure_mask[index]
            loss = loss + 0.45 * (cl_loss * cm).sum() / cm.sum().clamp_min(1.0)

            ab_loss = nn.functional.binary_cross_entropy_with_logits(
                pred[:, 6:], controls[index, 1:], pos_weight=ctrl_pos_weight
            )
            loss = loss + 0.40 * ab_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running += loss.item() * len(index)
        schedule.step()
        if epoch % 5 == 0 or epoch + 1 == args.epochs:
            print(f"Epoch {epoch + 1}/{args.epochs}, loss {running / len(x):.4f}", flush=True)

    network.eval()
    metrics = {
        "seed": SEED,
        "epochs": args.epochs,
        "format": "PYK2",
        "architecture": [INPUTS, HIDDEN1, HIDDEN2, OUTPUTS],
        "strided_lags": list(STRIDED_LAGS),
        "fleurs_revision": args.fleurs_revision,
        "whisper_revision": WHISPER,
        "device": str(device),
        "validation": {},
        "tool_versions": {
            "torch": torch.__version__,
            "torchaudio": torchaudio.__version__,
            "numpy": np.__version__,
        },
    }
    if not args.weak_only:
        metrics["thchs30_revision"] = THCHS
        metrics["csemotions_revision"] = CSEMOTIONS_ZH
        metrics["cv8_ja_revision"] = CV8_JA
        metrics["aituber_ja_revision"] = AITUBER_JA
        metrics["japanese_ctc_revision"] = JAPANESE_TEACHER
        metrics["mandarin_ctc_revision"] = PHONE_TEACHER
        metrics["alignment"] = "symmetric_torchaudio_forced_align"
    metrics["normalization"] = "ema_cmvn"
    metrics["weight_layout"] = "col_broadcast"

    cpu_net = network.cpu()
    with torch.inference_mode():
        for name in eval_corpora:
            data = np.load(args.output / f"{name}-validation.npz")
            x_validation, y_validation, _, ctrl_val, _ = training_arrays(data, name, rust)
            selected = y_validation >= 0
            actual = y_validation[selected]
            pred = cpu_net(torch.from_numpy(x_validation)).numpy()
            predicted = pred[selected, :5].argmax(axis=1)
            dsp_pred = rust.dsp_vowels(data["x"][selected])
            matrix = np.bincount(actual * 5 + predicted, minlength=25).reshape(5, 5)

            cl_prob = 1.0 / (1.0 + np.exp(-pred[:, 5]))
            cl_true = ctrl_val[:, 0] > 0.8
            cl_pred = (cl_prob > 0.5) & (data["x"][:, 24] > 0.12)
            tp = int((cl_true & cl_pred).sum())
            fp = int((~cl_true & cl_pred).sum())
            fn = int((cl_true & ~cl_pred).sum())
            prec = tp / max(1, tp + fp)
            rec = tp / max(1, tp + fn)
            f1 = 2 * tp / max(1, 2 * tp + fp + fn)

            acc_prob = 1.0 / (1.0 + np.exp(-pred[:, 6]))
            br_prob = 1.0 / (1.0 + np.exp(-pred[:, 7]))
            metrics["validation"][name] = {
                "training_utterances": int(train_data[name]["utterances"]) if name in train_data else 0,
                "validation_utterances": int(data["utterances"]),
                "vowel_frames": int(selected.sum()),
                "accuracy": float((actual == predicted).mean()),
                "dsp_baseline_accuracy": float((actual == dsp_pred).mean()),
                "majority_class_accuracy": float(np.bincount(actual).max() / len(actual)),
                "confusion_aiueo": matrix.tolist(),
                "closure_precision": float(prec),
                "closure_recall": float(rec),
                "closure_f1": float(f1),
                "accent_corr": pearson(acc_prob, ctrl_val[:, 1]),
                "breath_corr": pearson(br_prob, ctrl_val[:, 2]),
            }

    tensors = [
        cpu_net[0].weight.t().contiguous(), cpu_net[0].bias,
        cpu_net[2].weight.t().contiguous(), cpu_net[2].bias,
        cpu_net[4].weight.t().contiguous(), cpu_net[4].bias,
    ]
    payload = struct.pack("<4s4H", b"PYK2", INPUTS, HIDDEN1, HIDDEN2, OUTPUTS)
    payload += b"".join(t.detach().numpy().astype("<f4", copy=False).tobytes() for t in tensors)
    rust.verify_weights(payload)
    (args.output / "acoustic.pyk").write_bytes(payload)
    metrics["sha256"] = hashlib.sha256(payload).hexdigest()
    (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    card = (Path(__file__).parent / "model-card.md").read_text(encoding="utf-8")
    (args.output / "README.md").write_text(card, encoding="utf-8")
    for name in ("LICENSE-MIT", "LICENSE-APACHE"):
        shutil.copyfile(Path(__file__).resolve().parents[1] / name, args.output / name)
    print(json.dumps(metrics, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("training/data"))
    parser.add_argument("--output", type=Path, default=Path("training/runs/fleurs"))
    parser.add_argument("--lib", type=Path, default=default_library_path(),
                        help="path to built pyoko_c shared library")
    parser.add_argument("--train-count", type=int, default=600, help="utterances per Whisper language (--weak-only)")
    parser.add_argument("--validation-count", type=int, default=128, help="validation utterances per FLEURS language")
    parser.add_argument("--thchs-count", type=int, default=1800, help="training utterances for THCHS-30")
    parser.add_argument("--csemotions-count", type=int, default=2800, help="training utterances for CSEMOTIONS")
    parser.add_argument("--cv8-count", type=int, default=3400, help="training utterances for Common Voice 8.0 JA")
    parser.add_argument("--aituber-count", type=int, default=2600, help="training utterances for AItuber Persona Voices JA")
    parser.add_argument("--phone-validation-count", type=int, default=160, help="validation utterances for THCHS-30 & FLEURS JA CTC")
    parser.add_argument("--rich-validation-count", type=int, default=450, help="validation utterances for CSEMOTIONS, CV8 JA, and AItuber JA")
    parser.add_argument("--weak-only", action="store_true", help="use only Whisper-aligned FLEURS")
    parser.add_argument("--epochs", type=int, default=52)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--fleurs-revision", default=FLEURS)
    parser.add_argument("--train-only", action="store_true", help="reuse the prepared .npz files")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if min(
        args.train_count, args.validation_count, args.thchs_count,
        args.csemotions_count, args.cv8_count, args.aituber_count,
        args.phone_validation_count, args.rich_validation_count,
        args.epochs, args.threads,
    ) < 1:
        parser.error("sample counts, epochs and threads must be positive")
    if args.train_only and args.prepare_only:
        parser.error("select at most one stage override")
    torch.set_num_threads(args.threads)
    device = select_device(args.device)
    rust = RustFrontend(args.lib)
    print(f"Using training device: {device}", flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    if not args.train_only:
        prepare(args, device, rust, validation_only=not args.weak_only)
        if not args.weak_only:
            prepare_timed(args, device, rust)
    if not args.prepare_only:
        train(args, device, rust)


if __name__ == "__main__":
    main()
