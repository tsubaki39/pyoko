#!/usr/bin/env python3
"""Train the 54-D Log-Mel+Cepstral Causal TCN (PYK4) student on Mandarin and Japanese PCM."""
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
from scipy.ndimage import maximum_filter1d, median_filter, uniform_filter1d
from scipy.signal import resample_poly
from torch import nn
from transformers import AutoTokenizer, WhisperFeatureExtractor, WhisperModel

from hub import (
    AITUBER_JA,
    CSEMOTIONS_ZH,
    CV8_JA,
    CV17_ZH,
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
BANDS = 32
CEPSTRAL = 16
SCALARS = 6
FEATURES = BANDS + CEPSTRAL + SCALARS
TCN_CHANNELS = 160
TCN_BLOCKS = 5
TCN_KERNEL = 3
TCN_DILATIONS = (1, 2, 4, 8, 16)
OUTPUTS = 9
LOOKAHEAD = 2
VOWELS = "aiueo"
SEED = 1729
TIMED_DATA = ("thchs30", "csemotions_zh", "cv17_zh", "cv8_ja", "aituber_ja")
HELD_OUT_DATA = ("ja_phone_ctc",)
CSEMOTIONS_VAL_SPEAKERS = frozenset({"female005", "male004"})
CV8_VAL_RESERVE = 600
FEATURE_ARRAYS = ("x", "vowel", "soft", "confidence", "controls", "closure_mask")
CACHE_VERSION = 7


def _dct_matrix():
    k = np.arange(1, CEPSTRAL + 1)[:, None]
    n = np.arange(BANDS)[None, :]
    return (np.sqrt(2.0 / BANDS) * np.cos(np.pi * k * (n + 0.5) / BANDS)).astype(np.float32)


def default_library_path():
    if os.name == "nt":
        name = "pyoko_c.dll"
    elif sys.platform == "darwin":
        name = "libpyoko_c.dylib"
    else:
        name = "libpyoko_c.so"
    return Path("target/release") / name


class RustFrontend:
    """Calls pyoko-c directly via ctypes as the single source of truth for DSP and PYK4 checks."""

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
            raise RuntimeError("pyoko_create_with_weights rejected trained PYK4 payload")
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


def labels(features, aligned):
    if isinstance(aligned, tuple) and len(aligned) == 2:
        spans, posteriors = aligned
    else:
        spans, posteriors = aligned, None

    level, crossings, periodic, delta, high, drop = features[:, BANDS + CEPSTRAL:].T
    activity = np.clip((level - 0.14) * 2.4, 0, 1)
    local = uniform_filter1d(level, size=31, mode="nearest")
    closure = np.zeros(len(features), dtype=np.float32)
    closure_mask = np.where((activity > 0.15) | (drop > 0.20), 1.0, 0.25).astype(np.float32)
    accent = np.clip((level - local) * 4 + np.maximum(delta, 0) * 2 + periodic * 0.20, 0, 1)
    noise = (crossings + high * 3) * (1 - periodic)
    breath = np.clip((noise - 0.05) * 3, 0, 1) * np.clip(1.5 - activity * 1.75, 0, 1)
    target = np.full(len(features), -1, dtype=np.int64)
    confidence = np.zeros(len(features), dtype=np.float32)
    soft = np.full((len(features), 5), 0.20, dtype=np.float32)
    in_speech = np.zeros(len(features), dtype=bool)
    # A trailing Hann spectrum centers 12.5 ms behind the tick endpoint.
    seconds = (np.arange(len(features)) + 1) * 0.01 - 0.0125

    for start, end, shape in spans:
        duration = end - start
        if duration < 0.025:
            continue
        in_speech |= (seconds >= start - 0.015) & (seconds <= end + 0.015)
        center = (start + end) / 2
        distance = np.abs(seconds - center) / duration
        if shape == "closed":
            closed_hit = distance < 0.50
            closure[closed_hit] = 1.0
            closure_mask[closed_hit] = 1.0
        else:
            valid = (distance < 0.38) & (activity > 0.22) & (periodic > 0.36)
            score = (1.0 - np.minimum(1.0, distance * 2)) * np.maximum(periodic, 0.36)
            take = valid & (score > confidence)
            v_idx = VOWELS.index(shape)
            target[take] = v_idx
            confidence[take] = score[take]
            soft[take] = 0.02
            soft[take, v_idx] = 0.92

    if posteriors is not None and len(posteriors[0]) >= 2:
        ctc_times, ctc_probs, ctc_mass = posteriors
        interp_mass = np.interp(seconds, ctc_times, ctc_mass, left=0.0, right=0.0)
        interp_probs = np.stack(
            [np.interp(seconds, ctc_times, ctc_probs[:, c], left=0.2, right=0.2) for c in range(5)],
            axis=1,
        ).astype(np.float32)
        interp_probs /= np.maximum(interp_probs.sum(axis=1, keepdims=True), 1e-6)
        has_vowel = target >= 0
        blend = np.clip((interp_mass - 0.12) * 0.65, 0.0, 0.45)[:, None].astype(np.float32)
        soft = np.where(has_vowel[:, None], (1.0 - blend) * soft + blend * interp_probs, soft)

    near_speech = maximum_filter1d(in_speech.astype(np.float32), size=7) > 0.5
    voice = np.where(
        (near_speech & (level > 0.15)) | ((activity > 0.28) & (periodic > 0.42)),
        1.0,
        0.0,
    ).astype(np.float32)
    control = np.stack((closure, voice, accent, breath), axis=1).astype(np.float32)
    return features.astype(np.float32, copy=False), target, soft, confidence, control, closure_mask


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
            raw_audio = row["audio"]
            if not raw_audio or not raw_audio.get("bytes"):
                continue
            try:
                audio = read_audio(raw_audio)
            except sf.LibsndfileError:
                continue
            if not RATE * 0.3 <= len(audio) <= RATE * 24:
                continue
            feats = extract(audio)
            if len(feats) < 12:
                continue
            item = labels(feats, align(row, audio))
            if (item[1] >= 0).sum() < 10:
                continue
            rows.append(item)
            if len(rows) % 100 == 0:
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
        ("cv17_zh", (("train", args.cv17_count), ("validation", args.rich_validation_count))),
        ("cv8_ja", (("train", args.cv8_count), ("validation", args.rich_validation_count))),
        ("aituber_ja", (("train", args.aituber_count), ("validation", args.aituber_validation_count))),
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
                align = lambda row, audio, strict=(split == "train"): mandarin.align_with_posteriors(
                    audio, row["text"], strict=strict
                )
            elif corpus == "cv17_zh":
                prefix = "train_" if split == "train" else "validation_"
                sources = sorted((args.data / "cv17_zh").glob(f"{prefix}*.parquet"))
                columns = ["audio", "sentence", "down_votes"]
                keep = lambda row: bool(row["sentence"]) and int(row["down_votes"] or 0) <= 1
                if mandarin is None:
                    mandarin = MandarinPhoneTeacher(
                        args.data / "phone-teacher", data_dir=args.data, device=device
                    )
                align = lambda row, audio, strict=(split == "train"): mandarin.align_with_posteriors(
                    audio, row["sentence"], strict=strict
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
                align = lambda row, audio, strict=(split == "train"): japanese.align_with_posteriors(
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
                align = lambda row, audio, strict=(split == "train"): japanese.align_with_posteriors(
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


class TcnBlock(nn.Module):
    def __init__(self, channels=TCN_CHANNELS, kernel=TCN_KERNEL, dilation=1, dropout=0.06):
        super().__init__()
        self.pad = (kernel - 1) * dilation
        self.conv = nn.Conv1d(channels, channels, kernel, dilation=dilation)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        h = self.conv(nn.functional.pad(x, (self.pad, 0)))
        return x + self.drop(nn.functional.silu(h))


class CausalTcn(nn.Module):
    """54-D spectral/cepstral causal dilated residual conv network with LayerNorm matching Rust PYK4."""

    def __init__(self, in_features=FEATURES, channels=TCN_CHANNELS, kernel=TCN_KERNEL, outputs=OUTPUTS, dropout=0.06):
        super().__init__()
        self.proj = nn.Linear(in_features, channels)
        self.blocks = nn.ModuleList([
            TcnBlock(channels, kernel, dilation=d, dropout=dropout) for d in TCN_DILATIONS
        ])
        self.ln = nn.LayerNorm(channels)
        self.head = nn.Linear(channels, outputs)

    def forward(self, x):
        h = nn.functional.silu(self.proj(x)).transpose(1, 2)
        for block in self.blocks:
            h = block(h)
        return self.head(self.ln(h.transpose(1, 2)))


def unpack_utterances(data, corpus_weight=1.0, e_scale=1.0):
    """Split flattened cached corpus arrays into per-utterance sequences with weights applied."""
    x = data["x"]
    y = data["vowel"]
    soft = data["soft"]
    conf = data["confidence"].copy() * corpus_weight
    if e_scale != 1.0:
        conf[y == 3] *= e_scale
    ctrl = data["controls"]
    cmask = data["closure_mask"]
    lengths = data["lengths"]
    utterances = []
    cursor = 0
    for n in lengths:
        n = int(n)
        sl = slice(cursor, cursor + n)
        utterances.append((
            x[sl], y[sl], soft[sl], conf[sl], ctrl[sl], cmask[sl],
        ))
        cursor += n
    return utterances


BUCKET_LENGTHS = (256, 384, 512, 768, 1024, 1536, 2400)


def _pack_batch(utterances, idxs, max_n, pad_batch=None):
    b = pad_batch if pad_batch is not None else len(idxs)
    bx = np.zeros((b, max_n + LOOKAHEAD, FEATURES), dtype=np.float32)
    by = np.full((b, max_n), -1, dtype=np.int64)
    bsoft = np.full((b, max_n, 5), 0.20, dtype=np.float32)
    bconf = np.zeros((b, max_n), dtype=np.float32)
    bctrl = np.zeros((b, max_n, 4), dtype=np.float32)
    bcmask = np.zeros((b, max_n), dtype=np.float32)
    bvalid = np.zeros((b, max_n), dtype=np.float32)
    for row_i, ui in enumerate(idxs):
        ux, uy, usoft, uconf, uctrl, ucmask = utterances[int(ui)]
        n = len(ux)
        bx[row_i, :n] = ux
        if LOOKAHEAD > 0:
            bx[row_i, n:n + LOOKAHEAD] = ux[-1]
        by[row_i, :n] = uy
        bsoft[row_i, :n] = usoft
        bconf[row_i, :n] = uconf
        bctrl[row_i, :n] = uctrl
        bcmask[row_i, :n] = ucmask
        bvalid[row_i, :n] = 1.0
    return bx, by, bsoft, bconf, bctrl, bcmask, bvalid


def build_length_buckets(utterances, batch_size=96, rng=None, fixed_buckets=False):
    """Group utterances into minimal-padding batches (fixed XPU shapes when fixed_buckets=True)."""
    if fixed_buckets:
        grouped = {bucket: [] for bucket in BUCKET_LENGTHS}
        for ui, u in enumerate(utterances):
            n = len(u[0])
            bucket = next((b for b in BUCKET_LENGTHS if b >= n), ((n + 127) // 128) * 128)
            grouped.setdefault(bucket, []).append(ui)
        batches = []
        for bucket, indices in grouped.items():
            if not indices:
                continue
            perm = rng.permutation(indices) if rng is not None else np.array(indices)
            for start in range(0, len(perm), batch_size):
                batches.append(_pack_batch(utterances, perm[start:start + batch_size], bucket, pad_batch=batch_size))
        return batches

    order = np.argsort([len(u[0]) for u in utterances])
    return [
        _pack_batch(
            utterances,
            order[start:start + batch_size],
            max(len(utterances[i][0]) for i in order[start:start + batch_size]),
        )
        for start in range(0, len(order), batch_size)
    ]


def pearson(a, b):
    a_c = a - a.mean()
    b_c = b - b.mean()
    denom = float(np.sqrt((a_c * a_c).sum() * (b_c * b_c).sum()))
    return float((a_c * b_c).sum() / denom) if denom > 1e-8 else 0.0


def _vtlp_constants(device):
    mel_min = 2595.0 * math.log10(1.0 + 60.0 / 700.0)
    mel_max = 2595.0 * math.log10(1.0 + 7600.0 / 700.0)
    step = (mel_max - mel_min) / (BANDS + 1)
    centers_mel = np.linspace(mel_min, mel_max, BANDS + 2, dtype=np.float32)[1:-1]
    centers_hz = 700.0 * (10.0 ** (centers_mel / 2595.0) - 1.0)
    low_taper = np.exp(-np.arange(BANDS, dtype=np.float32) / 2.2)
    return (
        torch.from_numpy(centers_hz).to(device).view(1, 1, BANDS),
        float(centers_mel[0]),
        float(step),
        torch.from_numpy(low_taper).to(device).view(1, 1, BANDS),
    )


def _augment_batch(bx, dct_t, mel_ramp, vtlp_hz, vtlp_c0, vtlp_step, low_taper):
    """Apply VTLP (+/-5.5%), mic low-band rolloff, EQ tilt, and spectral noise on XPU."""
    b, t_steps, _ = bx.shape
    out = bx.clone()
    mel = out[:, :, :BANDS]

    do_warp = (torch.rand((b, 1, 1), device=bx.device) < 0.85).to(bx.dtype)
    warp = 1.0 + do_warp * (torch.rand((b, 1, 1), device=bx.device) - 0.5) * 0.11
    warped_mel = 2595.0 * torch.log10(1.0 + (vtlp_hz * warp) / 700.0)
    u = ((warped_mel - vtlp_c0) / vtlp_step).clamp(0.0, float(BANDS - 1))
    lo = u.floor().to(torch.long).expand(-1, t_steps, -1)
    hi = (lo + 1).clamp_max(BANDS - 1)
    frac = u - u.floor()
    mel = mel.gather(2, lo) * (1.0 - frac) + mel.gather(2, hi) * frac

    roll_mask = (torch.rand((b, 1, 1), device=bx.device) < 0.20).to(bx.dtype)
    roll = roll_mask * (-0.45 * torch.rand((b, 1, 1), device=bx.device)) * low_taper
    slope = (torch.rand((b, 1, 1), device=bx.device) - 0.5) * 0.65
    noise = torch.randn((b, t_steps, BANDS), device=bx.device) * 0.065
    mel = torch.clamp(mel + roll + slope * mel_ramp + noise, -4.0, 4.0)
    out[:, :, :BANDS] = mel
    out[:, :, BANDS:BANDS + CEPSTRAL] = mel @ dct_t
    return out


def train(args, device, rust):
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    train_corpora = LANGUAGES if args.weak_only else TIMED_DATA
    eval_corpora = LANGUAGES if args.weak_only else TIMED_DATA + HELD_OUT_DATA + LANGUAGES

    corpus_weights = {
        "thchs30": 0.78,
        "csemotions_zh": 1.45,
        "cv17_zh": 0.48,
        "cv8_ja": 1.38,
        "aituber_ja": 1.42,
    }
    e_scales = {"thchs30": 0.74, "csemotions_zh": 0.88, "cv17_zh": 0.84}

    train_data = {}
    utterances = []
    for name in train_corpora:
        data = np.load(args.output / f"{name}-train.npz")
        train_data[name] = data
        cw = corpus_weights.get(name, 1.0)
        es = e_scales.get(name, 1.0)
        uts = unpack_utterances(data, corpus_weight=cw, e_scale=es)
        utterances.extend(uts)
        mass = sum(float(u[3].sum()) for u in uts)
        valid = int((data["vowel"] >= 0).sum())
        print(f"Corpus {name:14s}: utts={len(uts):5d}, frames={len(data['vowel']):7d}, valid={valid:7d}, mass={mass:10.1f}", flush=True)

    pos_cl = sum(float(((u[4][:, 0] > 0.8) * u[5]).sum()) for u in utterances)
    neg_cl = sum(float(((u[4][:, 0] <= 0.8) * u[5]).sum()) for u in utterances)
    cl_pos_weight = torch.tensor([min(3.2, max(2.2, neg_cl / max(1.0, pos_cl) * 0.06))], device=device)

    pos_vo = sum(float((u[4][:, 1] > 0.5).sum()) for u in utterances)
    neg_vo = sum(float((u[4][:, 1] <= 0.5).sum()) for u in utterances)
    voice_pos_weight = torch.tensor([min(4.0, max(0.5, neg_vo / max(1.0, pos_vo)))], device=device)

    batch_size = 96 if device.type != "cpu" else 32
    batches = build_length_buckets(utterances, batch_size=batch_size, rng=rng, fixed_buckets=(device.type == "xpu"))
    del utterances

    network = CausalTcn().to(device)
    lr = 0.0030 if device.type != "cpu" else 0.0022
    optimizer = torch.optim.AdamW(network.parameters(), lr=lr, weight_decay=2.5e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=0.00010)

    dct_t = torch.from_numpy(_dct_matrix().T).to(device)
    mel_ramp = torch.linspace(-1.0, 1.0, BANDS, device=device).view(1, 1, BANDS)
    vtlp_hz, vtlp_c0, vtlp_step, low_taper = _vtlp_constants(device)

    for epoch in range(args.epochs):
        network.train()
        running = torch.zeros((), device=device)
        total_frames = torch.zeros((), device=device)
        for b_idx in rng.permutation(len(batches)):
            bx_np, by_np, bsoft_np, bconf_np, bctrl_np, bcmask_np, bvalid_np = batches[int(b_idx)]
            bx = torch.from_numpy(bx_np).to(device)
            bx = _augment_batch(bx, dct_t, mel_ramp, vtlp_hz, vtlp_c0, vtlp_step, low_taper)
            by = torch.from_numpy(by_np).to(device)
            bsoft = torch.from_numpy(bsoft_np).to(device)
            bconf = torch.from_numpy(bconf_np).to(device)
            bctrl = torch.from_numpy(bctrl_np).to(device)
            bcmask = torch.from_numpy(bcmask_np).to(device)
            bvalid = torch.from_numpy(bvalid_np).to(device)

            pred = network(bx)[:, LOOKAHEAD:]
            logits_v = pred[:, :, :5]

            ce = nn.functional.cross_entropy(
                logits_v.reshape(-1, 5), by.reshape(-1), ignore_index=-1, reduction="none"
            ).view_as(bconf)
            kl = -(bsoft * nn.functional.log_softmax(logits_v, dim=-1)).sum(dim=-1)
            rel_sum = bconf.sum().clamp_min(1.0)
            vowel_loss = (0.65 * (ce * bconf).sum() + 0.35 * (kl * bconf).sum()) / rel_sum

            cl_loss = nn.functional.binary_cross_entropy_with_logits(
                pred[:, :, 5], bctrl[:, :, 0], pos_weight=cl_pos_weight, reduction="none"
            )
            cm_sum = (bcmask * bvalid).sum().clamp_min(1.0)
            closure_loss = 1.15 * (cl_loss * bcmask * bvalid).sum() / cm_sum

            v_loss = nn.functional.binary_cross_entropy_with_logits(
                pred[:, :, 6], bctrl[:, :, 1], pos_weight=voice_pos_weight, reduction="none"
            )
            val_sum = bvalid.sum().clamp_min(1.0)
            voice_loss = 0.35 * (v_loss * bvalid).sum() / val_sum

            ab_loss = nn.functional.binary_cross_entropy_with_logits(
                pred[:, :, 7:], bctrl[:, :, 2:], reduction="none"
            )
            ab_mean = 0.30 * (ab_loss * bvalid.unsqueeze(-1)).sum() / (val_sum * 2.0)

            loss = vowel_loss + closure_loss + voice_loss + ab_mean
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(network.parameters(), 3.0, foreach=True)
            optimizer.step()
            running += loss.detach() * val_sum
            total_frames += val_sum
        schedule.step()
        if epoch % 5 == 0 or epoch + 1 == args.epochs:
            print(f"Epoch {epoch + 1}/{args.epochs}, loss {float(running / total_frames.clamp_min(1.0)):.4f}", flush=True)

    network.eval()
    metrics = {
        "seed": SEED,
        "epochs": args.epochs,
        "format": "PYK4",
        "architecture": {
            "features": FEATURES,
            "channels": TCN_CHANNELS,
            "blocks": TCN_BLOCKS,
            "kernel": TCN_KERNEL,
            "dilations": list(TCN_DILATIONS),
            "norm": "layernorm",
            "outputs": OUTPUTS,
            "lookahead_ticks": LOOKAHEAD,
        },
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
        metrics["cv17_zh_revision"] = CV17_ZH
        metrics["cv8_ja_revision"] = CV8_JA
        metrics["aituber_ja_revision"] = AITUBER_JA
        metrics["japanese_ctc_revision"] = JAPANESE_TEACHER
        metrics["mandarin_ctc_revision"] = PHONE_TEACHER
        metrics["alignment"] = "mandarin_tight_ctc_with_teacher_distillation"
    metrics["normalization"] = "speech_gated_logmel32_cmvn_dct16"
    metrics["weight_layout"] = "channel_last_causal_tcn"

    cpu_net = network.cpu()
    with torch.inference_mode():
        for name in eval_corpora:
            data = np.load(args.output / f"{name}-validation.npz")
            val_uts = unpack_utterances(data)
            val_batches = build_length_buckets(val_uts, batch_size=64, rng=None)
            preds_list = []
            y_list = []
            ctrl_list = []
            lvl_list = []
            raw_x_sel = []
            for bx_np, by_np, _, _, bctrl_np, _, bvalid_np in val_batches:
                p = cpu_net(torch.from_numpy(bx_np))[:, LOOKAHEAD:].numpy()
                for row_i in range(len(bx_np)):
                    n = int(bvalid_np[row_i].sum())
                    preds_list.append(p[row_i, :n])
                    y_list.append(by_np[row_i, :n])
                    ctrl_list.append(bctrl_np[row_i, :n])
                    lvl_list.append(bx_np[row_i, :n, BANDS + CEPSTRAL])
                    sel = by_np[row_i, :n] >= 0
                    if sel.any():
                        raw_x_sel.append(bx_np[row_i, :n][sel])

            pred = np.concatenate(preds_list)
            y_validation = np.concatenate(y_list)
            ctrl_val = np.concatenate(ctrl_list)
            lvl_val = np.concatenate(lvl_list)

            selected = y_validation >= 0
            actual = y_validation[selected]
            predicted = pred[selected, :5].argmax(axis=1)
            dsp_pred = rust.dsp_vowels(np.concatenate(raw_x_sel))
            matrix = np.bincount(actual * 5 + predicted, minlength=25).reshape(5, 5)

            cl_prob = 1.0 / (1.0 + np.exp(-pred[:, 5]))
            cl_true = ctrl_val[:, 0] > 0.8
            cl_pred = (cl_prob > 0.5) & (lvl_val > 0.12)
            tp = int((cl_true & cl_pred).sum())
            fp = int((~cl_true & cl_pred).sum())
            fn = int((cl_true & ~cl_pred).sum())
            prec = tp / max(1, tp + fp)
            rec = tp / max(1, tp + fn)
            f1 = 2 * tp / max(1, 2 * tp + fp + fn)
            best_f1, best_th = f1, 0.5
            for cand_th in (0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75):
                c_pred = (cl_prob > cand_th) & (lvl_val > 0.12)
                c_tp = int((cl_true & c_pred).sum())
                c_fp = int((~cl_true & c_pred).sum())
                c_fn = int((cl_true & ~c_pred).sum())
                c_f1 = 2 * c_tp / max(1, 2 * c_tp + c_fp + c_fn)
                if c_f1 > best_f1:
                    best_f1, best_th = c_f1, cand_th

            vo_prob = 1.0 / (1.0 + np.exp(-pred[:, 6]))
            vo_true = ctrl_val[:, 1] > 0.5
            vo_acc = float(((vo_prob > 0.5) == vo_true).mean())
            acc_prob = 1.0 / (1.0 + np.exp(-pred[:, 7]))
            br_prob = 1.0 / (1.0 + np.exp(-pred[:, 8]))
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
                "closure_best_threshold": float(best_th),
                "closure_best_f1": float(best_f1),
                "voice_accuracy": vo_acc,
                "accent_corr": pearson(acc_prob, ctrl_val[:, 2]),
                "breath_corr": pearson(br_prob, ctrl_val[:, 3]),
            }

    tensors = [cpu_net.proj.weight.t().contiguous(), cpu_net.proj.bias]
    for block in cpu_net.blocks:
        # [out_ch, in_ch, kernel] -> [kernel, in_ch, out_ch] for contiguous SIMD vector accumulation in Rust.
        tensors.extend([block.conv.weight.permute(2, 1, 0).contiguous(), block.conv.bias])
    tensors.extend([cpu_net.ln.weight, cpu_net.ln.bias])
    tensors.extend([cpu_net.head.weight.t().contiguous(), cpu_net.head.bias])

    payload = struct.pack(
        "<4s6H", b"PYK4", FEATURES, TCN_CHANNELS, TCN_BLOCKS, TCN_KERNEL, OUTPUTS, LOOKAHEAD
    )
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
    parser.add_argument("--cv17-count", type=int, default=11000, help="training utterances for Common Voice 17.0 ZH")
    parser.add_argument("--cv8-count", type=int, default=3400, help="training utterances for Common Voice 8.0 JA")
    parser.add_argument("--aituber-count", type=int, default=6500, help="training utterances for AItuber Persona Voices JA")
    parser.add_argument("--phone-validation-count", type=int, default=160, help="validation utterances for THCHS-30 & FLEURS JA CTC")
    parser.add_argument("--rich-validation-count", type=int, default=450, help="validation utterances for CSEMOTIONS, CV17 ZH, and CV8 JA")
    parser.add_argument("--aituber-validation-count", type=int, default=800, help="validation utterances for AItuber JA unseen personas")
    parser.add_argument("--weak-only", action="store_true", help="use only Whisper-aligned FLEURS")
    parser.add_argument("--epochs", type=int, default=55)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--fleurs-revision", default=FLEURS)
    parser.add_argument("--train-only", action="store_true", help="reuse the prepared .npz files")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if min(
        args.train_count, args.validation_count, args.thchs_count,
        args.csemotions_count, args.cv17_count, args.cv8_count, args.aituber_count,
        args.phone_validation_count, args.rich_validation_count, args.aituber_validation_count,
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
