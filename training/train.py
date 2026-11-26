#!/usr/bin/env python3
"""Train the 70-D Log-Mel+Cepstral+Delta Causal SwiGLU-TCN (PYK6) student on Mandarin, Japanese, and English PCM."""
import argparse
from collections import deque
import concurrent.futures
import ctypes
import hashlib
import io
import json
import math
import os
import shutil
import struct
import sys
import zlib
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
import torchaudio
from scipy.fft import dct
from scipy.ndimage import maximum_filter1d, median_filter, uniform_filter1d
from scipy.signal import butter, resample_poly, sosfiltfilt
from scipy.special import expit
from scipy.stats import pearsonr
from torch import nn
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from transformers import AutoTokenizer, WhisperFeatureExtractor, WhisperModel

from hub import (
    AITUBER_JA,
    CMUDICT_IPA,
    CSEMOTIONS_ZH,
    CV1_EN,
    CV8_JA,
    CV17_JA,
    CV17_ZH,
    EN_CHARACTER_VOICES,
    ENGLISH_TEACHER,
    FLEURS,
    JAPANESE_TEACHER,
    LANGUAGES,
    LIBRISPEECH,
    PHONE_TEACHER,
    THCHS,
    THCHS_TRAIN,
    THCHS_VALIDATION,
    VCTK,
    WHISPER,
)
from phones import (
    EnglishG2P,
    EnglishPhoneTeacher,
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
DELTA_CEPSTRAL = CEPSTRAL
SCALARS = 6
SCALAR_START = BANDS + CEPSTRAL + DELTA_CEPSTRAL
FEATURES = SCALAR_START + SCALARS
TCN_CHANNELS = 160
TCN_BLOCKS = 5
TCN_KERNEL = 3
TCN_DILATIONS = (1, 2, 4, 8, 16)
OUTPUTS = 9
LOOKAHEAD = 3
WEIGHT_GROUP_SIZE = 32
VOWELS = "aiueo"
SEED = 1729
TIMED_DATA = (
    "thchs30",
    "csemotions_zh",
    "cv17_zh",
    "cv8_ja",
    "cv17_ja",
    "aituber_ja",
    "librispeech_en",
    "cv1_en",
    "vctk_en",
    "character_en",
)
HELD_OUT_DATA = ("ja_phone_ctc", "en_phone_ctc")
CSEMOTIONS_VAL_SPEAKERS = frozenset({"female005", "male004"})
CHARACTER_EN_VAL_ARCHETYPES = frozenset({"cartoon_gnome", "charming_flity_woman"})
CV8_VAL_RESERVE = 600
FEATURE_ARRAYS = ("x", "vowel", "soft", "confidence", "controls", "closure_mask")
CACHE_VERSION = 8


def _dct_matrix():
    return dct(np.eye(BANDS), type=2, norm="ortho", axis=0)[1:CEPSTRAL + 1].astype(np.float32)


def default_library_path():
    if os.name == "nt":
        name = "pyoko_c.dll"
    elif sys.platform == "darwin":
        name = "libpyoko_c.dylib"
    else:
        name = "libpyoko_c.so"
    return Path("target/release") / name


class RustFrontend:
    """Calls pyoko-c directly via ctypes as the single source of truth for DSP and PYK6 checks."""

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
            raise RuntimeError("pyoko_create_with_weights rejected trained PYK6 payload")
        self.lib.pyoko_destroy(handle)


def pronunciation(text, lang, mandarin, english=None):
    """Return reference character/word spans and their sequences of mouth gestures."""
    if lang == "cmn_hans_cn":
        return mandarin.pronunciation(text)
    if lang == "en_us":
        return english.pronunciation(text)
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
                       for lang in ("zh", "ja", "en")}
        resolved_data = Path(data_dir) if data_dir is not None else Path(directory).parent
        if not (resolved_data / "g2pw" / "version").is_file():
            resolved_data = Path("training/data")
        self.mandarin = MandarinG2P(resolved_data)
        self.english = EnglishG2P(resolved_data) if (resolved_data / "cmudict-espeak-ipa/data/train.parquet").is_file() else None

    @torch.inference_mode()
    def __call__(self, audio, text, language):
        encoded = self.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        tokens, offsets = encoded.input_ids, encoded.offset_mapping
        if not tokens or len(tokens) > 220:
            return []
        prompt = self.prefix[{"ja_jp": "ja", "en_us": "en"}.get(language, "zh")]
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
        return timed_visemes(pronunciation(text, language, self.mandarin, self.english), offsets, times)


def labels(features, aligned):
    if isinstance(aligned, tuple) and len(aligned) == 2:
        spans, posteriors = aligned
    else:
        spans, posteriors = aligned, None

    level, crossings, periodic, delta, high, drop = features[:, SCALAR_START:].T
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
    src = io.BytesIO(raw["bytes"]) if isinstance(raw, dict) else raw
    audio, rate = sf.read(src, dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if rate != RATE:
        divisor = math.gcd(rate, RATE)
        audio = resample_poly(audio, RATE // divisor, rate // divisor)
    return audio


def _band_augment_audio(audio, rng):
    """Apply zero-phase mic/telephony HPF or bandpass shaping without shifting phoneme boundaries."""
    if rng.random() < 0.5:
        hp = float(rng.uniform(140.0, 290.0))
        sos = butter(2, hp / (RATE * 0.5), btype="highpass", output="sos")
    else:
        lo = float(rng.uniform(180.0, 320.0))
        hi = float(rng.uniform(3400.0, 5200.0))
        sos = butter(2, [lo / (RATE * 0.5), hi / (RATE * 0.5)], btype="bandpass", output="sos")
    return np.clip(sosfiltfilt(sos, audio), -1.0, 1.0).astype(np.float32)


def _featurize_candidate(row, raw_src, augment_flag, band_seed, extract):
    try:
        audio = read_audio(raw_src)
    except (sf.LibsndfileError, RuntimeError):
        return None
    if not RATE * 0.3 <= len(audio) <= RATE * 24:
        return None
    student_audio = (
        _band_augment_audio(audio, np.random.default_rng(band_seed))
        if augment_flag
        else audio
    )
    feats = extract(student_audio)
    if len(feats) < 12:
        return None
    return row, audio, feats


def _collect_extracted(candidates, extract, align, limit, rng, status, augment_band=False):
    rows = []
    window = deque()
    max_inflight = 8
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        def fill_window():
            while len(window) < max_inflight:
                item = next(candidates, None)
                if item is None:
                    break
                row, raw_src = item
                band_flag = augment_band and (rng.random() < 0.20)
                band_seed = int(rng.integers(0, 2**31 - 1)) if band_flag else 0
                window.append(pool.submit(_featurize_candidate, row, raw_src, band_flag, band_seed, extract))

        fill_window()
        while window:
            prepared = window.popleft().result()
            fill_window()
            if prepared is None:
                continue
            row, audio, feats = prepared
            item = labels(feats, align(row, audio))
            if (item[1] >= 0).sum() < 10:
                continue
            rows.append(item)
            if len(rows) % 100 == 0:
                print(f"{status}: {len(rows)}/{limit}", flush=True)
            if len(rows) == limit:
                return rows
    return None


def extract_examples(
    sources,
    columns,
    extract,
    align,
    limit,
    rng,
    status,
    keep=None,
    allowed_rows=None,
    augment_band=False,
):
    files = [pq.ParquetFile(path) for path in sources]
    chunks = []
    offset = 0
    for file_idx, parquet in enumerate(files):
        for group_idx in range(parquet.num_row_groups):
            chunks.append((file_idx, group_idx, offset))
            offset += parquet.metadata.row_group(group_idx).num_rows

    def iter_candidates():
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
                yield row, raw_audio

    rows = _collect_extracted(
        iter_candidates(), extract, align, limit, rng, status, augment_band=augment_band
    )
    if rows is None:
        raise RuntimeError(f"only suitable samples fewer than requested {limit} in {sources}")
    return rows


def extract_media_examples(entries, extract, align, limit, rng, status, augment_band=False):
    def iter_candidates():
        for idx in rng.permutation(len(entries)):
            audio_path, row = entries[int(idx)]
            yield row, audio_path

    rows = _collect_extracted(
        iter_candidates(), extract, align, limit, rng, status, augment_band=augment_band
    )
    if rows is None:
        raise RuntimeError(f"only suitable media samples fewer than requested {limit} in {status}")
    return rows


def prepare(args, device, rust, validation_only=False):
    cache_dir = args.cache_dir or args.output
    splits = (("validation", args.validation_count),) if validation_only else (
        ("train", args.train_count), ("validation", args.validation_count)
    )
    files = [cache_dir / f"{language}-{split}.npz" for language in LANGUAGES for split, _ in splits]
    limits = [limit for _ in LANGUAGES for _, limit in splits]
    if all(cache_matches(path, count) for path, count in zip(files, limits)):
        print("Using the prepared Whisper features", flush=True)
        return
    rng = np.random.default_rng(SEED)
    align = Aligner(args.data / "whisper-tiny", device=device, data_dir=args.data)
    for language in LANGUAGES:
        for split, limit in splits:
            cache = cache_dir / f"{language}-{split}.npz"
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


def _speaker_in_val(client_id):
    return (zlib.crc32(str(client_id).encode("utf-8")) % 10) == 0


def prepare_timed(args, device, rust):
    cache_dir = args.cache_dir or args.output
    japanese = None
    mandarin = None
    english = None
    cv8_path = args.data / "cv8_ja/data/test-00000-of-00001.parquet"
    cv8_rows = None
    char_pairs = None
    specs = (
        ("thchs30", (("train", args.thchs_count), ("validation", args.phone_validation_count))),
        ("csemotions_zh", (("train", args.csemotions_count), ("validation", args.rich_validation_count))),
        ("cv17_zh", (("train", args.cv17_count), ("validation", args.rich_validation_count))),
        ("cv8_ja", (("train", args.cv8_count), ("validation", args.rich_validation_count))),
        ("cv17_ja", (("train", args.cv17_ja_count), ("validation", args.rich_validation_count))),
        ("aituber_ja", (("train", args.aituber_count), ("validation", args.aituber_validation_count))),
        ("librispeech_en", (("train", args.librispeech_count), ("validation", args.rich_validation_count))),
        ("cv1_en", (("train", args.cv1_en_count), ("validation", args.cv1_en_validation_count))),
        ("vctk_en", (("train", args.vctk_count), ("validation", args.rich_validation_count))),
        ("character_en", (("train", args.character_en_count), ("validation", args.character_en_validation_count))),
        ("ja_phone_ctc", (("validation", args.phone_validation_count),)),
        ("en_phone_ctc", (("validation", args.phone_validation_count),)),
    )
    for data_index, (corpus, split_limits) in enumerate(specs):
        for split_index, (split, limit) in enumerate(split_limits):
            cache = cache_dir / f"{corpus}-{split}.npz"
            if cache_matches(cache, limit):
                print(f"Using {cache}", flush=True)
                continue
            keep = None
            allowed_rows = None
            media_entries = None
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
            elif corpus == "cv17_ja":
                sources = sorted((args.data / "cv17_ja").glob("train_*.parquet"))
                columns = ["audio", "sentence", "down_votes", "client_id"]
                want_val = split == "validation"
                keep = lambda row, want_val=want_val: (
                    bool(row["sentence"])
                    and int(row["down_votes"] or 0) <= 1
                    and (_speaker_in_val(row["client_id"]) == want_val)
                )
                if japanese is None:
                    japanese = JapanesePhoneTeacher(args.data / "japanese-hubert-v2", device=device)
                align = lambda row, audio, strict=(split == "train"): japanese.align_with_posteriors(
                    audio, row["sentence"], strict=strict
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
            elif corpus == "librispeech_en":
                if split == "train":
                    sources = sorted((args.data / "librispeech/all/train.clean.100").glob("*.parquet")) + sorted(
                        (args.data / "librispeech/all/train.other.500").glob("*.parquet")
                    )
                else:
                    sources = sorted((args.data / "librispeech/all/validation.clean").glob("*.parquet")) + sorted(
                        (args.data / "librispeech/all/validation.other").glob("*.parquet")
                    )
                columns = ["audio", "text"]
                keep = lambda row: bool(row["text"])
                if english is None:
                    english = EnglishPhoneTeacher(
                        args.data / "hubert-en", data_dir=args.data, device=device
                    )
                align = lambda row, audio, strict=(split == "train"): english.align_with_posteriors(
                    audio, row["text"], strict=strict
                )
            elif corpus == "cv1_en":
                sources = sorted((args.data / "cv1_en").glob("train_*.parquet"))
                columns = ["audio", "sentence", "down_votes", "client_id"]
                want_val = split == "validation"
                keep = lambda row, want_val=want_val: (
                    bool(row["sentence"])
                    and int(row["down_votes"] or 0) <= 1
                    and (_speaker_in_val(row["client_id"]) == want_val)
                )
                if english is None:
                    english = EnglishPhoneTeacher(
                        args.data / "hubert-en", data_dir=args.data, device=device
                    )
                align = lambda row, audio, strict=(split == "train"): english.align_with_posteriors(
                    audio, row["sentence"], strict=strict
                )
            elif corpus == "vctk_en":
                sources = sorted((args.data / "vctk/data").glob("*.parquet"))
                columns = ["audio", "text", "speaker_id"]
                want_val = split == "validation"
                keep = lambda row, want_val=want_val: bool(row["text"]) and (
                    _speaker_in_val(row["speaker_id"]) == want_val
                )
                if english is None:
                    english = EnglishPhoneTeacher(
                        args.data / "hubert-en", data_dir=args.data, device=device
                    )
                align = lambda row, audio, strict=(split == "train"): english.align_with_posteriors(
                    audio, row["text"], strict=strict
                )
            elif corpus == "character_en":
                if char_pairs is None:
                    char_pairs = []
                    for mp3_path in sorted((args.data / "character_voices").rglob("*.mp3")):
                        meta_path = mp3_path.with_suffix(".json")
                        if not meta_path.is_file():
                            continue
                        meta = json.loads(meta_path.read_text(encoding="utf-8"))
                        if meta.get("transcription") and meta.get("archetype"):
                            char_pairs.append((mp3_path, mp3_path.parent.name, meta))
                want_val = split == "validation"
                media_entries = [
                    (mp3_path, meta)
                    for mp3_path, folder, meta in char_pairs
                    if (folder in CHARACTER_EN_VAL_ARCHETYPES) == want_val
                ]
                if english is None:
                    english = EnglishPhoneTeacher(
                        args.data / "hubert-en", data_dir=args.data, device=device
                    )
                align = lambda row, audio, strict=(split == "train"): english.align_with_posteriors(
                    audio, row["transcription"], strict=strict
                )
            elif corpus == "ja_phone_ctc":
                sources = [args.data / f"fleurs/ja_jp/{split}/0000.parquet"]
                columns = ["audio", "transcription"]
                if japanese is None:
                    japanese = JapanesePhoneTeacher(args.data / "japanese-hubert-v2", device=device)

                def align(row, audio):
                    text = row["transcription"]
                    return japanese.align(audio, text, strict=False) if text else japanese(audio)
            else:
                sources = [args.data / f"fleurs/en_us/{split}/0000.parquet"]
                columns = ["audio", "transcription"]
                if english is None:
                    english = EnglishPhoneTeacher(
                        args.data / "hubert-en", data_dir=args.data, device=device
                    )

                def align(row, audio):
                    text = row["transcription"]
                    return english.align(audio, text, strict=False) if text else english(audio)

            rng = np.random.default_rng(SEED + 10 + data_index * 2 + split_index)
            if media_entries is not None:
                rows = extract_media_examples(
                    media_entries, rust.extract_features, align, limit, rng, f"{corpus} {split}",
                    augment_band=(split == "train"),
                )
            else:
                rows = extract_examples(
                    sources, columns, rust.extract_features, align, limit, rng, f"{corpus} {split}",
                    keep=keep, allowed_rows=allowed_rows, augment_band=(split == "train"),
                )
            save_features(cache, rows)


class TcnBlock(nn.Module):
    def __init__(self, channels=TCN_CHANNELS, kernel=TCN_KERNEL, dilation=1, dropout=0.10):
        super().__init__()
        self.pad = (kernel - 1) * dilation
        self.conv = nn.Conv1d(channels, 2 * channels, kernel, dilation=dilation)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        u, v = self.conv(nn.functional.pad(x, (self.pad, 0))).chunk(2, dim=1)
        return x + self.drop(u * nn.functional.silu(v))


class CausalTcn(nn.Module):
    """70-D spectral/cepstral+delta causal dilated SwiGLU-TCN with LayerNorm matching Rust PYK6."""

    def __init__(self, in_features=FEATURES, channels=TCN_CHANNELS, kernel=TCN_KERNEL, outputs=OUTPUTS, dropout=0.10):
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


def unpack_utterances(data, corpus_weight=1.0, vowel_scales=None, compact=False):
    """Split flattened cached corpus arrays into per-utterance sequences with weights applied."""
    x = data["x"]
    y = data["vowel"]
    soft = data["soft"]
    conf = data["confidence"].copy() * corpus_weight
    if vowel_scales:
        for vowel_idx, scale in vowel_scales.items():
            conf[y == vowel_idx] *= scale
    ctrl = data["controls"]
    cmask = data["closure_mask"]
    lengths = data["lengths"]

    if compact:
        ms_all = np.empty((len(x), BANDS + SCALARS), dtype=np.float32)
        ms_all[:, :BANDS] = x[:, :BANDS]
        ms_all[:, BANDS:] = x[:, SCALAR_START:]
        y_all = y.astype(np.int8)
        tgt_all = np.empty((len(x), 12), dtype=np.float32)
        tgt_all[:, :5] = soft
        tgt_all[:, 5] = conf
        tgt_all[:, 6:10] = ctrl
        tgt_all[:, 10] = cmask
        tgt_all[:, 11] = 1.0
        utterances = []
        cursor = 0
        for n in lengths:
            n = int(n)
            sl = slice(cursor, cursor + n)
            utterances.append((ms_all[sl], y_all[sl], tgt_all[sl]))
            cursor += n
        return utterances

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


BUCKET_LENGTHS = (192, 288, 384, 512, 768, 1024, 1536, 2400)


def _alloc_train_buffers(batch_size, max_seq, pinned=False):
    return (
        torch.empty((batch_size, max_seq, BANDS + SCALARS), dtype=torch.float32, pin_memory=pinned),
        torch.empty((batch_size, max_seq - LOOKAHEAD), dtype=torch.int8, pin_memory=pinned),
        torch.empty((batch_size, max_seq - LOOKAHEAD, 12), dtype=torch.float32, pin_memory=pinned),
    )


def _pack_train_cpu(buf, utterances, idxs, max_n, pad_batch=None):
    b = pad_batch if pad_batch is not None else len(idxs)
    ms = buf[0][:b, :max_n + LOOKAHEAD]
    y = buf[1][:b, :max_n]
    tgt = buf[2][:b, :max_n]
    ms_np, y_np, tgt_np = ms.numpy(), y.numpy(), tgt.numpy()
    ms_np.fill(0.0)
    y_np.fill(-1)
    tgt_np.fill(0.0)
    for row_i, ui in enumerate(idxs):
        ums, uy, utgt = utterances[int(ui)]
        n = len(ums)
        ms_np[row_i, :n] = ums
        if LOOKAHEAD > 0:
            ms_np[row_i, n:n + LOOKAHEAD] = ums[-1]
        y_np[row_i, :n] = uy
        tgt_np[row_i, :n] = utgt
    return ms, y, tgt


def _pack_eval_batch(utterances, idxs, max_n):
    b = len(idxs)
    bx = np.zeros((b, max_n + LOOKAHEAD, FEATURES), dtype=np.float32)
    by = np.full((b, max_n), -1, dtype=np.int64)
    bctrl = np.zeros((b, max_n, 4), dtype=np.float32)
    bvalid = np.zeros((b, max_n), dtype=np.float32)
    for row_i, ui in enumerate(idxs):
        ux, uy, _, _, uctrl, _ = utterances[int(ui)]
        n = len(ux)
        bx[row_i, :n] = ux
        if LOOKAHEAD > 0:
            bx[row_i, n:n + LOOKAHEAD] = ux[-1]
        by[row_i, :n] = uy
        bctrl[row_i, :n] = uctrl
        bvalid[row_i, :n] = 1.0
    return bx, by, bctrl, bvalid


def build_length_buckets(utterances, batch_size=64, rng=None, fixed_buckets=False):
    """Build lightweight (max_len, utterance_indices, pad_batch) specs for on-demand packing."""
    if fixed_buckets:
        grouped = {bucket: [] for bucket in BUCKET_LENGTHS}
        for ui, u in enumerate(utterances):
            n = len(u[0])
            bucket = next((b for b in BUCKET_LENGTHS if b >= n), ((n + 127) // 128) * 128)
            grouped.setdefault(bucket, []).append(ui)
        specs = []
        for bucket, indices in grouped.items():
            if not indices:
                continue
            perm = rng.permutation(indices) if rng is not None else np.array(indices)
            for start in range(0, len(perm), batch_size):
                specs.append((bucket, perm[start:start + batch_size], batch_size))
        return specs

    order = np.argsort([len(u[0]) for u in utterances])
    return [
        (
            max(len(utterances[int(i)][0]) for i in order[start:start + batch_size]),
            order[start:start + batch_size],
            None,
        )
        for start in range(0, len(order), batch_size)
    ]


def pearson(a, b):
    if np.std(a) <= 1e-8 or np.std(b) <= 1e-8:
        return 0.0
    return float(pearsonr(a, b).statistic)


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


def _augment_batch(ms, dct_t, mel_ramp, vtlp_hz, vtlp_c0, vtlp_step, low_taper, band_idx, time_idx):
    """Apply VTLP (+/-5.5%), SpecAugment, mic low-band rolloff, EQ tilt, and spectral noise on XPU."""
    b, t_steps, _ = ms.shape
    mel = ms[:, :, :BANDS]
    scalars = ms[:, :, BANDS:]

    do_warp = (torch.rand((b, 1, 1), device=ms.device) < 0.85).to(ms.dtype)
    warp = 1.0 + do_warp * (torch.rand((b, 1, 1), device=ms.device) - 0.5) * 0.11
    warped_mel = 2595.0 * torch.log10(1.0 + (vtlp_hz * warp) / 700.0)
    u = ((warped_mel - vtlp_c0) / vtlp_step).clamp(0.0, float(BANDS - 1))
    lo = u.floor().to(torch.long).expand(-1, t_steps, -1)
    hi = (lo + 1).clamp_max(BANDS - 1)
    frac = u - u.floor()
    mel = mel.gather(2, lo) * (1.0 - frac) + mel.gather(2, hi) * frac

    roll_mask = (torch.rand((b, 1, 1), device=ms.device) < 0.20).to(ms.dtype)
    roll = roll_mask * (-0.45 * torch.rand((b, 1, 1), device=ms.device)) * low_taper
    slope = (torch.rand((b, 1, 1), device=ms.device) - 0.5) * 0.65
    noise = torch.randn_like(mel) * 0.065
    mel = torch.clamp(mel + roll + slope * mel_ramp + noise, -4.0, 4.0)

    # SpecAugment: narrow band masking (2 bands) + brief 20 ms time masking toward speaker mean (0).
    f0 = torch.randint(0, BANDS - 2, (b, 1, 1), device=ms.device)
    do_f = torch.rand((b, 1, 1), device=ms.device) < 0.35
    mel = mel * (~(do_f & (band_idx >= f0) & (band_idx < f0 + 2))).to(ms.dtype)
    t0 = torch.randint(0, max(1, t_steps - 3), (b, 1, 1), device=ms.device)
    do_t = torch.rand((b, 1, 1), device=ms.device) < 0.25
    t_slice = time_idx[:, :t_steps]
    mel = mel * (~(do_t & (t_slice >= t0) & (t_slice < t0 + 2))).to(ms.dtype)

    cep = mel @ dct_t
    prev2 = torch.cat((cep[:, :1, :], cep[:, :1, :], cep[:, :-2, :]), dim=1)
    dcep = 0.5 * (cep - prev2)
    return torch.cat((mel, cep, dcep, scalars), dim=-1)


def quantize_group_matrix(arr, group_size=WEIGHT_GROUP_SIZE):
    """Quantize a channel-last weight array per row-chunk to symmetric int8 + f16 scale."""
    group = min(group_size, arr.shape[-1])
    blk = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1, group)
    amax = np.abs(blk).max(axis=1, keepdims=True)
    scale_f16 = np.maximum(amax / 127.0, 1e-6).astype("<f2")
    scale_f32 = scale_f16.astype(np.float32)
    q = np.clip(np.round(blk / scale_f32), -127, 127).astype(np.int8)
    deq = (q.astype(np.float32) * scale_f32).reshape(arr.shape)
    return scale_f16.tobytes() + q.tobytes(), deq


def _pack_f32_vec(tensor):
    return np.ascontiguousarray(tensor.detach().cpu().numpy(), dtype="<f4").tobytes()


def _unpack_group_matrix(raw, cursor, shape):
    cols = shape[-1]
    group = min(WEIGHT_GROUP_SIZE, cols)
    total = int(np.prod(shape))
    groups = total // group
    scales_end = cursor + groups * 2
    quants_end = scales_end + total
    scales = np.frombuffer(raw[cursor:scales_end], dtype="<f2").astype(np.float32).reshape(groups, 1)
    quants = np.frombuffer(raw[scales_end:quants_end], dtype=np.int8).astype(np.float32).reshape(groups, group)
    return (quants * scales).reshape(shape), quants_end


def pack_pyk6(net):
    """Serialize CausalTcn to PYK6 (group-32 int8 matrices + f32 vectors) and apply dequantized weights in-place."""
    cpu_net = net.cpu()
    chunks = [struct.pack("<4s6H", b"PYK6", FEATURES, TCN_CHANNELS, TCN_BLOCKS, TCN_KERNEL, OUTPUTS, LOOKAHEAD)]
    with torch.no_grad():
        def pack_mat(param, to_export, from_export):
            blob, deq = quantize_group_matrix(to_export(param.detach()).numpy())
            chunks.append(blob)
            param.copy_(from_export(torch.from_numpy(deq)))

        pack_mat(cpu_net.proj.weight, lambda t: t.t().contiguous(), lambda t: t.t())
        chunks.append(_pack_f32_vec(cpu_net.proj.bias))
        for block in cpu_net.blocks:
            pack_mat(block.conv.weight, lambda t: t.permute(2, 1, 0).contiguous(), lambda t: t.permute(2, 1, 0))
            chunks.append(_pack_f32_vec(block.conv.bias))
        chunks.append(_pack_f32_vec(cpu_net.ln.weight))
        chunks.append(_pack_f32_vec(cpu_net.ln.bias))
        pack_mat(cpu_net.head.weight, lambda t: t.t().contiguous(), lambda t: t.t())
        chunks.append(_pack_f32_vec(cpu_net.head.bias))
    return b"".join(chunks)


def load_pyk6(path, device="cpu"):
    """Load a PYK6 weight file back into CausalTcn for validation or export checks."""
    raw = Path(path).read_bytes()
    magic, feats, ch, blocks, k, out_d, la = struct.unpack("<4s6H", raw[:16])
    expected = (FEATURES, TCN_CHANNELS, TCN_BLOCKS, TCN_KERNEL, OUTPUTS, LOOKAHEAD)
    if magic != b"PYK6" or (feats, ch, blocks, k, out_d, la) != expected:
        raise ValueError(f"unexpected PYK6 header {(magic, feats, ch, blocks, k, out_d, la)}")
    net = CausalTcn().eval()
    cursor = 16
    with torch.no_grad():
        w, cursor = _unpack_group_matrix(raw, cursor, (feats, ch))
        net.proj.weight.copy_(torch.from_numpy(w.T))
        net.proj.bias.copy_(torch.from_numpy(np.frombuffer(raw[cursor:cursor + ch * 4], dtype="<f4").copy()))
        cursor += ch * 4
        for block in net.blocks:
            bw, cursor = _unpack_group_matrix(raw, cursor, (k, ch, 2 * ch))
            block.conv.weight.copy_(torch.from_numpy(bw).permute(2, 1, 0))
            block.conv.bias.copy_(torch.from_numpy(np.frombuffer(raw[cursor:cursor + 2 * ch * 4], dtype="<f4").copy()))
            cursor += 2 * ch * 4
        net.ln.weight.copy_(torch.from_numpy(np.frombuffer(raw[cursor:cursor + ch * 4], dtype="<f4").copy()))
        cursor += ch * 4
        net.ln.bias.copy_(torch.from_numpy(np.frombuffer(raw[cursor:cursor + ch * 4], dtype="<f4").copy()))
        cursor += ch * 4
        hw, cursor = _unpack_group_matrix(raw, cursor, (ch, out_d))
        net.head.weight.copy_(torch.from_numpy(hw.T))
        net.head.bias.copy_(torch.from_numpy(np.frombuffer(raw[cursor:cursor + out_d * 4], dtype="<f4").copy()))
        cursor += out_d * 4
    if cursor != len(raw):
        raise ValueError(f"trailing PYK6 bytes: {len(raw) - cursor}")
    return net.to(device)


def train(args, device, rust):
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    train_corpora = LANGUAGES if args.weak_only else TIMED_DATA
    eval_corpora = LANGUAGES if args.weak_only else TIMED_DATA + HELD_OUT_DATA + LANGUAGES

    corpus_weights = {
        "thchs30": 0.90,
        "csemotions_zh": 1.40,
        "cv17_zh": 0.48,
        "cv8_ja": 0.90,
        "cv17_ja": 0.56,
        "aituber_ja": 1.15,
        "librispeech_en": 0.78,
        "cv1_en": 1.25,
        "vctk_en": 1.00,
        "character_en": 1.20,
    }
    vowel_scales = {
        "thchs30": {3: 0.74},
        "csemotions_zh": {3: 0.88},
        "cv17_zh": {3: 0.84},
        "librispeech_en": {2: 1.35, 4: 1.15},
        "cv1_en": {2: 1.35, 4: 1.15},
        "vctk_en": {2: 1.35, 4: 1.15},
        "character_en": {2: 1.35, 4: 1.15},
    }

    cache_dir = args.cache_dir or args.output
    train_meta = {}
    if args.eval_only:
        for name in train_corpora:
            p = cache_dir / f"{name}-train.npz"
            if p.is_file():
                with np.load(p) as data:
                    train_meta[name] = {"utterances": int(data["utterances"])}
        pyk_path = args.output / "acoustic.pyk"
        network = load_pyk6(pyk_path, device="cpu")
        payload = pack_pyk6(network)
        rust.verify_weights(payload)
        network = network.to(device)
    else:
        utterances = []

        def _load_corpus(name):
            with np.load(cache_dir / f"{name}-train.npz") as data:
                cw = corpus_weights.get(name, 1.0)
                vs = vowel_scales.get(name)
                uts = unpack_utterances(data, corpus_weight=cw, vowel_scales=vs, compact=True)
                valid = int((data["vowel"] >= 0).sum())
                frames = len(data["vowel"])
                meta = {"utterances": int(data["utterances"])}
            return name, meta, uts, frames, valid

        with concurrent.futures.ThreadPoolExecutor(max_workers=min(4, len(train_corpora))) as load_pool:
            for name, meta, uts, frames, valid in load_pool.map(_load_corpus, train_corpora):
                train_meta[name] = meta
                utterances.extend(uts)
                mass = sum(float(u[2][:, 5].sum()) for u in uts)
                print(f"Corpus {name:14s}: utts={len(uts):5d}, frames={frames:7d}, valid={valid:7d}, mass={mass:10.1f}", flush=True)

        pos_cl = sum(float(((u[2][:, 6] > 0.8) * u[2][:, 10]).sum()) for u in utterances)
        neg_cl = sum(float(((u[2][:, 6] <= 0.8) * u[2][:, 10]).sum()) for u in utterances)
        cl_pos_weight = torch.tensor([min(2.3, max(1.6, neg_cl / max(1.0, pos_cl) * 0.042))], device=device)

        pos_vo = sum(float((u[2][:, 7] > 0.5).sum()) for u in utterances)
        neg_vo = sum(float((u[2][:, 7] <= 0.5).sum()) for u in utterances)
        voice_pos_weight = torch.tensor([min(4.0, max(0.5, neg_vo / max(1.0, pos_vo)))], device=device)

        batch_size = args.batch_size or (96 if device.type != "cpu" else 32)
        use_fixed = device.type == "xpu"
        use_amp = (not args.no_bf16) and (device.type in ("xpu", "cuda"))
        batch_specs = build_length_buckets(utterances, batch_size=batch_size, rng=rng, fixed_buckets=use_fixed)
        max_seq = max(max_n + LOOKAHEAD for max_n, _, _ in batch_specs)

        network = CausalTcn().to(device)
        lr = (0.0028 if batch_size >= 96 else 0.0026) if device.type != "cpu" else 0.0020
        optimizer = torch.optim.AdamW(network.parameters(), lr=lr, weight_decay=6e-4)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=0.00008)

        dct_t = torch.from_numpy(_dct_matrix().T).to(device)
        mel_ramp = torch.linspace(-1.0, 1.0, BANDS, device=device).view(1, 1, BANDS)
        vtlp_hz, vtlp_c0, vtlp_step, low_taper = _vtlp_constants(device)
        band_idx = torch.arange(BANDS, device=device).view(1, 1, BANDS)
        time_idx = torch.arange(max_seq, device=device).view(1, max_seq, 1)
        ema_start = max(0, args.epochs - 20)
        ema_model = None
        pinned = device.type in ("xpu", "cuda")
        bufs = [
            _alloc_train_buffers(batch_size, max_seq, pinned=pinned),
            _alloc_train_buffers(batch_size, max_seq, pinned=pinned),
        ]
        event_mod = getattr(torch, device.type, None)
        event_cls = getattr(event_mod, "Event", None) if event_mod is not None else None
        buf_events = [None, None]
        non_blocking = pinned

        def _pack_slot(slot, idxs, max_n, pad_b):
            if buf_events[slot] is not None:
                buf_events[slot].synchronize()
            return _pack_train_cpu(bufs[slot], utterances, idxs, max_n, pad_batch=pad_b)

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pack_pool:
            for epoch in range(args.epochs):
                network.train()
                running = torch.zeros((), device=device)
                total_frames = torch.zeros((), device=device)
                epoch_specs = build_length_buckets(utterances, batch_size=batch_size, rng=rng, fixed_buckets=use_fixed)
                order = rng.permutation(len(epoch_specs))
                first_max, first_idxs, first_pad = epoch_specs[int(order[0])]
                fut = pack_pool.submit(_pack_slot, 0, first_idxs, first_max, first_pad)
                for k in range(len(order)):
                    slot = k & 1
                    ms_cpu, y_cpu, tgt_cpu = fut.result()
                    ms_dev = ms_cpu.to(device, non_blocking=non_blocking)
                    y_dev = y_cpu.to(device, non_blocking=non_blocking)
                    tgt_dev = tgt_cpu.to(device, non_blocking=non_blocking)
                    if event_cls is not None:
                        ev = event_cls()
                        ev.record()
                        buf_events[slot] = ev
                    if k + 1 < len(order):
                        nxt_max, nxt_idxs, nxt_pad = epoch_specs[int(order[k + 1])]
                        fut = pack_pool.submit(_pack_slot, (k + 1) & 1, nxt_idxs, nxt_max, nxt_pad)

                    bx = _augment_batch(ms_dev, dct_t, mel_ramp, vtlp_hz, vtlp_c0, vtlp_step, low_taper, band_idx, time_idx)
                    with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                        pred = network(bx)[:, LOOKAHEAD:]
                    pred = pred.float()
                    bsoft = tgt_dev[:, :, :5]
                    bconf = tgt_dev[:, :, 5]
                    bctrl = tgt_dev[:, :, 6:10]
                    bcmask = tgt_dev[:, :, 10]
                    bvalid = tgt_dev[:, :, 11]

                    log_probs = nn.functional.log_softmax(pred[:, :, :5], dim=-1)
                    ce = torch.where(
                        y_dev >= 0,
                        -log_probs.gather(2, y_dev.long().clamp_min(0).unsqueeze(-1)).squeeze(-1),
                        0.0,
                    )
                    kl = -(bsoft * log_probs).sum(dim=-1)
                    rel_sum = bconf.sum().clamp_min(1.0)
                    vowel_loss = ((0.65 * ce + 0.35 * kl) * bconf).sum() / rel_sum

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
                if epoch >= ema_start:
                    if ema_model is None:
                        ema_model = AveragedModel(network, multi_avg_fn=get_ema_multi_avg_fn(0.88))
                    ema_model.update_parameters(network)
                if hasattr(torch, "xpu") and device.type == "xpu":
                    torch.xpu.empty_cache()
                if epoch == 0 or (epoch + 1) % 5 == 0 or epoch + 1 == args.epochs:
                    print(f"Epoch {epoch + 1}/{args.epochs}, loss {float(running / total_frames.clamp_min(1.0)):.4f}", flush=True)
        del utterances, bufs, buf_events

        if ema_model is not None:
            network.load_state_dict(ema_model.module.state_dict())
        payload = pack_pyk6(network)
        rust.verify_weights(payload)
        network = network.to(device)
    network.eval()
    metrics = {
        "seed": SEED,
        "epochs": args.epochs,
        "format": "PYK6",
        "quantization": f"int8_group{WEIGHT_GROUP_SIZE}_f16_scale",
        "architecture": {
            "features": FEATURES,
            "channels": TCN_CHANNELS,
            "blocks": TCN_BLOCKS,
            "kernel": TCN_KERNEL,
            "dilations": list(TCN_DILATIONS),
            "block": "swiglu_causal_tcn",
            "norm": "layernorm",
            "outputs": OUTPUTS,
            "lookahead_ticks": LOOKAHEAD,
            "weight_group_size": WEIGHT_GROUP_SIZE,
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
        metrics["cv17_ja_revision"] = CV17_JA
        metrics["aituber_ja_revision"] = AITUBER_JA
        metrics["librispeech_revision"] = LIBRISPEECH
        metrics["cv1_en_revision"] = CV1_EN
        metrics["vctk_revision"] = VCTK
        metrics["character_voices_revision"] = EN_CHARACTER_VOICES
        metrics["cmudict_revision"] = CMUDICT_IPA
        metrics["japanese_ctc_revision"] = JAPANESE_TEACHER
        metrics["mandarin_ctc_revision"] = PHONE_TEACHER
        metrics["english_ctc_revision"] = ENGLISH_TEACHER
        metrics["alignment"] = "trilingual_ctc_with_teacher_distillation"
    metrics["normalization"] = "speech_gated_logmel32_cmvn_dct16_delta16"
    metrics["weight_layout"] = "channel_last_causal_swiglu_tcn"

    with torch.inference_mode():
        for name in eval_corpora:
            with np.load(cache_dir / f"{name}-validation.npz") as data:
                val_uts_count = int(data["utterances"])
                val_uts = unpack_utterances(data)
            val_batches = build_length_buckets(val_uts, batch_size=96 if device.type != "cpu" else 64, rng=None)
            preds_list = []
            y_list = []
            ctrl_list = []
            lvl_list = []
            raw_x_sel = []
            for max_n, idxs, _ in val_batches:
                bx_np, by_np, bctrl_np, bvalid_np = _pack_eval_batch(val_uts, idxs, max_n)
                p = network(torch.from_numpy(bx_np).to(device))[:, LOOKAHEAD:].cpu().numpy()
                for row_i in range(len(bx_np)):
                    n = int(bvalid_np[row_i].sum())
                    preds_list.append(p[row_i, :n])
                    y_list.append(by_np[row_i, :n])
                    ctrl_list.append(bctrl_np[row_i, :n])
                    lvl_list.append(bx_np[row_i, :n, SCALAR_START])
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

            cl_prob = expit(pred[:, 5])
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

            vo_prob = expit(pred[:, 6])
            vo_true = ctrl_val[:, 1] > 0.5
            vo_acc = float(((vo_prob > 0.5) == vo_true).mean())
            acc_prob = expit(pred[:, 7])
            br_prob = expit(pred[:, 8])
            metrics["validation"][name] = {
                "training_utterances": int(train_meta[name]["utterances"]) if name in train_meta else 0,
                "validation_utterances": val_uts_count,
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
    parser.add_argument("--cache-dir", type=Path, default=None, help="optional directory containing prepared .npz caches")
    parser.add_argument("--lib", type=Path, default=default_library_path(),
                        help="path to built pyoko_c shared library")
    parser.add_argument("--train-count", type=int, default=600, help="utterances per Whisper language (--weak-only)")
    parser.add_argument("--validation-count", type=int, default=128, help="validation utterances per FLEURS language")
    parser.add_argument("--thchs-count", type=int, default=1800, help="training utterances for THCHS-30")
    parser.add_argument("--csemotions-count", type=int, default=2800, help="training utterances for CSEMOTIONS")
    parser.add_argument("--cv17-count", type=int, default=11000, help="training utterances for Common Voice 17.0 ZH")
    parser.add_argument("--cv8-count", type=int, default=3400, help="training utterances for Common Voice 8.0 JA")
    parser.add_argument("--cv17-ja-count", type=int, default=6000, help="training utterances for Common Voice 17.0 JA")
    parser.add_argument("--aituber-count", type=int, default=6500, help="training utterances for AItuber Persona Voices JA")
    parser.add_argument("--librispeech-count", type=int, default=5000, help="training utterances for LibriSpeech ASR EN")
    parser.add_argument("--cv1-en-count", type=int, default=8500, help="training utterances for Common Voice 1.0 EN")
    parser.add_argument("--vctk-count", type=int, default=5000, help="training utterances for VCTK EN")
    parser.add_argument("--character-en-count", type=int, default=1450, help="training utterances for LAION Character Voices EN")
    parser.add_argument("--phone-validation-count", type=int, default=160, help="validation utterances for THCHS-30 & FLEURS JA/EN CTC")
    parser.add_argument("--rich-validation-count", type=int, default=450, help="validation utterances for CSEMOTIONS, CV17 ZH/JA, CV8 JA, LibriSpeech & VCTK")
    parser.add_argument("--cv1-en-validation-count", type=int, default=800, help="validation utterances for Common Voice 1.0 EN unseen speakers")
    parser.add_argument("--character-en-validation-count", type=int, default=250, help="validation utterances for LAION Character Voices EN unseen archetypes")
    parser.add_argument("--aituber-validation-count", type=int, default=800, help="validation utterances for AItuber JA unseen personas")
    parser.add_argument("--weak-only", action="store_true", help="use only Whisper-aligned FLEURS")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=None, help="override mini-batch size (default 96 GPU/XPU, 32 CPU)")
    parser.add_argument("--no-bf16", action="store_true", help="disable bfloat16 autocast on GPU/XPU")
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--fleurs-revision", default=FLEURS)
    parser.add_argument("--train-only", action="store_true", help="reuse the prepared .npz files")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--eval-only", action="store_true", help="evaluate an existing PYK6 acoustic.pyk without training")
    args = parser.parse_args()
    if min(
        args.train_count, args.validation_count, args.thchs_count,
        args.csemotions_count, args.cv17_count, args.cv8_count, args.cv17_ja_count,
        args.aituber_count, args.librispeech_count, args.cv1_en_count,
        args.vctk_count, args.character_en_count,
        args.phone_validation_count, args.rich_validation_count,
        args.cv1_en_validation_count, args.character_en_validation_count, args.aituber_validation_count,
        args.epochs, args.threads,
        args.batch_size if args.batch_size is not None else 1,
    ) < 1:
        parser.error("sample counts, epochs, batch-size and threads must be positive")
    if (args.train_only and args.prepare_only) or (args.eval_only and args.prepare_only):
        parser.error("select at most one stage override")
    torch.set_num_threads(args.threads)
    device = select_device(args.device)
    rust = RustFrontend(args.lib)
    print(f"Using training device: {device}", flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.cache_dir is not None:
        args.cache_dir.mkdir(parents=True, exist_ok=True)
    if not args.train_only and not args.eval_only:
        prepare(args, device, rust, validation_only=not args.weak_only)
        if not args.weak_only:
            prepare_timed(args, device, rust)
    if not args.prepare_only:
        train(args, device, rust)


if __name__ == "__main__":
    main()
