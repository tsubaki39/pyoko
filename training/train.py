#!/usr/bin/env python3
"""Train the 90×32×8 causal student on aligned Mandarin and Japanese PCM."""
import argparse
import hashlib
import io
import json
import math
import os
import re
import shutil
import struct
import subprocess
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
from pykakasi import kakasi
from pypinyin import lazy_pinyin
from scipy.ndimage import median_filter, uniform_filter1d
from scipy.signal import resample_poly
from torch import nn
from transformers import AutoTokenizer, WhisperFeatureExtractor, WhisperModel

from hub import FLEURS, JAPANESE_TEACHER, LANGUAGES, THCHS, THCHS_TRAIN, THCHS_VALIDATION, WHISPER
from phones import JapanesePhoneTeacher, labeled_phones

RATE = 16_000
FEATURES = 30
VOWELS = "aiueo"
SEED = 1729
TIMED_DATA = ("thchs30", "ja_phone_ctc")
FEATURE_ARRAYS = ("x", "vowel", "confidence", "controls")
JAPANESE_VOWEL_DELAY_TICKS = 4


class FeatureReader:
    def __init__(self, program):
        self.pipe = subprocess.Popen([str(program.resolve())], stdin=subprocess.PIPE, stdout=subprocess.PIPE)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.pipe.stdin.close()
        self.pipe.stdout.close()
        self.pipe.wait()

    def __call__(self, audio):
        self.pipe.stdin.write(struct.pack("<I", len(audio)))
        self.pipe.stdin.write(audio.astype("<f4", copy=False).tobytes())
        self.pipe.stdin.flush()
        raw_count = self.pipe.stdout.read(4)
        if len(raw_count) != 4:
            raise RuntimeError("Rust feature extractor terminated")
        count, = struct.unpack("<I", raw_count)
        return np.frombuffer(self.pipe.stdout.read(count * FEATURES * 4), "<f4").reshape(count, FEATURES)


def pronunciation(text, lang, converter):
    """Return reference character spans and their sequences of mouth gestures."""
    if lang == "cmn_hans_cn":
        result = []
        for i, syllable in enumerate(lazy_pinyin(text, errors=lambda chars: list(chars))):
            if not ("\u3400" <= text[i] <= "\u9fff"):
                continue
            if syllable.startswith(("zi", "ci", "si", "zhi", "chi", "shi", "ri")) and syllable.endswith("i"):
                vowels = ["i"]
            elif syllable.endswith("ong"):
                vowels = ["o"]
            else:
                vowels = [v for v in syllable.replace("ü", "u").replace("v", "u").replace("ê", "e") if v in VOWELS]
            if vowels:
                result.append((i, i + 1, (["closed"] if syllable.startswith(("b", "p", "m")) else []) + vowels))
        return result
    result = []
    cursor = 0
    for segment in converter.convert(text):
        end = cursor + len(segment["orig"])
        reading = segment["hepburn"].lower()
        gestures = []
        for mora in re.finditer(r"([bcdfghjklmnpqrstvwxyz]*)([aiueo])", reading):
            if mora[1] and mora[1][-1] in "bmp":
                gestures.append("closed")
            gestures.append(mora[2])
        if gestures:
            result.append((cursor, end, gestures))
        cursor = end
    return result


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
    def __init__(self, directory):
        self.extract = WhisperFeatureExtractor.from_pretrained(directory, local_files_only=True)
        self.tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True, use_fast=True)
        self.model = WhisperModel.from_pretrained(directory, local_files_only=True, attn_implementation="eager").eval()
        config = json.loads((directory / "generation_config.json").read_text(encoding="utf-8"))
        self.heads = config["alignment_heads"]
        self.prefix = {lang: [self.model.config.decoder_start_token_id, config["lang_to_id"][f"<|{lang}|>"],
                              config["task_to_id"]["transcribe"], config["no_timestamps_token_id"]]
                       for lang in ("zh", "ja")}
        self.converter = kakasi()

    @torch.inference_mode()
    def __call__(self, audio, text, language):
        encoded = self.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        tokens, offsets = encoded.input_ids, encoded.offset_mapping
        if not tokens or len(tokens) > 220:
            return []
        prompt = self.prefix["ja" if language == "ja_jp" else "zh"]
        features = self.extract(audio, sampling_rate=RATE, return_tensors="pt").input_features
        out = self.model(input_features=features, decoder_input_ids=torch.tensor([prompt + tokens]),
                         output_attentions=True, use_cache=False)
        frames = min(features.shape[-1] // 2, math.ceil(len(audio) / 320))
        weights = torch.stack([out.cross_attentions[layer][0, head, len(prompt) - 1:, :frames]
                               for layer, head in self.heads])
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        weights = (weights - weights.mean(dim=-2, keepdim=True)) / weights.std(dim=-2, keepdim=True).clamp_min(1e-6)
        smooth = median_filter(weights.numpy(), size=(1, 1, 5)).mean(axis=0)
        times = token_boundaries(smooth) * 0.02
        return timed_visemes(pronunciation(text, language, self.converter), offsets, times)


def labels(features, spans):
    level, crossings, periodic, delta, high, drop = features[:, 24:].T
    activity = np.clip((level - 0.16) * 2.3, 0, 1)
    local = uniform_filter1d(level, size=31, mode="nearest")
    closure = np.clip(2.0 * drop - 0.35, 0, 0.5)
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
            closure[distance < 0.47] = 1
        else:
            valid = (distance < 0.38) & (activity > 0.26) & (periodic > 0.42)
            score = (1.0 - np.minimum(1.0, distance * 2)) * periodic
            take = valid & (score > confidence)
            target[take] = VOWELS.index(shape)
            confidence[take] = score[take]
    history = np.pad(features, ((2, 0), (0, 0)))
    context = np.concatenate([history[i:i + len(features)] for i in range(3)], axis=1)
    control = np.stack((closure, accent, breath), axis=1).astype(np.float32)
    return context, target, confidence, control


def read_audio(raw):
    audio, rate = sf.read(io.BytesIO(raw["bytes"]), dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if rate != RATE:
        divisor = math.gcd(rate, RATE)
        audio = resample_poly(audio, RATE // divisor, rate // divisor)
    return audio


def extract_examples(source, columns, extract, align, limit, rng, status):
    parquet = pq.ParquetFile(source)
    rows = []
    for group in rng.permutation(parquet.num_row_groups):
        batch = parquet.read_row_group(int(group), columns=columns)
        for index in rng.permutation(len(batch)):
            row = {name: batch[name][int(index)].as_py() for name in columns}
            audio = read_audio(row["audio"])
            if not RATE * 0.3 <= len(audio) <= RATE * 24:
                continue
            item = labels(extract(audio), align(row, audio))
            if (item[1] >= 0).sum() < 10:
                continue
            rows.append(item)
            if len(rows) % 25 == 0:
                print(f"{status}: {len(rows)}/{limit}", flush=True)
            if len(rows) == limit:
                return rows
    raise RuntimeError(f"only {len(rows)} suitable samples in {source} (requested {limit})")


def prepare(args):
    # These four caches are one seeded traversal, so rebuild the set after a partial run.
    files = [args.output / f"{language}-{split}.npz" for language in LANGUAGES
             for split in ("train", "validation")]
    limits = (args.train_count, args.validation_count) * len(LANGUAGES)
    if all(cache_matches(path, count) for path, count in zip(files, limits)):
        print("Using the prepared Whisper features", flush=True)
        return
    rng = np.random.default_rng(SEED)
    align = Aligner(args.data / "whisper-tiny")
    with FeatureReader(args.features) as extract:
        for language in LANGUAGES:
            for split, limit in (("train", args.train_count), ("validation", args.validation_count)):
                cache = args.output / f"{language}-{split}.npz"
                source = args.data / f"fleurs/{language}/{split}/0000.parquet"
                def align_reference(row, audio):
                    text = row["transcription"]
                    return align(audio, text, language) if text else []

                rows = extract_examples(source, ["audio", "transcription"], extract,
                                        align_reference, limit, rng, f"{language} {split}")
                save_features(cache, rows)


def save_features(cache, rows):
    arrays = dict(zip(FEATURE_ARRAYS, map(np.concatenate, zip(*rows))))
    temporary = cache.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, **arrays, utterances=len(rows))
    temporary.replace(cache)
    print(f"Saved {cache} with {len(arrays['vowel'])} frames", flush=True)


def cache_matches(path, count):
    if not path.exists():
        return False
    with np.load(path) as data:
        return int(data["utterances"]) == count


def prepare_timed(args):
    japanese = None
    with FeatureReader(args.features) as extract:
        for data_index, corpus in enumerate(TIMED_DATA):
            for split_index, (split, limit) in enumerate((("train", args.phone_count),
                                                         ("validation", args.phone_validation_count))):
                cache = args.output / f"{corpus}-{split}.npz"
                if cache_matches(cache, limit):
                    print(f"Using {cache}", flush=True)
                    continue
                if corpus == "thchs30":
                    source = args.data / "thchs30" / (THCHS_TRAIN if split == "train" else THCHS_VALIDATION)
                    columns = ["audio", "phones", "phone_starts", "phone_ends"]
                    align = lambda row, _: labeled_phones(row)
                else:
                    source = args.data / f"fleurs/ja_jp/{split}/0000.parquet"
                    columns = ["audio"]
                    if japanese is None:
                        japanese = JapanesePhoneTeacher(args.data / "japanese-hubert-v2")

                    def align(_, audio):
                        return japanese(audio)
                rng = np.random.default_rng(SEED + 10 + data_index * 2 + split_index)
                rows = extract_examples(source, columns, extract, align, limit, rng, f"{corpus} {split}")
                save_features(cache, rows)


def training_arrays(data, name):
    x, y, confidence, controls = [data[key] for key in FEATURE_ARRAYS]
    if name == "ja_phone_ctc":
        # Bring HuBERT vowel emissions onto the PCM analyzer's frame clock.
        # Frames following early emissions can still belong to an unvoiced onset.
        shift = JAPANESE_VOWEL_DELAY_TICKS
        shifted = np.flatnonzero(y[:-shift] >= 0) + shift
        shifted = shifted[(x[shifted, 84] > 0.27) & (x[shifted, 86] > 0.42)]
        # A new utterance has two zero-filled history rows.
        same_utterance = np.ones(len(shifted), dtype=bool)
        for step in range(shift):
            same_utterance &= (x[shifted - step, :2 * FEATURES] != 0).any(axis=1)
        shifted = shifted[same_utterance]
        target = np.full_like(y, -1)
        reliability = np.zeros_like(confidence)
        target[shifted] = y[shifted - shift]
        reliability[shifted] = confidence[shifted - shift]
        y, confidence = target, reliability
    return x, y, confidence, controls


def train(args):
    torch.manual_seed(SEED)
    corpora = LANGUAGES if args.weak_only else LANGUAGES + TIMED_DATA
    train_data = {name: np.load(args.output / f"{name}-train.npz") for name in corpora}
    arrays = [training_arrays(data, name) for name, data in train_data.items()]
    x, y, confidence, controls = [torch.from_numpy(np.concatenate(values)) for values in zip(*arrays)]
    del arrays
    if not args.weak_only:
        weak_rows = sum(len(train_data[name]["vowel"]) for name in LANGUAGES)
        confidence[:weak_rows] *= 0.17
    valid_target = y >= 0
    counts = y[valid_target].bincount(minlength=5).clamp_min(1)
    weights = ((counts.float().mean() / counts) ** 0.5).clamp(0.4, 2.5)
    network = nn.Sequential(nn.Linear(90, 32), nn.ReLU(), nn.Linear(32, 8))
    optimizer = torch.optim.AdamW(network.parameters(), lr=0.005)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=0.0004)
    for epoch in range(args.epochs):
        running = 0.0
        for index in torch.randperm(len(x)).split(1024):
            pred = network(x[index])
            vowel = nn.functional.cross_entropy(pred[:, :5], y[index], weight=weights,
                                                ignore_index=-1, reduction="none")
            reliability = confidence[index]
            loss = (vowel * reliability).sum() / reliability.sum().clamp_min(1)
            loss = loss + 0.55 * nn.functional.binary_cross_entropy_with_logits(
                pred[:, 5:], controls[index], pos_weight=torch.tensor([2.4, 1.1, 1.7]))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running += loss.item() * len(index)
        schedule.step()
        if epoch % 5 == 0 or epoch + 1 == args.epochs:
            print(f"Epoch {epoch + 1}/{args.epochs}, loss {running / len(x):.4f}", flush=True)
    metrics = {"seed": SEED, "epochs": args.epochs, "fleurs_revision": args.fleurs_revision,
               "whisper_revision": WHISPER, "validation": {},
               "tool_versions": {"torch": torch.__version__, "numpy": np.__version__}}
    if not args.weak_only:
        metrics["thchs30_revision"] = THCHS
        metrics["japanese_ctc_revision"] = JAPANESE_TEACHER
        metrics["japanese_vowel_delay_ticks"] = JAPANESE_VOWEL_DELAY_TICKS
    with torch.inference_mode():
        for name in corpora:
            data = np.load(args.output / f"{name}-validation.npz")
            x_validation, y_validation, _, _ = training_arrays(data, name)
            selected = y_validation >= 0
            actual = y_validation[selected]
            pred = network(torch.from_numpy(x_validation)).numpy()
            predicted = pred[selected, :5].argmax(axis=1)
            matrix = np.bincount(actual * 5 + predicted, minlength=25).reshape(5, 5)
            metrics["validation"][name] = {
                "training_utterances": int(train_data[name]["utterances"]),
                "validation_utterances": int(data["utterances"]),
                "vowel_frames": int(selected.sum()),
                "accuracy": float((actual == predicted).mean()),
                "majority_class_accuracy": float(np.bincount(actual).max() / len(actual)),
                "confusion_aiueo": matrix.tolist(),
            }
    tensors = [network[0].weight, network[0].bias, network[2].weight, network[2].bias]
    payload = struct.pack("<4s4H", b"PYK1", 90, 32, 8, 0)
    payload += b"".join(t.detach().numpy().astype("<f4", copy=False).tobytes() for t in tensors)
    (args.output / "acoustic.pyk").write_bytes(payload)
    metrics["sha256"] = hashlib.sha256(payload).hexdigest()
    (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    card = (Path(__file__).parent / "model-card.md").read_text(encoding="utf-8")
    (args.output / "README.md").write_text(card, encoding="utf-8")
    for name in ("LICENSE-MIT", "LICENSE-APACHE"):
        shutil.copyfile(Path(__file__).resolve().parents[1] / name, args.output / name)
    print(json.dumps(metrics, indent=2), flush=True)


def main():
    default_binary = "target/release/pyoko-features" + (".exe" if os.name == "nt" else "")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("training/data"))
    parser.add_argument("--output", type=Path, default=Path("training/runs/fleurs"))
    parser.add_argument("--features", type=Path, default=Path(default_binary))
    parser.add_argument("--train-count", type=int, default=240, help="utterances per language")
    parser.add_argument("--validation-count", type=int, default=48, help="utterances per language")
    parser.add_argument("--phone-count", type=int, default=360, help="training utterances per phone source")
    parser.add_argument("--phone-validation-count", type=int, default=64)
    parser.add_argument("--weak-only", action="store_true", help="use only Whisper-aligned FLEURS")
    parser.add_argument("--epochs", type=int, default=36)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--fleurs-revision", default=FLEURS)
    parser.add_argument("--train-only", action="store_true", help="reuse the prepared .npz files")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if min(args.train_count, args.validation_count, args.phone_count, args.phone_validation_count,
           args.epochs, args.threads) < 1:
        parser.error("sample counts, epochs and threads must be positive")
    if args.train_only and args.prepare_only:
        parser.error("select at most one stage override")
    torch.set_num_threads(args.threads)
    args.output.mkdir(parents=True, exist_ok=True)
    if not args.train_only:
        prepare(args)
        if not args.weak_only:
            prepare_timed(args)
    if not args.prepare_only:
        train(args)


if __name__ == "__main__":
    main()
