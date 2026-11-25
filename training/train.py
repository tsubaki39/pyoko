#!/usr/bin/env python3
"""Train the 150×96×48×8 causal EMA-CMN student on aligned Mandarin and Japanese PCM."""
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
from phones import JapanesePhoneTeacher, labeled_phones, select_device

RATE = 16_000
BANDS = 24
FEATURES = 30
STRIDED_LAGS = (6, 4, 2, 1, 0)
INPUTS = FEATURES * len(STRIDED_LAGS)
HIDDEN1 = 96
HIDDEN2 = 48
OUTPUTS = 8
VOWELS = "aiueo"
SEED = 1729
TIMED_DATA = ("thchs30", "ja_phone_ctc")
FEATURE_ARRAYS = ("x", "vowel", "confidence", "controls", "closure_mask")
CACHE_VERSION = 2
EMA_ALPHA_ACTIVE = 0.015
EMA_ALPHA_IDLE = 0.001
SPECTRUM_BIN_EDGES = (
    1, 4, 6, 8, 10, 12, 14, 16, 19, 22, 26, 31, 37, 44, 51, 59, 68, 78, 90, 104, 120, 140, 162,
    194, 257,
)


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
    def __init__(self, directory, device=None):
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
        self.converter = kakasi()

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
        return timed_visemes(pronunciation(text, language, self.converter), offsets, times)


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
            if len(rows) % 50 == 0:
                print(f"{status}: {len(rows)}/{limit}", flush=True)
            if len(rows) == limit:
                return rows
    raise RuntimeError(f"only {len(rows)} suitable samples in {source} (requested {limit})")


def prepare(args, device):
    # These four caches are one seeded traversal, so rebuild the set after a partial run.
    files = [args.output / f"{language}-{split}.npz" for language in LANGUAGES
             for split in ("train", "validation")]
    limits = (args.train_count, args.validation_count) * len(LANGUAGES)
    if all(cache_matches(path, count) for path, count in zip(files, limits)):
        print("Using the prepared Whisper features", flush=True)
        return
    rng = np.random.default_rng(SEED)
    align = Aligner(args.data / "whisper-tiny", device=device)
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


def prepare_timed(args, device):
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
                    columns = ["audio", "transcription"]
                    if japanese is None:
                        japanese = JapanesePhoneTeacher(args.data / "japanese-hubert-v2", device=device)

                    def align(row, audio):
                        text = row["transcription"]
                        return japanese.align(audio, text) if text else japanese(audio)
                rng = np.random.default_rng(SEED + 10 + data_index * 2 + split_index)
                rows = extract_examples(source, columns, extract, align, limit, rng, f"{corpus} {split}")
                save_features(cache, rows)


def build_ema_strided(raw_x, lengths):
    """Apply causal EMA-CMN per utterance and pack strided [t-6, t-4, t-2, t-1, t] frames."""
    total = len(raw_x)
    normed = np.empty_like(raw_x, dtype=np.float32)
    out = np.zeros((total, INPUTS), dtype=np.float32)
    cursor = 0
    for length in lengths:
        length = int(length)
        end = cursor + length
        seg = raw_x[cursor:end]
        ema = seg[0, :BANDS].copy()
        normed[cursor, :BANDS] = 0.0
        normed[cursor, BANDS:] = seg[0, BANDS:]
        for t in range(1, length):
            alpha = EMA_ALPHA_ACTIVE if seg[t, BANDS] > 0.25 else EMA_ALPHA_IDLE
            ema = (1.0 - alpha) * ema + alpha * seg[t, :BANDS]
            normed[cursor + t, :BANDS] = seg[t, :BANDS] - ema
            normed[cursor + t, BANDS:] = seg[t, BANDS:]
        for slot, lag in enumerate(STRIDED_LAGS):
            if lag == 0:
                out[cursor:end, slot * FEATURES:(slot + 1) * FEATURES] = normed[cursor:end]
            elif length > lag:
                out[cursor + lag:end, slot * FEATURES:(slot + 1) * FEATURES] = normed[cursor:end - lag]
        cursor = end
    return out


def training_arrays(data, name):
    raw_x, y, confidence, controls, closure_mask = [data[key] for key in FEATURE_ARRAYS]
    x = build_ema_strided(raw_x, data["lengths"])
    if name in LANGUAGES:
        closure_mask = closure_mask * 0.15
    return x, y, confidence, controls, closure_mask


def dsp_predict(raw_x):
    """Mirror Rust Dsp::infer formant estimation on raw 30-dim feature frames."""
    centers = np.array([
        31.25 * math.sqrt(SPECTRUM_BIN_EDGES[i] * SPECTRUM_BIN_EDGES[i + 1])
        for i in range(3, BANDS)
    ], dtype=np.float32)
    formants = [(750.0, 1350.0), (310.0, 2450.0), (340.0, 950.0), (480.0, 2050.0), (520.0, 1100.0)]
    bands = raw_x[:, 3:BANDS]
    scores = []
    for f1, f2 in formants:
        p1 = np.max(bands - np.abs(np.log2(centers / f1)) * 0.67, axis=1)
        p2 = np.max(bands - np.abs(np.log2(centers / f2)) * 0.67, axis=1)
        scores.append(0.58 * p1 + 0.42 * p2)
    return np.stack(scores, axis=1).argmax(axis=1)


def pearson(a, b):
    a_c = a - a.mean()
    b_c = b - b.mean()
    denom = float(np.sqrt((a_c * a_c).sum() * (b_c * b_c).sum()))
    return float((a_c * b_c).sum() / denom) if denom > 1e-8 else 0.0


def train(args, device):
    torch.manual_seed(SEED)
    corpora = LANGUAGES if args.weak_only else LANGUAGES + TIMED_DATA
    train_data = {name: np.load(args.output / f"{name}-train.npz") for name in corpora}
    arrays = [training_arrays(data, name) for name, data in train_data.items()]
    x_np, y_np, conf_np, ctrl_np, cmask_np = map(np.concatenate, zip(*arrays))
    del arrays
    if not args.weak_only:
        cmn_rows = len(train_data["cmn_hans_cn"]["vowel"])
        ja_weak_rows = len(train_data["ja_jp"]["vowel"])
        thchs_rows = len(train_data["thchs30"]["vowel"])
        conf_np[:cmn_rows] *= 0.08
        conf_np[cmn_rows:cmn_rows + ja_weak_rows] = 0.0
        conf_np[cmn_rows + ja_weak_rows + thchs_rows:] *= 1.35

    x = torch.from_numpy(x_np).to(device)
    y = torch.from_numpy(y_np).to(device)
    confidence = torch.from_numpy(conf_np).to(device)
    controls = torch.from_numpy(ctrl_np).to(device)
    closure_mask = torch.from_numpy(cmask_np).to(device)

    pos_cl = float(((ctrl_np[:, 0] > 0.8) * cmask_np).sum())
    neg_cl = float(((ctrl_np[:, 0] <= 0.8) * cmask_np).sum())
    cl_pos_weight = torch.tensor([min(8.0, max(2.0, neg_cl / max(1.0, pos_cl) * 0.35))], device=device)
    ctrl_pos_weight = torch.tensor([1.1, 1.7], device=device)

    tilt_ramp = torch.linspace(-1.0, 1.0, BANDS, device=device)
    network = nn.Sequential(
        nn.Linear(INPUTS, HIDDEN1),
        nn.ReLU(),
        nn.Linear(HIDDEN1, HIDDEN2),
        nn.ReLU(),
        nn.Linear(HIDDEN2, OUTPUTS),
    ).to(device)
    batch_size = 8192 if device.type != "cpu" else 2048
    lr = 0.005 if device.type != "cpu" else 0.004
    optimizer = torch.optim.AdamW(network.parameters(), lr=lr, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=0.00025)

    for epoch in range(args.epochs):
        network.train()
        running = 0.0
        for index in torch.randperm(len(x), device=device).split(batch_size):
            xb = x[index].clone()
            # Mild spectral tilt + jitter augmentation on EMA-normalized bands across all context slots.
            tilt = (torch.rand((len(xb), 1), device=device) * 2.0 - 1.0) * 0.06
            band_delta = tilt * tilt_ramp + torch.randn((len(xb), BANDS), device=device) * 0.010
            for slot in range(len(STRIDED_LAGS)):
                off = slot * FEATURES
                xb[:, off:off + BANDS] += band_delta

            pred = network(xb)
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
        "tool_versions": {"torch": torch.__version__, "numpy": np.__version__},
    }
    if not args.weak_only:
        metrics["thchs30_revision"] = THCHS
        metrics["japanese_ctc_revision"] = JAPANESE_TEACHER
        metrics["japanese_alignment"] = "ctc_viterbi_forced"

    cpu_net = network.cpu()
    with torch.inference_mode():
        for name in corpora:
            data = np.load(args.output / f"{name}-validation.npz")
            x_validation, y_validation, _, ctrl_val, cmask_val = training_arrays(data, name)
            selected = y_validation >= 0
            actual = y_validation[selected]
            pred = cpu_net(torch.from_numpy(x_validation)).numpy()
            predicted = pred[selected, :5].argmax(axis=1)
            dsp_pred = dsp_predict(data["x"][selected])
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
                "training_utterances": int(train_data[name]["utterances"]),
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
        cpu_net[0].weight, cpu_net[0].bias,
        cpu_net[2].weight, cpu_net[2].bias,
        cpu_net[4].weight, cpu_net[4].bias,
    ]
    payload = struct.pack("<4s4H", b"PYK2", INPUTS, HIDDEN1, HIDDEN2, OUTPUTS)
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
    parser.add_argument("--train-count", type=int, default=600, help="utterances per Whisper language")
    parser.add_argument("--validation-count", type=int, default=128, help="utterances per Whisper language")
    parser.add_argument("--phone-count", type=int, default=1600, help="training utterances per phone source")
    parser.add_argument("--phone-validation-count", type=int, default=160)
    parser.add_argument("--weak-only", action="store_true", help="use only Whisper-aligned FLEURS")
    parser.add_argument("--epochs", type=int, default=42)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--device", default="auto")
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
    device = select_device(args.device)
    print(f"Using training device: {device}", flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    if not args.train_only:
        prepare(args, device)
        if not args.weak_only:
            prepare_timed(args, device)
    if not args.prepare_only:
        train(args, device)


if __name__ == "__main__":
    main()
