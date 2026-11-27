"""Shared Hugging Face CTC forced-alignment engine, device selection, and viseme mapping."""

import json
import unicodedata
from itertools import groupby
from pathlib import Path

import numpy as np
import torch
import torchaudio
from transformers import AutoFeatureExtractor

GROUPS = {
    "a": "aɑɐæʌ",
    "i": "iɪɨɿʅ",
    "u": "uʊyʉʏɯ",
    "e": "eɛəɤɜɘɵ",
    "o": "oɔɒ",
    "closed": "pbm",
}


def select_device(requested="auto"):
    """Select CUDA, Intel Arc XPU, Apple MPS, or CPU cleanly."""
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return torch.device("xpu")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def viseme(phone):
    normalized = unicodedata.normalize("NFD", phone).lower()
    first = normalized[:1]
    return next((shape for shape, letters in GROUPS.items() if first and first in letters), None)


def labeled_phones(row):
    return [
        (start, end, shape)
        for start, end, phone in zip(row["phone_starts"], row["phone_ends"], row["phones"])
        if (shape := viseme(phone))
    ]


def spans_from_ctc_peaks(
    raw,
    duration,
    stride,
    offset,
    vowel_map,
    labial_phones,
    pause_phones=(),
    max_left=0.06,
    max_right=0.14,
    closure_pad=(0.025, 0.015),
    rising_diphthongs=(),
    rising_left=0.015,
    closing_diphthongs=(),
    closing_right=0.020,
    cap_right=False,
):
    """Expand CTC alignment runs into symmetric midpoint spans constrained by neighbors and pauses."""
    spans = []
    for idx, (a, b, phone) in enumerate(raw):
        if phone in pause_phones:
            continue
        ts_raw = max(0.0, a * stride + offset - 1.0)
        te_raw = b * stride + offset - 1.0
        prev_end = (raw[idx - 1][1] * stride + offset - 1.0) if idx > 0 else 0.0
        next_start = (raw[idx + 1][0] * stride + offset - 1.0) if idx + 1 < len(raw) else duration
        prev_is_pause = (idx == 0) or (raw[idx - 1][2] in pause_phones)
        next_is_pause = (idx + 1 >= len(raw)) or (raw[idx + 1][2] in pause_phones)
        shape = vowel_map.get(phone)
        if shape is not None:
            left = (
                max(0.0, ts_raw - 0.03)
                if prev_is_pause
                else max(prev_end, ts_raw - max_left, 0.5 * (prev_end + ts_raw))
            )
            if not prev_is_pause and phone in rising_diphthongs:
                left = max(left, ts_raw - rising_left)
            right = (
                min(duration, next_start, te_raw + 0.06)
                if next_is_pause
                else min(duration, next_start, te_raw + max_right, 0.5 * (te_raw + next_start))
            )
            if phone in closing_diphthongs:
                right = min(right, te_raw + closing_right)
            ts = left
            te = (
                min(duration, next_start, max(te_raw + 0.015, right))
                if cap_right
                else max(te_raw + 0.02, right)
            )
            if te > ts:
                spans.append((ts, te, shape))
        elif phone in labial_phones:
            cs = max(0.0, ts_raw - closure_pad[0])
            ce = min(duration, next_start, te_raw + closure_pad[1])
            if ce > cs:
                spans.append((cs, ce, "closed"))
    return spans


class _CtcPhoneTeacher:
    """Shared Hugging Face CTC inference, forced alignment, and fallback decoding."""

    def __init__(self, directory, model_cls, blank_token, device=None):
        directory = Path(directory)
        self.device = torch.device(device) if device is not None else select_device()
        self.extract = AutoFeatureExtractor.from_pretrained(directory, local_files_only=True)
        self.model = (
            model_cls.from_pretrained(directory, local_files_only=True).eval().to(self.device)
        )
        self.vocab = json.loads((directory / "vocab.json").read_text(encoding="utf-8"))
        self.id_to_phone = {index: phone for phone, index in self.vocab.items()}
        self.blank = self.vocab.get(blank_token, 0)
        self.stride = int(np.prod(self.model.config.conv_stride)) / self.extract.sampling_rate
        receptive = 1
        for kernel, stride in reversed(
            list(zip(self.model.config.conv_kernel, self.model.config.conv_stride))
        ):
            receptive = (receptive - 1) * stride + kernel
        self.offset = receptive / (2 * self.extract.sampling_rate)
        self.labels = {}

    def _vowel_projection(self):
        vowels = "aiueo"
        proj = torch.zeros((self.model.config.vocab_size, 5), dtype=torch.float32)
        for tok_id, shape in self.labels.items():
            if shape in vowels:
                proj[tok_id, vowels.index(shape)] = 1.0
        return proj

    @torch.no_grad()
    def _logits(self, audio):
        rate = self.extract.sampling_rate
        padded = np.pad(audio, (rate, rate // 2))
        values = self.extract(padded, sampling_rate=rate, return_tensors="pt")
        input_values = values["input_values"]
        raw_len = input_values.shape[1]
        real_frames = int(self.model._get_feat_extract_output_lengths(raw_len))
        if self.device.type == "xpu":
            buckets = (4 * rate, 8 * rate, 12 * rate, 16 * rate, 20 * rate, 26 * rate)
            target_len = next(
                (b for b in buckets if b >= raw_len), ((raw_len + rate - 1) // rate) * rate
            )
            if target_len > raw_len:
                mask = torch.zeros((1, target_len), dtype=torch.long)
                mask[:, :raw_len] = 1
                padded_iv = torch.zeros((1, target_len), dtype=input_values.dtype)
                padded_iv[:, :raw_len] = input_values
                inputs = {
                    "input_values": padded_iv.to(self.device),
                    "attention_mask": mask.to(self.device),
                }
            else:
                inputs = {"input_values": input_values.to(self.device)}
        else:
            inputs = {k: v.to(self.device) for k, v in values.items()}
        return self.model(**inputs).logits[0, :real_frames].cpu()

    def _align_tokens(
        self,
        audio,
        phones,
        fold_groups,
        vowel_map,
        labial_phones,
        pause_phones=(),
        normalize_phone=lambda p: p,
        strict=False,
        min_lp=-0.35,
        return_soft=False,
        span_kwargs=None,
        refine_raw=None,
        target_tags=None,
    ):
        if len(phones) < 2:
            spans = [] if strict else self(audio)
            return (spans, None) if return_soft else spans
        logits = self._logits(audio)
        if logits.shape[0] < len(phones):
            spans = [] if strict else self(audio)
            return (spans, None) if return_soft else spans
        log_probs = logits.log_softmax(dim=-1)
        for group_idxs in fold_groups:
            merged = torch.logsumexp(log_probs[:, group_idxs], dim=-1)
            for idx in group_idxs:
                log_probs[:, idx] = merged

        targets = torch.tensor([self.vocab[p] for p in phones], dtype=torch.int32)
        aligned, scores = torchaudio.functional.forced_align(
            log_probs.unsqueeze(0), targets.unsqueeze(0), blank=self.blank
        )
        if strict and float(scores[0].mean()) < min_lp:
            return ([], None) if return_soft else []

        raw = []
        run_idx = 0
        for tok, group in groupby(enumerate(aligned[0].tolist()), key=lambda item: item[1]):
            if tok == self.blank:
                continue
            indices = [idx for idx, _ in group]
            tag = (
                target_tags[run_idx]
                if target_tags is not None and run_idx < len(phones)
                else self.id_to_phone.get(tok, "")
            )
            run_idx += 1
            if tag:
                raw.append((indices[0], indices[-1], normalize_phone(tag)))
        if target_tags is not None and run_idx != len(phones):
            raise RuntimeError(f"CTC run mismatch: {run_idx} runs vs {len(phones)} targets")

        probs = logits.softmax(dim=-1) if (return_soft or refine_raw is not None) else None
        if refine_raw is not None:
            raw = refine_raw(raw, probs)

        duration = len(audio) / self.extract.sampling_rate
        spans = spans_from_ctc_peaks(
            raw,
            duration,
            self.stride,
            self.offset,
            vowel_map,
            labial_phones,
            pause_phones=pause_phones,
            **(span_kwargs or {}),
        )
        if not return_soft:
            return spans
        if not hasattr(self, "_vproj"):
            self._vproj = self._vowel_projection()
        v_raw = (probs @ self._vproj).numpy()
        v_mass = v_raw.sum(axis=-1, keepdims=True)
        v_soft = v_raw / np.maximum(v_mass, 1e-6)
        times = np.arange(len(v_raw), dtype=np.float32) * self.stride + self.offset - 1.0
        return spans, (times, v_soft.astype(np.float32), v_mass[:, 0].astype(np.float32))

    @torch.no_grad()
    def __call__(self, audio):
        rate = self.extract.sampling_rate
        confidence, tokens = self._logits(audio).softmax(dim=-1).max(dim=-1)
        scores = confidence.tolist()
        spans = []
        for token, run in groupby(enumerate(tokens.tolist()), key=lambda entry: entry[1]):
            shape = self.labels.get(token)
            if shape is None:
                continue
            supported = [i for i, _ in run if scores[i] >= 0.52]
            if not supported:
                continue
            start = max(0.0, supported[0] * self.stride + self.offset - 1.035)
            end = min(len(audio) / rate, supported[-1] * self.stride + self.offset - 0.985)
            if end > start:
                spans.append((start, end, shape))
        return spans


class TeacherPool:
    """Lazy loader caching initialized phoneme alignment teachers by language key."""

    def __init__(self, data_dir: Path, device):
        self.data_dir = Path(data_dir)
        self.device = device
        self._cache: dict[str, object] = {}

    def get(self, name: str):
        if name in self._cache:
            return self._cache[name]
        if name == "mandarin":
            from pyoko.teachers.mandarin import MandarinPhoneTeacher

            teacher = MandarinPhoneTeacher(
                self.data_dir / "phone-teacher", data_dir=self.data_dir, device=self.device
            )
        elif name == "japanese":
            from pyoko.teachers.japanese import JapanesePhoneTeacher

            teacher = JapanesePhoneTeacher(self.data_dir / "japanese-hubert-v2", device=self.device)
        elif name == "english":
            from pyoko.teachers.english import EnglishPhoneTeacher

            teacher = EnglishPhoneTeacher(
                self.data_dir / "hubert-en", data_dir=self.data_dir, device=self.device
            )
        else:
            raise ValueError(f"Unknown teacher {name!r}")
        self._cache[name] = teacher
        return teacher
