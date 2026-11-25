"""Timed Mandarin IPA and Japanese phoneme alignments for training."""
import json
import re
import unicodedata
from itertools import groupby
from pathlib import Path

import cn2an
import numpy as np
import pyopenjtalk
import torch
import torchaudio
from pypinyin import Style
from pypinyin_g2pw import G2PWPinyin
from transformers import AutoFeatureExtractor, HubertForCTC

GROUPS = {
    "a": "aɑɐæ",
    "i": "iɪɨɿʅ",
    "u": "uʊyʉʏɯ",
    "e": "eɛəɤɜɘɵʌ",
    "o": "oɔɒ",
    "closed": "pbm",
}

DIGIT_RE = re.compile(r"\d+(?:\.\d+)?")
HANZI_RE = re.compile(r"[\u3400-\u9fff]")
LABIAL_PHONES = frozenset({"b", "p", "m", "by", "py", "my"})
SKIP_OPENJTALK_PHONES = frozenset({"pau", "sil"})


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
    return [(start, end, shape) for start, end, phone in
            zip(row["phone_starts"], row["phone_ends"], row["phones"])
            if (shape := viseme(phone))]


def _pron_to_visemes(pron, prev_vowel=None):
    gestures = []
    while pron.startswith("ー"):
        if prev_vowel is not None:
            gestures.append(prev_vowel)
        pron = pron[1:]
    if pron:
        for phone in pyopenjtalk.g2p(pron).split():
            if phone in LABIAL_PHONES:
                gestures.append("closed")
            elif phone.lower() in "aiueo":
                gestures.append(phone.lower())
    return gestures


def _is_expandable_char(ch):
    return ch.isascii() or "０" <= ch <= "９" or "Ａ" <= ch <= "ｚ" or ch.isspace() or unicodedata.category(ch).startswith("P")


def _match_surface_near(norm_text, surf, cursor):
    """Locate surface text without jumping across unrelated non-expandable kana/kanji."""
    if not surf:
        return -1
    if norm_text.startswith(surf, cursor):
        return cursor
    scan = cursor
    while scan < len(norm_text) and _is_expandable_char(norm_text[scan]):
        if norm_text.startswith(surf, scan):
            return scan
        scan += 1
    return scan if norm_text.startswith(surf, scan) else -1


def japanese_pronunciation(text):
    """Convert Japanese text into character-aligned [(start, end, visemes)] using pyopenjtalk-plus."""
    if not text:
        return []
    norm_text = unicodedata.normalize("NFKC", text)
    pos_map = []
    for orig_idx, ch in enumerate(text):
        n = unicodedata.normalize("NFKC", ch)
        for _ in n:
            pos_map.append(orig_idx)
    pos_map.append(len(text))

    result = []
    prev_vowel = None
    cursor = 0
    pending_prons = []
    pending_start = 0

    def append_gestures(start, end, pron):
        nonlocal prev_vowel
        gestures = _pron_to_visemes(pron, prev_vowel)
        if gestures:
            for g in reversed(gestures):
                if g in "aiueo":
                    prev_vowel = g
                    break
            result.append((start, end, gestures))

    for entry in pyopenjtalk.run_frontend(text):
        surf = unicodedata.normalize("NFKC", entry.get("string", ""))
        pron = entry.get("pron", "").replace("’", "")
        idx = _match_surface_near(norm_text, surf, cursor)
        if idx == -1:
            if not pending_prons:
                pending_start = cursor
            pending_prons.append(pron)
            continue

        if pending_prons:
            joined = "".join(pending_prons)
            if joined and idx > pending_start:
                append_gestures(pos_map[pending_start], pos_map[idx], joined)
            pending_prons.clear()

        if pron and surf and not unicodedata.category(surf[0]).startswith("P"):
            append_gestures(pos_map[idx], pos_map[idx + len(surf)], pron)
        cursor = idx + len(surf)

    if pending_prons and cursor < len(norm_text):
        append_gestures(pos_map[pending_start], len(text), "".join(pending_prons))
    return result


class MandarinG2P:
    """Mandarin pronunciation using cn2an numeral expansion and ONNX g2pW disambiguation."""

    def __init__(self, data_dir=Path("training/data")):
        g2pw_dir = Path(data_dir) / "g2pw"
        bert_dir = Path(data_dir) / "bert-base-chinese"
        if not (g2pw_dir / "version").is_file() or not (bert_dir / "vocab.txt").is_file():
            raise FileNotFoundError(
                f"missing g2pw/bert-base-chinese under {data_dir}; run `uv run --locked training/hub.py fetch`"
            )
        self.pinyin = G2PWPinyin(
            model_dir=str(g2pw_dir),
            model_source=str(bert_dir),
            style=Style.NORMAL,
            turnoff_tqdm=True,
        )
        # g2pw.__init__ falls back to config num_workers=2 when passed 0; force single-process CPU ORT.
        self.pinyin._g2pw.num_workers = 0

    def pronunciation(self, text):
        if not text:
            return []
        expanded_chars = []
        orig_spans = []
        cursor = 0
        for match in DIGIT_RE.finditer(text):
            start, end = match.span()
            for idx in range(cursor, start):
                expanded_chars.append(text[idx])
                orig_spans.append((idx, idx + 1))
            spoken = cn2an.transform(match.group(0), "an2cn")
            for ch in spoken:
                expanded_chars.append(ch)
                orig_spans.append((start, end))
            cursor = end
        for idx in range(cursor, len(text)):
            expanded_chars.append(text[idx])
            orig_spans.append((idx, idx + 1))

        expanded = "".join(expanded_chars)
        if not expanded:
            return []
        syllables = self.pinyin.lazy_pinyin(expanded, style=Style.NORMAL, errors=lambda chars: list(chars))
        if len(syllables) != len(expanded):
            # Preserve exact alignment with orig_spans if custom text produces combined non-Han tokens.
            return []

        result = []
        for idx, syllable in enumerate(syllables):
            if not HANZI_RE.match(expanded[idx]):
                continue
            if syllable.startswith(("zi", "ci", "si", "zhi", "chi", "shi", "ri")) and syllable.endswith("i"):
                vowels = ["i"]
            elif syllable.endswith("ong"):
                vowels = ["o"]
            else:
                vowels = [v for v in syllable.replace("ü", "u").replace("v", "u").replace("ê", "e") if v in "aiueo"]
            if vowels:
                orig_start, orig_end = orig_spans[idx]
                result.append((orig_start, orig_end, (["closed"] if syllable.startswith(("b", "p", "m")) else []) + vowels))
        return result


def text_to_hubert_phones(text, vocab):
    """Convert Japanese text into HuBERT CTC vocabulary phone symbols via pyopenjtalk-plus."""
    phones = []
    for phone in pyopenjtalk.g2p(text).split():
        if phone in SKIP_OPENJTALK_PHONES:
            continue
        if phone in ("I", "U"):
            phone = phone.lower()
        if phone in vocab:
            phones.append(phone)
    return phones


class JapanesePhoneTeacher:
    def __init__(self, directory, device=None):
        self.device = device if device is not None else select_device()
        self.extract = AutoFeatureExtractor.from_pretrained(directory, local_files_only=True)
        self.model = HubertForCTC.from_pretrained(directory, local_files_only=True).eval().to(self.device)
        self.vocab = json.loads((directory / "vocab.json").read_text(encoding="utf-8"))
        self.labels = {index: shape for phone, index in self.vocab.items() if (shape := viseme(phone))}
        self.stride = int(np.prod(self.model.config.conv_stride)) / self.extract.sampling_rate
        receptive = 1
        for kernel, stride in reversed(list(zip(self.model.config.conv_kernel, self.model.config.conv_stride))):
            receptive = (receptive - 1) * stride + kernel
        self.offset = receptive / (2 * self.extract.sampling_rate)

    @torch.inference_mode()
    def _logits(self, audio):
        rate = self.extract.sampling_rate
        padded = np.pad(audio, (rate, rate // 2))
        values = self.extract(padded, sampling_rate=rate, return_tensors="pt")
        input_values = values["input_values"]
        raw_len = input_values.shape[1]
        real_frames = int(self.model._get_feat_extract_output_lengths(raw_len))
        if self.device.type == "xpu":
            buckets = (4 * rate, 8 * rate, 12 * rate, 16 * rate, 20 * rate, 26 * rate)
            target_len = next((b for b in buckets if b >= raw_len), ((raw_len + rate - 1) // rate) * rate)
            if target_len > raw_len:
                mask = torch.zeros((1, target_len), dtype=torch.long)
                mask[:, :raw_len] = 1
                padded_iv = torch.zeros((1, target_len), dtype=input_values.dtype)
                padded_iv[:, :raw_len] = input_values
                inputs = {"input_values": padded_iv.to(self.device), "attention_mask": mask.to(self.device)}
            else:
                inputs = {"input_values": input_values.to(self.device)}
        else:
            inputs = {k: v.to(self.device) for k, v in values.items()}
        return self.model(**inputs).logits[0, :real_frames].cpu()

    def align(self, audio, text, strict=False):
        """Force-align a Japanese transcript with torchaudio C++ CTC forced alignment."""
        phones = text_to_hubert_phones(text, self.vocab)
        if len(phones) < 2:
            return [] if strict else self(audio)
        logits = self._logits(audio)
        if logits.shape[0] < len(phones):
            return [] if strict else self(audio)
        log_probs = logits.log_softmax(dim=-1)
        if "i" in self.vocab and "I" in self.vocab:
            folded_i = torch.logaddexp(log_probs[:, self.vocab["i"]], log_probs[:, self.vocab["I"]])
            log_probs[:, self.vocab["i"]] = folded_i
            log_probs[:, self.vocab["I"]] = folded_i
        if "u" in self.vocab and "U" in self.vocab:
            folded_u = torch.logaddexp(log_probs[:, self.vocab["u"]], log_probs[:, self.vocab["U"]])
            log_probs[:, self.vocab["u"]] = folded_u
            log_probs[:, self.vocab["U"]] = folded_u

        blank = self.vocab.get("PAD", 0)
        targets = torch.tensor([self.vocab[p] for p in phones], dtype=torch.int32)
        aligned, scores = torchaudio.functional.forced_align(
            log_probs.unsqueeze(0), targets.unsqueeze(0), blank=blank
        )
        mean_lp = float(scores[0].mean())
        if strict and mean_lp < -0.35:
            return []

        id_to_phone = {idx: phone for phone, idx in self.vocab.items()}
        raw = []
        for tok, group in groupby(enumerate(aligned[0].tolist()), key=lambda item: item[1]):
            if tok == blank:
                continue
            indices = [idx for idx, _ in group]
            phone = id_to_phone.get(tok, "")
            if phone:
                raw.append((indices[0], indices[-1], phone.lower() if phone in ("I", "U") else phone))

        duration = len(audio) / self.extract.sampling_rate
        spans = []
        for idx, (a, b, phone) in enumerate(raw):
            ts = max(0.0, a * self.stride + self.offset - 1.0)
            te_raw = b * self.stride + self.offset - 1.0
            nxt = (
                raw[idx + 1][0] * self.stride + self.offset - 1.0
                if idx + 1 < len(raw)
                else duration
            )
            if phone in "aiueo":
                te = min(duration, max(te_raw + 0.02, min(nxt, te_raw + 0.05)))
                if te > ts:
                    spans.append((ts, te, phone))
            elif phone in LABIAL_PHONES:
                cs = max(0.0, ts - 0.025)
                ce = min(duration, nxt, te_raw + 0.015)
                if ce > cs:
                    spans.append((cs, ce, "closed"))
        return spans

    @torch.inference_mode()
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
