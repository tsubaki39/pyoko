"""Timed Mandarin, Japanese, and English phoneme/IPA alignments for training."""
import json
import re
import unicodedata
from itertools import groupby
from pathlib import Path

import cn2an
import inflect
import numpy as np
import pyarrow.parquet as pq
import pyopenjtalk
import torch
import torchaudio
from pypinyin import Style
from pypinyin_g2pw import G2PWPinyin
from transformers import AutoFeatureExtractor, HubertForCTC, Wav2Vec2ForCTC

GROUPS = {
    "a": "aɑɐæʌ",
    "i": "iɪɨɿʅ",
    "u": "uʊyʉʏɯ",
    "e": "eɛəɤɜɘɵ",
    "o": "oɔɒ",
    "closed": "pbm",
}

DIGIT_RE = re.compile(r"\d+(?:\.\d+)?")
HANZI_RE = re.compile(r"[\u3400-\u9fff]")
LABIAL_PHONES = frozenset({"b", "p", "m", "by", "py", "my"})
SKIP_OPENJTALK_PHONES = frozenset({"pau", "sil"})
PAUSE_PHONES = frozenset({"pau", "sil"})

# eSpeak NG cmn token inventory inside facebook/wav2vec2-lv-60-espeak-cv-ft.
MANDARIN_LABIAL_PHONES = frozenset({"p", "ph", "m"})
MANDARIN_INITIALS = {
    "b": "p", "p": "ph", "m": "m", "f": "f",
    "d": "t", "t": "th", "n": "n", "l": "l",
    "g": "k", "k": "kh", "h": "x",
    "j": "tɕ", "q": "tɕh", "x": "ɕ",
    "zh": "ts.", "ch": "ts.h", "sh": "s.", "r": "ʐ",
    "z": "ts", "c": "tsh", "s": "s",
}
_MANDARIN_INITIAL_KEYS = tuple(sorted(MANDARIN_INITIALS, key=len, reverse=True))
MANDARIN_FINALS = {
    "a": ("a5",), "ai": ("ai5",), "ao": ("ɑu5",), "an": ("a5", "n"), "ang": ("ɑ5", "ŋ"),
    "o": ("o5",), "ou": ("ou5",), "ong": ("onɡ5",),
    "e": ("ə5",), "ei": ("ei5",), "en": ("ə5", "n"), "eng": ("ə5", "ŋ"), "er": ("ər5",), "ê": ("ɛ",),
    "i": ("i5",), "ia": ("iɑ5",), "ie": ("iɛ5",), "iao": ("j", "ɑu5"),
    "iu": ("iou5",), "iou": ("iou5",), "ian": ("iɛ5", "n"), "iang": ("iɑ5", "ŋ"),
    "in": ("i5", "n"), "ing": ("i5", "ŋ"), "iong": ("j", "onɡ5"),
    "iai": ("j", "ai5"), "io": ("j", "o5"),
    "u": ("u5",), "ua": ("ua5",), "uo": ("uo5",), "uai": ("uai5",),
    "ui": ("uei5",), "uei": ("uei5",), "uan": ("u", "a5", "n"), "uang": ("u", "ɑ5", "ŋ"),
    "un": ("uə5", "n"), "uen": ("uə5", "n"), "ueng": ("u", "ə5", "ŋ"),
    "uong": ("u", "onɡ5"), "uao": ("u", "ɑu5"),
    "v": ("y5",), "ve": ("yɛ5",), "ue": ("yɛ5",),
    "van": ("yæ5", "n"), "vn": ("y5", "n"), "vang": ("y", "ɑ5", "ŋ"),
}
MANDARIN_VOWEL_TOKENS = {
    "a5": "a", "ai5": "a", "ɑu5": "a", "ɑ5": "a", "ua5": "a", "uai5": "a", "iɑ5": "a",
    "i5": "i", "i.5": "i", "i̪5": "i",
    "ei5": "e", "iɛ5": "e", "yɛ5": "e", "yæ5": "e", "uei5": "e", "uə5": "e", "ə5": "e", "ər5": "e", "ɛ": "e",
    "u5": "u", "y5": "u", "onɡ5": "u",
    "o5": "o", "uo5": "o", "ou5": "o", "iou5": "o",
}
MANDARIN_RISING_DIPHTHONGS = frozenset({"iɛ5", "uei5", "uo5", "iou5", "ua5", "uai5", "iɑ5", "yɛ5", "yæ5"})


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

    def expand_and_pinyin(self, text):
        """Expand digits with cn2an and return (expanded_text, orig_spans, syllables)."""
        if not text:
            return "", [], []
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
            return "", [], []
        syllables = self.pinyin.lazy_pinyin(expanded, style=Style.NORMAL, errors=lambda chars: list(chars))
        if len(syllables) != len(expanded):
            # Preserve exact alignment with orig_spans if custom text produces combined non-Han tokens.
            return "", [], []
        return expanded, orig_spans, syllables

    def pronunciation(self, text):
        expanded, orig_spans, syllables = self.expand_and_pinyin(text)
        if not expanded:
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
    """Convert Japanese text into HuBERT CTC vocabulary symbols, keeping internal pauses as anchors."""
    phones = []
    for phone in pyopenjtalk.g2p(text).split():
        if phone in ("I", "U"):
            phone = phone.lower()
        if phone in PAUSE_PHONES:
            if phones and phones[-1] not in PAUSE_PHONES and phone in vocab:
                phones.append(phone)
            continue
        if phone in vocab:
            phones.append(phone)
    while phones and phones[-1] in PAUSE_PHONES:
        phones.pop()
    return phones


def _spans_from_ctc_peaks(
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
            ts = left
            te = min(duration, next_start, max(te_raw + 0.015, right)) if cap_right else max(te_raw + 0.02, right)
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
        self.model = model_cls.from_pretrained(directory, local_files_only=True).eval().to(self.device)
        self.vocab = json.loads((directory / "vocab.json").read_text(encoding="utf-8"))
        self.id_to_phone = {index: phone for phone, index in self.vocab.items()}
        self.blank = self.vocab.get(blank_token, 0)
        self.stride = int(np.prod(self.model.config.conv_stride)) / self.extract.sampling_rate
        receptive = 1
        for kernel, stride in reversed(list(zip(self.model.config.conv_kernel, self.model.config.conv_stride))):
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
        spans = _spans_from_ctc_peaks(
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


class JapanesePhoneTeacher(_CtcPhoneTeacher):
    """Japanese HuBERT CTC forced aligner with symmetric peak expansion and I/U folding."""

    def __init__(self, directory, device=None):
        super().__init__(directory, HubertForCTC, blank_token="PAD", device=device)
        self.labels = {index: shape for phone, index in self.vocab.items() if (shape := viseme(phone))}
        self.vowel_map = {v: v for v in "aiueo"}
        self.fold_groups = [
            [self.vocab[a], self.vocab[b]]
            for a, b in (("i", "I"), ("u", "U"))
            if a in self.vocab and b in self.vocab
        ]

    def align(self, audio, text, strict=False):
        """Force-align a Japanese transcript with torchaudio C++ CTC forced alignment."""
        phones = text_to_hubert_phones(text, self.vocab)
        return self._align_tokens(
            audio, phones, self.fold_groups, self.vowel_map, LABIAL_PHONES,
            pause_phones=PAUSE_PHONES,
            normalize_phone=lambda p: p.lower() if p in ("I", "U") else p,
            strict=strict, min_lp=-0.35,
        )

    def align_with_posteriors(self, audio, text, strict=False):
        """Return (spans, soft_posteriors) for frame-level teacher knowledge distillation."""
        phones = text_to_hubert_phones(text, self.vocab)
        return self._align_tokens(
            audio, phones, self.fold_groups, self.vowel_map, LABIAL_PHONES,
            pause_phones=PAUSE_PHONES,
            normalize_phone=lambda p: p.lower() if p in ("I", "U") else p,
            strict=strict, min_lp=-0.35, return_soft=True,
        )


def _syllable_to_espeak(syllable):
    """Map one lowercase Tone-free Pinyin syllable to eSpeak NG cmn token names."""
    s = syllable.lower().replace("ü", "v")
    if not s or not s[0].isalpha():
        return []
    if s in ("m", "n", "ng", "hm", "hng"):
        return ["ŋ" if "ng" in s else s[-1]]
    tokens = []
    erhua = len(s) > 2 and s != "er" and s.endswith("r")
    if erhua:
        s = s[:-1]
    ini = next((cand for cand in _MANDARIN_INITIAL_KEYS if s.startswith(cand)), "")
    fin = s[len(ini):]
    if ini in ("j", "q", "x") and fin.startswith("u"):
        fin = "v" + fin[1:]
    if s.startswith("y"):
        tokens.append("j")
        fin = s[1:] if s in ("yi", "yin", "ying") else ("v" + s[2:] if s.startswith("yu") else "i" + s[1:])
    elif s.startswith("w"):
        tokens.append("w")
        fin = "u" if s == "wu" else "u" + s[1:]
    elif ini:
        tokens.append(MANDARIN_INITIALS[ini])

    if fin == "i" and ini in ("zh", "ch", "sh", "r"):
        tokens.append("i.5")
    elif fin == "i" and ini in ("z", "c", "s"):
        tokens.append("i̪5")
    elif ini in ("b", "p", "m", "f") and fin == "o":
        tokens.append("uo5")
    elif fin in MANDARIN_FINALS:
        tokens.extend(MANDARIN_FINALS[fin])
    if erhua:
        tokens.append("r")
    return tokens


class MandarinPhoneTeacher(_CtcPhoneTeacher):
    """Mandarin eSpeak IPA CTC forced aligner combining MandarinG2P and cross-tone logsumexp."""

    def __init__(self, directory, data_dir=None, mandarin=None, device=None):
        super().__init__(directory, Wav2Vec2ForCTC, blank_token="<pad>", device=device)
        directory = Path(directory)
        if mandarin is not None:
            self.mandarin = mandarin
        else:
            resolved_data = Path(data_dir) if data_dir is not None else directory.parent
            if not (resolved_data / "g2pw" / "version").is_file():
                resolved_data = Path("training/data")
            self.mandarin = MandarinG2P(resolved_data)

        tone_groups = {}
        for tok, idx in self.vocab.items():
            base = tok.rstrip("12345ɜ")
            if base and base != tok:
                tone_groups.setdefault(base, []).append(idx)
        self.tone_groups = [idxs for idxs in tone_groups.values() if len(idxs) > 1]

        for tok, idx in self.vocab.items():
            if tok in MANDARIN_VOWEL_TOKENS:
                self.labels[idx] = MANDARIN_VOWEL_TOKENS[tok]
            elif tok in MANDARIN_LABIAL_PHONES:
                self.labels[idx] = "closed"
            else:
                base = tok.rstrip("12345ɜ")
                if base and base != tok and (canonical := f"{base}5") in MANDARIN_VOWEL_TOKENS:
                    self.labels[idx] = MANDARIN_VOWEL_TOKENS[canonical]
        self.span_kwargs = {
            "max_left": 0.045,
            "max_right": 0.100,
            "closure_pad": (0.050, 0.025),
            "rising_diphthongs": MANDARIN_RISING_DIPHTHONGS,
            "rising_left": 0.015,
            "cap_right": True,
        }

    def text_to_phones(self, text):
        expanded, _, syllables = self.mandarin.expand_and_pinyin(text)
        if not expanded:
            return []
        phones = []
        for idx, syllable in enumerate(syllables):
            if not HANZI_RE.match(expanded[idx]):
                continue
            for tok in _syllable_to_espeak(syllable):
                if tok in self.vocab:
                    phones.append(tok)
        return phones

    def align(self, audio, text, strict=False):
        """Force-align a Mandarin transcript via cross-tone folded CTC alignment."""
        phones = self.text_to_phones(text)
        return self._align_tokens(
            audio,
            phones,
            self.tone_groups,
            MANDARIN_VOWEL_TOKENS,
            MANDARIN_LABIAL_PHONES,
            strict=strict,
            min_lp=-0.40,
            span_kwargs=self.span_kwargs,
        )

    def align_with_posteriors(self, audio, text, strict=False):
        """Return (spans, soft_posteriors) for frame-level Mandarin teacher distillation."""
        phones = self.text_to_phones(text)
        return self._align_tokens(
            audio,
            phones,
            self.tone_groups,
            MANDARIN_VOWEL_TOKENS,
            MANDARIN_LABIAL_PHONES,
            strict=strict,
            min_lp=-0.40,
            return_soft=True,
            span_kwargs=self.span_kwargs,
        )


_EN_NUMBER_ENGINE = inflect.engine()


def _number_token_to_words(tok):
    if "." in tok:
        words = _EN_NUMBER_ENGINE.number_to_words(tok, andword="")
    else:
        n = int(tok)
        if 1100 <= n <= 2099 and n % 100 >= 10:
            words = (
                f"{_EN_NUMBER_ENGINE.number_to_words(n // 100, andword='')} "
                f"{_EN_NUMBER_ENGINE.number_to_words(n % 100, andword='')}"
            )
        else:
            words = _EN_NUMBER_ENGINE.number_to_words(tok, andword="")
    return words.replace("-", " ").replace(",", " ")


ENGLISH_ARPABET_VISEMES = {
    "AA": "a", "AE": "a", "AW": "a", "AY": "a", "AH1": "a", "AH2": "a",
    "IH": "i", "IY": "i",
    "UH": "u", "UW": "u",
    "EH": "e", "ER": "e", "EY": "e", "AH0": "e", "AH": "e",
    "AO": "o", "OW": "o", "OY": "o",
}
ENGLISH_LABIAL_ARPABET = frozenset({"P", "B", "M"})
ENGLISH_CONSONANT_MAP = {
    "P": ("p",), "B": ("b",), "M": ("m",),
    "T": ("t",), "D": ("d",), "K": ("k",), "G": ("ɡ",),
    "CH": ("tʃ",), "JH": ("dʒ",),
    "F": ("f",), "V": ("v",), "TH": ("θ",), "DH": ("ð",),
    "S": ("s",), "Z": ("z",), "SH": ("ʃ",), "ZH": ("ʒ",),
    "HH": ("h",), "L": ("l",), "R": ("ɹ",), "W": ("w",), "Y": ("j",),
    "N": ("n",), "NG": ("ŋ",),
}
ENGLISH_VOWEL_BASE = {
    "AA": "ɑː", "AE": "æ", "AO": "ɔː", "AW": "aʊ", "AY": "aɪ",
    "EH": "ɛ", "ER": "ɜː", "EY": "eɪ",
    "IH": "ɪ", "IY": "iː",
    "OW": "oʊ", "OY": "ɔɪ",
    "UH": "ʊ", "UW": "uː",
}
ENGLISH_VOWEL_TOKENS = {
    "ɑː": "a", "ɑ": "a", "ɑːɹ": "a", "æ": "a", "æː": "a", "aʊ": "a", "aɪ": "a", "aɪə": "a", "aɪɚ": "a", "ʌ": "a", "ɐ": "a", "a": "a", "aː": "a",
    "iː": "i", "iːː": "i", "ɪ": "i", "ɪɹ": "i", "ᵻ": "i", "i": "i",
    "uː": "u", "ʊ": "u", "ʊə": "u", "ʊɹ": "u", "y": "u", "ʉ": "u", "u": "u",
    "ɛ": "e", "ɛː": "e", "ɛɹ": "e", "e": "e", "eː": "e", "eɪ": "e", "ə": "e", "əl": "e", "əɹ": "e", "ɜː": "e", "ɜ": "e", "ɚ": "e", "ɝ": "e", "eə": "e", "ɛə": "e",
    "ɔː": "o", "ɔːɹ": "o", "ɔ": "o", "ɒ": "o", "oʊ": "o", "əʊ": "o", "oː": "o", "oːɹ": "o", "ɔɪ": "o", "oɪ": "o", "o": "o",
}
_EN_WORD_RE = re.compile(r"'?[A-Za-z]+(?:'[A-Za-z]+)?|\d+(?:\.\d+)?")
_EN_DIGRAPHS = (
    ("tion", ("SH", "AH0", "N")), ("sion", ("ZH", "AH0", "N")),
    ("ough", ("AO1",)), ("igh", ("AY1",)), ("ph", ("F",)), ("sh", ("SH",)),
    ("ch", ("CH",)), ("th", ("TH",)), ("ng", ("NG",)), ("qu", ("K", "W")),
    ("ck", ("K",)), ("wh", ("W",)), ("oo", ("UW1",)), ("ee", ("IY1",)),
    ("ea", ("IY1",)), ("ai", ("EY1",)), ("ay", ("EY1",)), ("oa", ("OW1",)),
    ("ou", ("AW1",)), ("ow", ("OW1",)), ("au", ("AO1",)), ("aw", ("AO1",)),
    ("oi", ("OY1",)), ("oy", ("OY1",)), ("er", ("ER0",)), ("ir", ("ER1",)),
    ("ur", ("ER1",)), ("ar", ("AA1", "R")), ("or", ("AO1", "R")),
)
_EN_CHARS = {
    "a": ("AE1",), "b": ("B",), "c": ("K",), "d": ("D",), "e": ("EH1",),
    "f": ("F",), "g": ("G",), "h": ("HH",), "i": ("IH1",), "j": ("JH",),
    "k": ("K",), "l": ("L",), "m": ("M",), "n": ("N",), "o": ("AA1",),
    "p": ("P",), "q": ("K",), "r": ("R",), "s": ("S",), "t": ("T",),
    "u": ("AH1",), "v": ("V",), "w": ("W",), "x": ("K", "S"), "y": ("IY0",), "z": ("Z",),
}


def _rule_g2p_en(word):
    """Lightweight deterministic grapheme-to-ARPAbet fallback for rare OOV English tokens."""
    w = word.lower().replace("'", "")
    if w.endswith("e") and len(w) > 3 and not w.endswith(("ee", "le")):
        w = w[:-1]
    out = []
    idx = 0
    while idx < len(w):
        matched = False
        for pat, phones in _EN_DIGRAPHS:
            if w.startswith(pat, idx):
                out.extend(phones)
                idx += len(pat)
                matched = True
                break
        if matched:
            continue
        ch = w[idx]
        if idx + 1 < len(w) and w[idx + 1] == ch:
            idx += 1
        out.extend(_EN_CHARS.get(ch, ()))
        idx += 1
    return out


class EnglishG2P:
    """English pronunciation via BSD-2-Clause CMUdict eSpeak-IPA lexicon with suffix/rule fallback."""

    def __init__(self, data_dir=Path("training/data")):
        lex_path = Path(data_dir) / "cmudict-espeak-ipa/data/train.parquet"
        if not lex_path.is_file():
            raise FileNotFoundError(
                f"missing {lex_path}; run `uv run --locked training/hub.py fetch`"
            )
        table = pq.read_table(lex_path, columns=["word", "arpabet", "variant_index"])
        lexicon = {}
        for w, arpa, var in zip(
            table["word"].to_pylist(),
            table["arpabet"].to_pylist(),
            table["variant_index"].to_pylist(),
        ):
            if not w or not arpa:
                continue
            key = w.lower()
            if key not in lexicon or var == 0:
                lexicon[key] = arpa.split()
        self.lexicon = lexicon

    def word_arpabet(self, word):
        key = word.lower()
        if key in self.lexicon:
            return self.lexicon[key]
        stripped = key.strip("'")
        if stripped in self.lexicon:
            return self.lexicon[stripped]
        if key.endswith("'s") and key[:-2] in self.lexicon:
            return [*self.lexicon[key[:-2]], "Z"]
        for suffix, tail in (
            ("ing", ["IH0", "NG"]),
            ("ed", ["D"]),
            ("es", ["IH0", "Z"]),
            ("s", ["Z"]),
            ("ly", ["L", "IY0"]),
            ("er", ["ER0"]),
            ("ness", ["N", "AH0", "S"]),
            ("ment", ["M", "AH0", "N", "T"]),
        ):
            if len(key) > len(suffix) + 2 and key.endswith(suffix):
                stem = key[: -len(suffix)]
                if stem in self.lexicon:
                    return [*self.lexicon[stem], *tail]
                if f"{stem}e" in self.lexicon:
                    return [*self.lexicon[f"{stem}e"], *tail]
        return _rule_g2p_en(key)

    def _arpabet_visemes(self, arpa):
        gestures = []
        for sym in arpa:
            if sym in ("P", "B", "M"):
                gestures.append("closed")
                continue
            if sym == "AH0":
                gestures.append("e")
                continue
            if sym in ("AH1", "AH2"):
                gestures.append("a")
                continue
            base = sym.rstrip("012")
            tok = ENGLISH_VOWEL_BASE.get(base)
            if tok and (shape := ENGLISH_VOWEL_TOKENS.get(tok)):
                gestures.append(shape)
        return gestures

    def pronunciation(self, text):
        if not text:
            return []
        result = []
        for match in _EN_WORD_RE.finditer(text):
            raw = match.group(0)
            start, end = match.span()
            words = _number_token_to_words(raw).split() if raw[0].isdigit() else [raw]
            gestures = []
            for w in words:
                gestures.extend(self._arpabet_visemes(self.word_arpabet(w)))
            if gestures:
                result.append((start, end, gestures))
        return result


class EnglishPhoneTeacher(_CtcPhoneTeacher):
    """Monolingual ARPAbet HuBERT CTC forced aligner with CMUdict stress disambiguation."""

    def __init__(self, directory, data_dir=None, english=None, device=None):
        super().__init__(directory, HubertForCTC, blank_token="[PAD]", device=device)
        directory = Path(directory)
        if english is not None:
            self.english = english
        else:
            resolved_data = Path(data_dir) if data_dir is not None else directory.parent
            if not (resolved_data / "cmudict-espeak-ipa/data/train.parquet").is_file():
                resolved_data = Path("training/data")
            self.english = EnglishG2P(resolved_data)

        for tok, idx in self.vocab.items():
            if tok in ENGLISH_ARPABET_VISEMES:
                self.labels[idx] = ENGLISH_ARPABET_VISEMES[tok]
            elif tok in ENGLISH_LABIAL_ARPABET:
                self.labels[idx] = "closed"

        self.span_kwargs = {
            "max_left": 0.045,
            "max_right": 0.105,
            "closure_pad": (0.040, 0.022),
            "cap_right": True,
        }
        self._idx_a = [self.vocab[t] for t in ("AA", "AE", "AW", "AY") if t in self.vocab]
        self._idx_e = [self.vocab[t] for t in ("EH", "ER", "EY", "AH") if t in self.vocab]
        self._idx_o = [self.vocab[t] for t in ("AO", "OW", "OY") if t in self.vocab]
        self._idx_u = [self.vocab[t] for t in ("UH", "UW") if t in self.vocab]
        self._idx_i = [self.vocab[t] for t in ("IH", "IY") if t in self.vocab]
        self._idx_all_v = sorted(set(self._idx_a + self._idx_e + self._idx_o + self._idx_u + self._idx_i))

    def _vowel_projection(self):
        proj = super()._vowel_projection()
        if "AH" in self.vocab:
            idx = self.vocab["AH"]
            proj[idx] = 0.0
            proj[idx, 0] = 0.35
            proj[idx, 3] = 0.65
        return proj

    def _refine_raw(self, raw, probs):
        """Resolve American cot-caught mergers and weak-form vowel reductions via HuBERT posteriors."""
        refined = []
        n_frames = len(probs)
        for a, b, ph in raw:
            if ph in ("AO", "AA", "UH", "UW", "IH"):
                p_sum = probs[max(0, a - 2) : min(n_frames, b + 3)].sum(dim=0)
                vmass = max(1e-6, float(p_sum[self._idx_all_v].sum()))
                pa = float(p_sum[self._idx_a].sum()) / vmass
                pe = float(p_sum[self._idx_e].sum()) / vmass
                po = float(p_sum[self._idx_o].sum()) / vmass
                pu = float(p_sum[self._idx_u].sum()) / vmass
                pi = float(p_sum[self._idx_i].sum()) / vmass
                if ph in ("AO", "AA"):
                    if pa > 0.45 and pa > 1.8 * po:
                        ph = "AA"
                    elif po > 0.45 and po > 1.8 * pa:
                        ph = "AO"
                elif ph in ("UH", "UW") and pe > 0.58 and pu < 0.22:
                    ph = "AH0"
                elif ph == "IH" and pe > 0.62 and pi < 0.20:
                    ph = "AH0"
            refined.append((a, b, ph))
        return refined

    def text_to_phones_and_tags(self, text):
        if not text:
            return [], []
        phones = []
        tags = []
        for match in _EN_WORD_RE.finditer(text):
            raw = match.group(0)
            words = _number_token_to_words(raw).split() if raw[0].isdigit() else [raw]
            for w in words:
                for sym in self.english.word_arpabet(w):
                    base = sym.rstrip("012")
                    if base in self.vocab and base not in ("[PAD]", "[UNK]"):
                        phones.append(base)
                        tags.append(sym if base == "AH" else base)
        return phones, tags

    def text_to_phones(self, text):
        return self.text_to_phones_and_tags(text)[0]

    def align(self, audio, text, strict=False):
        """Force-align an English transcript via monolingual ARPAbet HuBERT CTC."""
        phones, tags = self.text_to_phones_and_tags(text)
        return self._align_tokens(
            audio,
            phones,
            (),
            ENGLISH_ARPABET_VISEMES,
            ENGLISH_LABIAL_ARPABET,
            strict=strict,
            min_lp=-0.45,
            span_kwargs=self.span_kwargs,
            refine_raw=self._refine_raw,
            target_tags=tags,
        )

    def align_with_posteriors(self, audio, text, strict=False):
        """Return (spans, soft_posteriors) for frame-level English teacher distillation."""
        phones, tags = self.text_to_phones_and_tags(text)
        return self._align_tokens(
            audio,
            phones,
            (),
            ENGLISH_ARPABET_VISEMES,
            ENGLISH_LABIAL_ARPABET,
            strict=strict,
            min_lp=-0.45,
            return_soft=True,
            span_kwargs=self.span_kwargs,
            refine_raw=self._refine_raw,
            target_tags=tags,
        )
