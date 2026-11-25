"""Timed Mandarin IPA and Japanese phoneme alignments for training."""
import json
import unicodedata
from itertools import groupby

import numpy as np
import torch
from pykakasi import kakasi
from transformers import AutoFeatureExtractor, HubertForCTC

GROUPS = {
    "a": "aɑɐæ",
    "i": "iɪɨɿʅ",
    "u": "uʊyʉʏɯ",
    "e": "eɛəɤɜɘɵʌ",
    "o": "oɔɒ",
    "closed": "pbm",
}

DIGRAPHS = (
    "sh", "ch", "ts", "ky", "gy", "hy", "by", "py",
    "my", "ny", "ry", "fy", "dy", "kw", "gw",
)
MACRONS = str.maketrans({
    "ā": "aa", "ī": "ii", "ū": "uu", "ē": "ee", "ō": "oo",
    "â": "aa", "î": "ii", "û": "uu", "ê": "ee", "ô": "oo",
})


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
    normalized = unicodedata.normalize("NFD", phone)
    first = normalized[:1]
    return next((shape for shape, letters in GROUPS.items() if first and first in letters), None)


def labeled_phones(row):
    return [(start, end, shape) for start, end, phone in
            zip(row["phone_starts"], row["phone_ends"], row["phones"])
            if (shape := viseme(phone))]


def text_to_hubert_phones(text, converter, vocab):
    """Convert Japanese text into HuBERT CTC vocabulary phone symbols."""
    phones = []
    for segment in converter.convert(text):
        romaji = segment["hepburn"].lower().translate(MACRONS)
        romaji = (
            romaji.replace("si", "shi")
            .replace("ti", "chi")
            .replace("tu", "tsu")
            .replace("hu", "fu")
            .replace("sy", "sh")
            .replace("ty", "ch")
            .replace("zy", "j")
            .replace("dz", "z")
        )
        i = 0
        while i < len(romaji):
            ch = romaji[i]
            if not ch.isalpha():
                i += 1
                continue
            if ch == "n":
                if i + 1 >= len(romaji) or romaji[i + 1] == "'" or romaji[i + 1] not in "aiueoy":
                    phones.append("N")
                    i += 2 if i + 1 < len(romaji) and romaji[i + 1] == "'" else 1
                    continue
            if romaji[i:i + 3] in ("tch", "cch"):
                phones.append("cl")
                i += 1
                continue
            if i + 1 < len(romaji) and romaji[i] == romaji[i + 1] and ch not in "aiueon":
                phones.append("cl")
                i += 1
                continue
            if i + 1 < len(romaji) and romaji[i:i + 2] in DIGRAPHS and romaji[i:i + 2] in vocab:
                phones.append(romaji[i:i + 2])
                i += 2
                continue
            if ch in vocab:
                phones.append(ch)
            i += 1
    return phones


def ctc_viterbi(log_probs, token_ids, vocab, blank=0):
    """Find the maximum-likelihood monotone CTC path for token_ids."""
    frames = log_probs.shape[0]
    states = 2 * len(token_ids) + 1
    ext = np.full(states, blank, dtype=np.int32)
    ext[1::2] = token_ids

    # Allow standard Japanese devoiced vowels I/U to match i/u targets cleanly.
    scores = log_probs[:, ext].copy()
    if "i" in vocab and "I" in vocab:
        i_mask = ext == vocab["i"]
        if i_mask.any():
            scores[:, i_mask] = np.logaddexp(log_probs[:, vocab["i"]], log_probs[:, vocab["I"]])[:, None]
    if "u" in vocab and "U" in vocab:
        u_mask = ext == vocab["u"]
        if u_mask.any():
            scores[:, u_mask] = np.logaddexp(log_probs[:, vocab["u"]], log_probs[:, vocab["U"]])[:, None]

    dp = np.full((frames, states), -1e9, dtype=np.float32)
    bp = np.zeros((frames, states), dtype=np.int32)
    dp[0, 0] = scores[0, 0]
    if states > 1:
        dp[0, 1] = scores[0, 1]

    state_idx = np.arange(states, dtype=np.int32)
    skip_ok = np.zeros(states, dtype=bool)
    if states > 2:
        skip_ok[2:] = (ext[2:] != blank) & (ext[2:] != ext[:-2])

    for t in range(1, frames):
        prev = dp[t - 1]
        best = prev.copy()
        src = state_idx.copy()

        step1 = np.full(states, -1e9, dtype=np.float32)
        step1[1:] = prev[:-1]
        take1 = step1 > best
        best = np.where(take1, step1, best)
        src = np.where(take1, state_idx - 1, src)

        if states > 2:
            step2 = np.full(states, -1e9, dtype=np.float32)
            step2[2:] = np.where(skip_ok[2:], prev[:-2], -1e9)
            take2 = step2 > best
            best = np.where(take2, step2, best)
            src = np.where(take2, state_idx - 2, src)

        dp[t] = best + scores[t]
        bp[t] = src

    end_state = states - 1 if (states == 1 or dp[frames - 1, states - 1] >= dp[frames - 1, states - 2]) else states - 2
    path = np.zeros(frames, dtype=np.int32)
    s = end_state
    for t in range(frames - 1, -1, -1):
        path[t] = s
        s = bp[t, s]
    return path


class JapanesePhoneTeacher:
    def __init__(self, directory, device=None):
        self.device = device if device is not None else select_device()
        self.extract = AutoFeatureExtractor.from_pretrained(directory, local_files_only=True)
        self.model = HubertForCTC.from_pretrained(directory, local_files_only=True).eval().to(self.device)
        self.vocab = json.loads((directory / "vocab.json").read_text(encoding="utf-8"))
        self.labels = {index: shape for phone, index in self.vocab.items() if (shape := viseme(phone))}
        self.converter = kakasi()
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

    def align(self, audio, text):
        """Force-align a Japanese transcript with HuBERT CTC Viterbi."""
        phones = text_to_hubert_phones(text, self.converter, self.vocab)
        if len(phones) < 2:
            return self(audio)
        logits = self._logits(audio)
        if logits.shape[0] < len(phones):
            return self(audio)
        log_probs = logits.log_softmax(dim=-1).numpy()
        token_ids = [self.vocab[p] for p in phones]
        path = ctc_viterbi(log_probs, token_ids, self.vocab, blank=self.vocab.get("PAD", 0))

        raw = []
        cur_state = -1
        t0 = 0
        for t, s in enumerate(path):
            if s % 2 == 1:
                if s != cur_state:
                    if cur_state != -1:
                        raw.append((t0, t - 1, phones[cur_state // 2]))
                    cur_state = s
                    t0 = t
            elif cur_state != -1:
                raw.append((t0, t - 1, phones[cur_state // 2]))
                cur_state = -1
        if cur_state != -1:
            raw.append((t0, len(path) - 1, phones[cur_state // 2]))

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
            elif phone in ("b", "p", "m", "by", "py", "my"):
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
