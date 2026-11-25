"""Timed Mandarin IPA and Japanese phoneme emissions for training."""
import json
import unicodedata
from itertools import groupby

import numpy as np
import torch
from transformers import AutoFeatureExtractor, HubertForCTC

GROUPS = {
    "a": "aɑɐæ",
    "i": "iɪɨɿʅ",
    "u": "uʊyʉʏɯ",
    "e": "eɛəɤɜɘɵʌ",
    "o": "oɔɒ",
    "closed": "pbm",
}


def viseme(phone):
    normalized = unicodedata.normalize("NFD", phone)
    first = normalized[:1]
    return next((shape for shape, letters in GROUPS.items() if first and first in letters), None)


def labeled_phones(row):
    return [(start, end, shape) for start, end, phone in
            zip(row["phone_starts"], row["phone_ends"], row["phones"])
            if (shape := viseme(phone))]


class JapanesePhoneTeacher:
    def __init__(self, directory):
        self.extract = AutoFeatureExtractor.from_pretrained(directory, local_files_only=True)
        self.model = HubertForCTC.from_pretrained(directory, local_files_only=True).eval()
        vocabulary = json.loads((directory / "vocab.json").read_text(encoding="utf-8"))
        self.labels = {index: shape for phone, index in vocabulary.items() if (shape := viseme(phone))}
        self.stride = int(np.prod(self.model.config.conv_stride)) / self.extract.sampling_rate
        receptive = 1
        for kernel, stride in reversed(list(zip(self.model.config.conv_kernel, self.model.config.conv_stride))):
            receptive = (receptive - 1) * stride + kernel
        self.offset = receptive / (2 * self.extract.sampling_rate)

    @torch.inference_mode()
    def __call__(self, audio):
        rate = self.extract.sampling_rate
        padded = np.pad(audio, (rate, rate // 2))
        values = self.extract(padded, sampling_rate=rate, return_tensors="pt")
        confidence, tokens = self.model(**values).logits[0].softmax(dim=-1).max(dim=-1)
        scores = confidence.tolist()
        spans = []
        for token, run in groupby(enumerate(tokens.tolist()), key=lambda entry: entry[1]):
            shape = self.labels.get(token)
            if shape is None:
                continue
            supported = [i for i, _ in run if scores[i] >= 0.52]
            if not supported:
                continue
            # Use a narrow interval near each confident emission. This avoids labeling
            # an entire CTC blank run as the preceding vowel.
            start = max(0.0, supported[0] * self.stride + self.offset - 1.035)
            end = min(len(audio) / rate, supported[-1] * self.stride + self.offset - 0.985)
            if end > start:
                spans.append((start, end, shape))
        return spans
