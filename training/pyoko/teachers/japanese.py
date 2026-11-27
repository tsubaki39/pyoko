"""Japanese HuBERT CTC forced aligner and OpenJTalk phoneme helper."""

import pyopenjtalk
from transformers import HubertForCTC

from pyoko.teachers.base import _CtcPhoneTeacher, viseme

LABIAL_PHONES = frozenset({"b", "p", "m", "by", "py", "my"})
SKIP_OPENJTALK_PHONES = frozenset({"pau", "sil"})
PAUSE_PHONES = frozenset({"pau", "sil"})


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


class JapanesePhoneTeacher(_CtcPhoneTeacher):
    """Japanese HuBERT CTC forced aligner with symmetric peak expansion and I/U folding."""

    def __init__(self, directory, device=None):
        super().__init__(directory, HubertForCTC, blank_token="PAD", device=device)
        self.labels = {
            index: shape for phone, index in self.vocab.items() if (shape := viseme(phone))
        }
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
            audio,
            phones,
            self.fold_groups,
            self.vowel_map,
            LABIAL_PHONES,
            pause_phones=PAUSE_PHONES,
            normalize_phone=lambda p: p.lower() if p in ("I", "U") else p,
            strict=strict,
            min_lp=-0.35,
        )

    def align_with_posteriors(self, audio, text, strict=False):
        """Return (spans, soft_posteriors) for frame-level teacher knowledge distillation."""
        phones = text_to_hubert_phones(text, self.vocab)
        return self._align_tokens(
            audio,
            phones,
            self.fold_groups,
            self.vowel_map,
            LABIAL_PHONES,
            pause_phones=PAUSE_PHONES,
            normalize_phone=lambda p: p.lower() if p in ("I", "U") else p,
            strict=strict,
            min_lp=-0.35,
            return_soft=True,
        )
