"""Mandarin eSpeak IPA CTC forced aligner with cn2an and ONNX g2pW disambiguation."""

import re
from pathlib import Path

import cn2an
from pypinyin import Style
from pypinyin_g2pw import G2PWPinyin
from transformers import Wav2Vec2ForCTC

from pyoko.teachers.base import _CtcPhoneTeacher

DIGIT_RE = re.compile(r"\d+(?:\.\d+)?")
HANZI_RE = re.compile(r"[\u3400-\u9fff]")

# eSpeak NG cmn token inventory inside facebook/wav2vec2-lv-60-espeak-cv-ft.
MANDARIN_LABIAL_PHONES = frozenset({"p", "ph", "m"})
MANDARIN_INITIALS = {
    "b": "p",
    "p": "ph",
    "m": "m",
    "f": "f",
    "d": "t",
    "t": "th",
    "n": "n",
    "l": "l",
    "g": "k",
    "k": "kh",
    "h": "x",
    "j": "tɕ",
    "q": "tɕh",
    "x": "ɕ",
    "zh": "ts.",
    "ch": "ts.h",
    "sh": "s.",
    "r": "ʐ",
    "z": "ts",
    "c": "tsh",
    "s": "s",
}
_MANDARIN_INITIAL_KEYS = tuple(sorted(MANDARIN_INITIALS, key=len, reverse=True))
MANDARIN_FINALS = {
    "a": ("a5",),
    "ai": ("ai5",),
    "ao": ("ɑu5",),
    "an": ("a5", "n"),
    "ang": ("ɑ5", "ŋ"),
    "o": ("o5",),
    "ou": ("ou5",),
    "ong": ("onɡ5",),
    "e": ("ə5",),
    "ei": ("ei5",),
    "en": ("ə5", "n"),
    "eng": ("ə5", "ŋ"),
    "er": ("ər5",),
    "ê": ("ɛ",),
    "i": ("i5",),
    "ia": ("iɑ5",),
    "ie": ("iɛ5",),
    "iao": ("j", "ɑu5"),
    "iu": ("iou5",),
    "iou": ("iou5",),
    "ian": ("iɛ5", "n"),
    "iang": ("iɑ5", "ŋ"),
    "in": ("i5", "n"),
    "ing": ("i5", "ŋ"),
    "iong": ("j", "onɡ5"),
    "iai": ("j", "ai5"),
    "io": ("j", "o5"),
    "u": ("u5",),
    "ua": ("ua5",),
    "uo": ("uo5",),
    "uai": ("uai5",),
    "ui": ("uei5",),
    "uei": ("uei5",),
    "uan": ("u", "a5", "n"),
    "uang": ("u", "ɑ5", "ŋ"),
    "un": ("uə5", "n"),
    "uen": ("uə5", "n"),
    "ueng": ("u", "ə5", "ŋ"),
    "uong": ("u", "onɡ5"),
    "uao": ("u", "ɑu5"),
    "v": ("y5",),
    "ve": ("yɛ5",),
    "ue": ("yɛ5",),
    "van": ("yæ5", "n"),
    "vn": ("y5", "n"),
    "vang": ("y", "ɑ5", "ŋ"),
}
MANDARIN_VOWEL_TOKENS = {
    "a5": "a",
    "ai5": "a",
    "ɑu5": "a",
    "ɑ5": "a",
    "ua5": "a",
    "uai5": "a",
    "iɑ5": "a",
    "i5": "i",
    "i.5": "i",
    "i̪5": "i",
    "ei5": "e",
    "iɛ5": "e",
    "yɛ5": "e",
    "yæ5": "e",
    "uei5": "e",
    "uə5": "e",
    "ə5": "e",
    "ər5": "e",
    "ɛ": "e",
    "u5": "u",
    "y5": "u",
    "onɡ5": "u",
    "o5": "o",
    "uo5": "o",
    "ou5": "o",
    "iou5": "o",
}
MANDARIN_RISING_DIPHTHONGS = frozenset(
    {"iɛ5", "uei5", "uo5", "iou5", "ua5", "uai5", "iɑ5", "yɛ5", "yæ5"}
)


class MandarinG2P:
    """Mandarin pronunciation using cn2an numeral expansion and ONNX g2pW disambiguation."""

    def __init__(self, data_dir=Path("training/data")):
        g2pw_dir = Path(data_dir) / "g2pw"
        bert_dir = Path(data_dir) / "bert-base-chinese"
        if not (g2pw_dir / "version").is_file() or not (bert_dir / "vocab.txt").is_file():
            raise FileNotFoundError(
                f"missing g2pw/bert-base-chinese under {data_dir}; run `just fetch` first"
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
        syllables = self.pinyin.lazy_pinyin(
            expanded, style=Style.NORMAL, errors=lambda chars: list(chars)
        )
        if len(syllables) != len(expanded):
            # Preserve exact alignment with orig_spans if custom text produces combined non-Han tokens.
            return "", [], []
        return expanded, orig_spans, syllables


def _syllable_to_espeak(syllable):
    """Map one lowercase tone-free Pinyin syllable to eSpeak NG cmn token names."""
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
    fin = s[len(ini) :]
    if ini in ("j", "q", "x") and fin.startswith("u"):
        fin = "v" + fin[1:]
    if s.startswith("y"):
        tokens.append("j")
        fin = (
            s[1:]
            if s in ("yi", "yin", "ying")
            else ("v" + s[2:] if s.startswith("yu") else "i" + s[1:])
        )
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

    def pinyin_to_phones(self, syllables):
        """Map pre-annotated toneful pinyin syllables directly to eSpeak CTC vocabulary tokens."""
        phones = []
        for syl in syllables:
            base = syl.rstrip("012345")
            for tok in _syllable_to_espeak(base):
                if tok in self.vocab:
                    phones.append(tok)
        return phones

    def align_pinyin_with_posteriors(self, audio, syllables, strict=False):
        """Force-align pre-annotated Mandarin pinyin syllables with soft posteriors."""
        phones = self.pinyin_to_phones(syllables)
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
