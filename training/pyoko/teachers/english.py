"""English ARPAbet HuBERT CTC forced aligner with CMUdict and deterministic G2P."""

import re
from pathlib import Path

import inflect
import pyarrow.parquet as pq
from transformers import HubertForCTC

from pyoko.teachers.base import _CtcPhoneTeacher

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
    "AA": "a",
    "AE": "a",
    "AW": "a",
    "AY": "a",
    "AH1": "a",
    "AH2": "a",
    "IH": "i",
    "IY": "i",
    "UH": "u",
    "UW": "u",
    "EH": "e",
    "ER": "e",
    "EY": "e",
    "AH0": "e",
    "AH": "e",
    "AO": "o",
    "OW": "o",
    "OY": "o",
}
ENGLISH_LABIAL_ARPABET = frozenset({"P", "B", "M"})
ENGLISH_CLOSING_DIPHTHONGS = frozenset({"EY", "AY", "AW", "OW", "OY"})
_EN_WORD_RE = re.compile(r"'?[A-Za-z]+(?:'[A-Za-z]+)?|\d+(?:\.\d+)?")
_EN_DIGRAPHS = (
    ("tion", ("SH", "AH0", "N")),
    ("sion", ("ZH", "AH0", "N")),
    ("ough", ("AO1",)),
    ("igh", ("AY1",)),
    ("ph", ("F",)),
    ("sh", ("SH",)),
    ("ch", ("CH",)),
    ("th", ("TH",)),
    ("ng", ("NG",)),
    ("qu", ("K", "W")),
    ("ck", ("K",)),
    ("wh", ("W",)),
    ("oo", ("UW1",)),
    ("ee", ("IY1",)),
    ("ea", ("IY1",)),
    ("ai", ("EY1",)),
    ("ay", ("EY1",)),
    ("oa", ("OW1",)),
    ("ou", ("AW1",)),
    ("ow", ("OW1",)),
    ("au", ("AO1",)),
    ("aw", ("AO1",)),
    ("oi", ("OY1",)),
    ("oy", ("OY1",)),
    ("er", ("ER0",)),
    ("ir", ("ER1",)),
    ("ur", ("ER1",)),
    ("ar", ("AA1", "R")),
    ("or", ("AO1", "R")),
)
_EN_CHARS = {
    "a": ("AE1",),
    "b": ("B",),
    "c": ("K",),
    "d": ("D",),
    "e": ("EH1",),
    "f": ("F",),
    "g": ("G",),
    "h": ("HH",),
    "i": ("IH1",),
    "j": ("JH",),
    "k": ("K",),
    "l": ("L",),
    "m": ("M",),
    "n": ("N",),
    "o": ("AA1",),
    "p": ("P",),
    "q": ("K",),
    "r": ("R",),
    "s": ("S",),
    "t": ("T",),
    "u": ("AH1",),
    "v": ("V",),
    "w": ("W",),
    "x": ("K", "S"),
    "y": ("IY0",),
    "z": ("Z",),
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
            raise FileNotFoundError(f"missing {lex_path}; run `just fetch` first")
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
            "closing_diphthongs": ENGLISH_CLOSING_DIPHTHONGS,
            "closing_right": 0.020,
            "cap_right": True,
        }
        self._idx_a = [self.vocab[t] for t in ("AA", "AE", "AW", "AY") if t in self.vocab]
        self._idx_e = [self.vocab[t] for t in ("EH", "ER", "EY", "AH") if t in self.vocab]
        self._idx_o = [self.vocab[t] for t in ("AO", "OW", "OY") if t in self.vocab]
        self._idx_u = [self.vocab[t] for t in ("UH", "UW") if t in self.vocab]
        self._idx_i = [self.vocab[t] for t in ("IH", "IY") if t in self.vocab]
        self._idx_all_v = sorted(
            set(self._idx_a + self._idx_e + self._idx_o + self._idx_u + self._idx_i)
        )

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
                elif ph in ("UH", "UW") and pe > 0.52 and pu < 0.22:
                    ph = "AH0"
                elif ph == "IH" and pe > 0.58 and pi < 0.22:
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
