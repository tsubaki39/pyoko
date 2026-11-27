"""Declarative corpus loading, row filtering/splitting, feature extraction, and NPZ caching."""

import concurrent.futures
import json
import math
import re
import zlib
from collections import deque
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from scipy.signal import resample_poly

from pyoko.audio import (
    RATE,
    SCALAR_START,
    RustFrontend,
    labels,
    noise_negative_labels,
    read_audio,
)
from pyoko.augment import band_augment_audio, mix_noise_audio
from pyoko.recipes import CorpusSpec, RecipeSpec
from pyoko.teachers.base import TeacherPool, labeled_phones

SEED = 1729
FEATURE_ARRAYS = ("x", "vowel", "soft", "confidence", "controls", "closure_mask")
CACHE_VERSION = 10
_AISHELL3_PINYIN_RE = re.compile(r"^[a-züv]+r?[0-5]$")


def corpus_cache_version(corpus: CorpusSpec) -> int:
    """Version bump for corpora whose teacher alignment or negative sampling changed since v10."""
    return CACHE_VERSION + (1 if corpus.teacher == "english" or corpus.reader == "noise_neg" else 0)


def row_matches_filters(row: dict, filters: tuple[dict, ...]) -> bool:
    """Evaluate declarative per-row predicate filters."""
    for rule in filters:
        kind = rule["kind"]
        value = row[rule["field"]]
        if kind == "truthy":
            if not bool(value):
                return False
        elif kind == "not_equal":
            if value == rule["value"]:
                return False
        elif kind == "max_int":
            if int(value or 0) > int(rule["max"]):
                return False
        else:
            raise ValueError(f"Unknown filter rule kind {kind!r}")
    return True


def speaker_in_mod_split(value: object, mod: int, remainder: int) -> bool:
    return (zlib.crc32(str(value).encode("utf-8")) % mod) == remainder


def make_row_keep(corpus: CorpusSpec, split: str):
    """Build combined row filter + split membership predicate for parquet rows."""
    rule = corpus.split_rule
    kind = rule["kind"]
    want_val = split == "validation"

    if kind == "field_in":
        field = rule["field"]
        allowed = frozenset(rule["values"])

        def split_ok(row):
            return (row[field] in allowed) == want_val
    elif kind == "modulo":
        field = rule["field"]
        divisor = int(rule["divisor"])
        remainder = int(rule["remainder"])

        def split_ok(row):
            return ((row[field] % divisor) == remainder) == want_val
    elif kind == "crc32_mod":
        field = rule["field"]
        mod = int(rule["mod"])
        remainder = int(rule["remainder"])

        def split_ok(row):
            return speaker_in_mod_split(row[field], mod, remainder) == want_val
    else:
        split_ok = None

    if not corpus.filters and split_ok is None:
        return None

    def keep(row):
        if corpus.filters and not row_matches_filters(row, corpus.filters):
            return False
        return True if split_ok is None else split_ok(row)

    return keep


def _cv8_split_rows(
    parquet_path: Path, reserve_val: int, seed_offset: int
) -> dict[str, frozenset[int]]:
    total = pq.ParquetFile(parquet_path).metadata.num_rows
    perm = np.random.default_rng(SEED + seed_offset).permutation(total)
    return {
        "validation": frozenset(perm[:reserve_val].tolist()),
        "train": frozenset(perm[reserve_val:].tolist()),
    }


def _resolve_paths(data_dir: Path, files: tuple[str, ...], globs: tuple[str, ...]) -> list[Path]:
    resolved: list[Path] = []
    for rel in files:
        resolved.append(data_dir / rel)
    for pattern in globs:
        resolved.extend(sorted(data_dir.glob(pattern)))
    return resolved


def _read_wav_slice(
    path: Path, target_samples: int, rng: np.random.Generator, loop_short: bool = False
) -> np.ndarray | None:
    try:
        with sf.SoundFile(path) as handle:
            sr = handle.samplerate
            total = len(handle)
            if sr <= 0 or total <= 0:
                return None
            need_src = max(1, int(math.ceil(target_samples * sr / RATE)))
            if total > need_src:
                start = int(rng.integers(0, total - need_src + 1))
                handle.seek(start)
                raw = handle.read(need_src, dtype="float32", always_2d=True)
            else:
                raw = handle.read(dtype="float32", always_2d=True)
    except sf.LibsndfileError, RuntimeError:
        return None
    if raw.size == 0:
        return None
    mono = raw.mean(axis=1) if raw.shape[1] > 1 else raw[:, 0]
    if sr != RATE:
        g = math.gcd(sr, RATE)
        mono = resample_poly(mono, RATE // g, sr // g).astype(np.float32)
    else:
        mono = np.ascontiguousarray(mono, dtype=np.float32)
    if len(mono) == 0:
        return None
    if loop_short and len(mono) < target_samples:
        repeats = (target_samples + len(mono) - 1) // len(mono)
        return np.tile(mono, repeats)[:target_samples]
    return mono[:target_samples]


class NoiseBank:
    """Thread-safe random-slice sampler over training noise WAVs excluding validation paths."""

    def __init__(self, paths: list[Path]):
        if not paths:
            raise ValueError("NoiseBank requires at least one training noise file")
        self.paths = tuple(paths)

    @classmethod
    def from_recipe(cls, recipe: RecipeSpec, data_dir: Path) -> NoiseBank | None:
        if not recipe.noise_asset:
            return None
        asset = recipe.assets[recipe.noise_asset]
        neg_corpus = next(
            (
                c
                for c in recipe.corpora
                if c.reader == "noise_neg" and c.asset == recipe.noise_asset
            ),
            None,
        )
        if neg_corpus is not None:
            root = data_dir / (neg_corpus.root_dir or asset.local_dir)
            ext = neg_corpus.audio_ext
            rule = neg_corpus.split_rule
            mod = int(rule.get("mod", 10))
            remainder = int(rule.get("remainder", 0))
        else:
            base = data_dir / asset.local_dir
            root = base / "noise" if (base / "noise").is_dir() else base
            ext = ".wav"
            mod, remainder = 10, 0
        if not root.is_dir():
            raise FileNotFoundError(f"missing noise root {root}; run `just fetch` first")
        paths = [
            path
            for path in sorted(root.rglob(f"*{ext}"))
            if not speaker_in_mod_split(path.relative_to(root).as_posix(), mod, remainder)
        ]
        if not paths:
            raise FileNotFoundError(f"no training noise files under {root}; run `just fetch` first")
        return cls(paths)

    def sample(self, target_samples: int, rng: np.random.Generator) -> np.ndarray | None:
        for _ in range(8):
            path = self.paths[int(rng.integers(len(self.paths)))]
            chunk = _read_wav_slice(path, target_samples, rng, loop_short=True)
            if chunk is not None and float(np.sqrt(np.mean(chunk * chunk))) > 1e-5:
                return chunk
        return None


def _featurize_candidate(row, raw_src, aug_kind, aug_param, aug_seed, extract, noise_bank=None):
    try:
        audio = read_audio(raw_src)
    except sf.LibsndfileError, RuntimeError:
        return None
    if not 16_000 * 0.3 <= len(audio) <= 16_000 * 24:
        return None
    clean_feats = extract(audio)
    if len(clean_feats) < 12:
        return None
    student_feats = clean_feats
    if aug_kind == "band":
        student_audio = band_augment_audio(audio, np.random.default_rng(aug_seed))
        student_feats = extract(student_audio)
    elif aug_kind == "noise" and noise_bank is not None:
        noise = noise_bank.sample(len(audio), np.random.default_rng(aug_seed))
        if noise is not None:
            student_audio = mix_noise_audio(audio, noise, aug_param)
            student_feats = extract(student_audio)
    if len(student_feats) != len(clean_feats):
        return None
    return row, audio, student_feats, clean_feats


def _collect_extracted(
    candidates,
    extract,
    align,
    limit,
    rng,
    status,
    augment_band=False,
    noise_bank=None,
    noise_prob=0.25,
    noise_snr=(12.0, 26.0),
):
    rows = []
    window = deque()
    max_inflight = 8
    active_noise_prob = noise_prob if noise_bank is not None else 0.0
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:

        def fill_window():
            while len(window) < max_inflight:
                item = next(candidates, None)
                if item is None:
                    break
                row, raw_src = item
                aug_kind = "none"
                aug_param = 0.0
                aug_seed = 0
                if augment_band:
                    p = float(rng.random())
                    if p < active_noise_prob:
                        aug_kind = "noise"
                        aug_param = float(rng.uniform(noise_snr[0], noise_snr[1]))
                        aug_seed = int(rng.integers(0, 2**31 - 1))
                    elif p < min(1.0, active_noise_prob + 0.20):
                        aug_kind = "band"
                        aug_seed = int(rng.integers(0, 2**31 - 1))
                window.append(
                    pool.submit(
                        _featurize_candidate,
                        row,
                        raw_src,
                        aug_kind,
                        aug_param,
                        aug_seed,
                        extract,
                        noise_bank,
                    )
                )

        fill_window()
        while window:
            prepared = window.popleft().result()
            fill_window()
            if prepared is None:
                continue
            row, audio, student_feats, clean_feats = prepared
            item = labels(student_feats, align(row, audio), label_features=clean_feats)
            if (item[1] >= 0).sum() < 10:
                continue
            rows.append(item)
            if len(rows) % 100 == 0:
                print(f"{status}: {len(rows)}/{limit}", flush=True)
            if len(rows) == limit:
                return rows
    return None


def extract_examples(
    sources,
    columns,
    extract,
    align,
    limit,
    rng,
    status,
    keep=None,
    allowed_rows=None,
    augment_band=False,
    noise_bank=None,
    noise_prob=0.25,
    noise_snr=(12.0, 26.0),
):
    files = [pq.ParquetFile(path) for path in sources]
    chunks = []
    offset = 0
    for file_idx, parquet in enumerate(files):
        for group_idx in range(parquet.num_row_groups):
            chunks.append((file_idx, group_idx, offset))
            offset += parquet.metadata.row_group(group_idx).num_rows

    def iter_candidates():
        for chunk_idx in rng.permutation(len(chunks)):
            file_idx, group_idx, base_row = chunks[int(chunk_idx)]
            batch = files[file_idx].read_row_group(group_idx, columns=columns)
            for index in rng.permutation(len(batch)):
                local_idx = int(index)
                if allowed_rows is not None and (base_row + local_idx) not in allowed_rows:
                    continue
                row = {name: batch[name][local_idx].as_py() for name in columns}
                if keep is not None and not keep(row):
                    continue
                raw_audio = row["audio"]
                if not raw_audio or not raw_audio.get("bytes"):
                    continue
                yield row, raw_audio

    rows = _collect_extracted(
        iter_candidates(),
        extract,
        align,
        limit,
        rng,
        status,
        augment_band=augment_band,
        noise_bank=noise_bank,
        noise_prob=noise_prob,
        noise_snr=noise_snr,
    )
    if rows is None:
        raise RuntimeError(f"only suitable samples fewer than requested {limit} in {sources}")
    return rows


def extract_media_examples(
    entries,
    extract,
    align,
    limit,
    rng,
    status,
    augment_band=False,
    noise_bank=None,
    noise_prob=0.25,
    noise_snr=(12.0, 26.0),
):
    def iter_candidates():
        for idx in rng.permutation(len(entries)):
            audio_path, row = entries[int(idx)]
            yield row, audio_path

    rows = _collect_extracted(
        iter_candidates(),
        extract,
        align,
        limit,
        rng,
        status,
        augment_band=augment_band,
        noise_bank=noise_bank,
        noise_prob=noise_prob,
        noise_snr=noise_snr,
    )
    if rows is None:
        raise RuntimeError(f"only suitable media samples fewer than requested {limit} in {status}")
    return rows


def save_features(cache: Path, rows, version: int = CACHE_VERSION) -> None:
    lengths = np.array([len(row[0]) for row in rows], dtype=np.int32)
    arrays = dict(zip(FEATURE_ARRAYS, map(np.concatenate, zip(*rows))))
    temporary = cache.with_suffix(".tmp.npz")
    np.savez_compressed(
        temporary,
        **arrays,
        lengths=lengths,
        utterances=len(rows),
        version=version,
    )
    temporary.replace(cache)
    print(f"Saved {cache} with {len(arrays['vowel'])} frames", flush=True)


def cache_matches(path: Path, count: int, version: int = CACHE_VERSION) -> bool:
    if not path.exists():
        return False
    with np.load(path) as data:
        return (
            "version" in data
            and int(data["version"]) == version
            and int(data["utterances"]) == count
        )


def _build_aligner(corpus: CorpusSpec, split: str, teachers: TeacherPool):
    if corpus.teacher == "labeled":
        return lambda row, _: labeled_phones(row)
    teacher = teachers.get(corpus.teacher)
    if corpus.reader == "aishell3":
        strict = split == "train"
        return lambda row, audio, _t=teacher, _s=strict: _t.align_pinyin_with_posteriors(
            audio, row["syllables"], strict=_s
        )
    text_col = corpus.text_col
    if not text_col:
        raise ValueError(f"Corpus {corpus.name!r} uses teacher {corpus.teacher!r} without text_col")
    if corpus.align_mode == "eval_fallback":

        def align_eval(row, audio):
            text = row[text_col]
            return teacher.align(audio, text, strict=False) if text else teacher(audio)

        return align_eval

    strict = split == "train"
    return lambda row, audio, _t=teacher, _c=text_col, _s=strict: _t.align_with_posteriors(
        audio, row[_c], strict=_s
    )


def _scan_media_entries(corpus: CorpusSpec, data_dir: Path) -> list[tuple[Path, str, dict]]:
    if not corpus.root_dir:
        raise ValueError(f"media_json corpus {corpus.name!r} requires root_dir")
    pairs: list[tuple[Path, str, dict]] = []
    root = data_dir / corpus.root_dir
    for media_path in sorted(root.rglob(f"*{corpus.audio_ext}")):
        meta_path = media_path.with_suffix(".json")
        if not meta_path.is_file():
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if not corpus.filters or row_matches_filters(meta, corpus.filters):
            pairs.append((media_path, media_path.parent.name, meta))
    return pairs


def parse_aishell3_syllables(transcript: str) -> list[str]:
    """Extract toneful Pinyin syllable tokens from an AISHELL-3 content.txt line body."""
    return [tok for tok in transcript.split() if _AISHELL3_PINYIN_RE.match(tok.lower())]


def _scan_aishell3_entries(
    corpus: CorpusSpec, data_dir: Path, split: str
) -> list[tuple[Path, dict]]:
    if not corpus.root_dir:
        raise ValueError(f"aishell3 corpus {corpus.name!r} requires root_dir")
    root = data_dir / corpus.root_dir
    sub = "train" if split == "train" else "test"
    content_path = root / sub / "content.txt"
    wav_root = root / sub / "wav"
    if not content_path.is_file():
        raise FileNotFoundError(f"missing {content_path}; run `just fetch` first")
    wav_map = {p.name: p for p in sorted(wav_root.rglob("*.wav"))}
    entries: list[tuple[Path, dict]] = []
    for line in content_path.read_text(encoding="utf-8").splitlines():
        if "\t" not in line:
            continue
        wav_name, body = line.split("\t", 1)
        wav_path = wav_map.get(wav_name.strip())
        if wav_path is None:
            continue
        syllables = parse_aishell3_syllables(body)
        if syllables:
            entries.append((wav_path, {"syllables": syllables}))
    return entries


def _noise_neg_split_paths(corpus: CorpusSpec, data_dir: Path, split: str) -> list[Path]:
    if not corpus.root_dir:
        raise ValueError(f"noise_neg corpus {corpus.name!r} requires root_dir")
    root = data_dir / corpus.root_dir
    if not root.is_dir():
        raise FileNotFoundError(f"missing {root}; run `just fetch` first")
    rule = corpus.split_rule
    if rule.get("kind") != "crc32_mod":
        raise ValueError(f"Unsupported noise_neg split rule {rule!r}")
    mod = int(rule["mod"])
    remainder = int(rule["remainder"])
    want_val = split == "validation"
    return [
        path
        for path in sorted(root.rglob(f"*{corpus.audio_ext}"))
        if speaker_in_mod_split(path.relative_to(root).as_posix(), mod, remainder) == want_val
    ]


def _sample_noise_candidate(path: Path, extract, rng) -> tuple[np.ndarray, float] | None:
    target_samples = int(rng.uniform(1.5, 3.0) * RATE)
    chunk = _read_wav_slice(path, target_samples, rng, loop_short=False)
    if chunk is None or len(chunk) < int(RATE * 0.5):
        return None
    if float(np.sqrt(np.mean(chunk * chunk))) <= 1e-4:
        return None
    feats = extract(chunk)
    if len(feats) < 12:
        return None
    score = float(feats[:, SCALAR_START].mean() + 1.2 * feats[:, SCALAR_START + 2].mean())
    return feats, score


def _extract_noise_negative_examples(
    corpus: CorpusSpec, data_dir: Path, split: str, extract, limit: int, rng, status: str
):
    paths = _noise_neg_split_paths(corpus, data_dir, split)
    if not paths:
        raise RuntimeError(f"no noise_neg files matched {status}")
    rows = []
    attempts = 0
    max_attempts = max(limit * 20, len(paths) * 4)
    hard_bias = split == "train"
    while len(rows) < limit and attempts < max_attempts:
        for idx in rng.permutation(len(paths)):
            attempts += 1
            best = _sample_noise_candidate(paths[int(idx)], extract, rng)
            if best is None:
                continue
            if hard_bias and rng.random() < 0.70:
                alt = _sample_noise_candidate(paths[int(rng.integers(len(paths)))], extract, rng)
                if alt is not None and alt[1] > best[1]:
                    best = alt
            rows.append(noise_negative_labels(best[0]))
            if len(rows) % 100 == 0:
                print(f"{status}: {len(rows)}/{limit}", flush=True)
            if len(rows) == limit:
                return rows
    raise RuntimeError(
        f"only usable noise slices {len(rows)} fewer than requested {limit} in {status}"
    )


def prepare_recipe(
    recipe: RecipeSpec,
    data_dir: Path,
    cache_dir: Path,
    device,
    rust: RustFrontend,
) -> None:
    """Prepare and cache acoustic features + teacher alignments for all corpora in recipe."""
    teachers = TeacherPool(data_dir, device)
    row_split_cache: dict[str, dict[str, frozenset[int]]] = {}
    media_cache: dict[str, list[tuple[Path, str, dict]]] = {}
    noise_bank: NoiseBank | None = None

    for data_index, corpus in enumerate(recipe.active_corpora):
        version = corpus_cache_version(corpus)
        split_limits = tuple(
            (split, count)
            for split, count in (
                ("train", corpus.train_count if corpus.role == "train_eval" else 0),
                ("validation", corpus.val_count),
            )
            if count > 0
        )
        for split_index, (split, limit) in enumerate(split_limits):
            cache = cache_dir / f"{corpus.name}-{split}.npz"
            if cache_matches(cache, limit, version=version):
                print(f"Using {cache}", flush=True)
                continue

            rng = np.random.default_rng(SEED + 10 + data_index * 2 + split_index)
            if corpus.reader == "noise_neg":
                rows = _extract_noise_negative_examples(
                    corpus,
                    data_dir,
                    split,
                    rust.extract_features,
                    limit,
                    rng,
                    f"{corpus.name} {split}",
                )
                save_features(cache, rows, version=version)
                continue

            noise_prob = 0.25 if corpus.noise_prob is None else corpus.noise_prob
            noise_snr = corpus.noise_snr
            if split == "train" and recipe.noise_asset and noise_prob > 0.0 and noise_bank is None:
                noise_bank = NoiseBank.from_recipe(recipe, data_dir)
            split_noise_bank = noise_bank if split == "train" and noise_prob > 0.0 else None
            align = _build_aligner(corpus, split, teachers)
            augment_band = split == "train"

            if corpus.reader == "media_json":
                if corpus.name not in media_cache:
                    media_cache[corpus.name] = _scan_media_entries(corpus, data_dir)
                want_val = split == "validation"
                rule = corpus.split_rule
                if rule["kind"] == "parent_in":
                    groups = frozenset(rule["values"])
                    entries = [
                        (path, meta)
                        for path, parent, meta in media_cache[corpus.name]
                        if (parent in groups) == want_val
                    ]
                else:
                    raise ValueError(f"Unsupported media_json split rule {rule!r}")
                rows = extract_media_examples(
                    entries,
                    rust.extract_features,
                    align,
                    limit,
                    rng,
                    f"{corpus.name} {split}",
                    augment_band=augment_band,
                    noise_bank=split_noise_bank,
                    noise_prob=noise_prob,
                    noise_snr=noise_snr,
                )
            elif corpus.reader == "aishell3":
                entries = _scan_aishell3_entries(corpus, data_dir, split)
                rows = extract_media_examples(
                    entries,
                    rust.extract_features,
                    align,
                    limit,
                    rng,
                    f"{corpus.name} {split}",
                    augment_band=augment_band,
                    noise_bank=split_noise_bank,
                    noise_prob=noise_prob,
                    noise_snr=noise_snr,
                )
            else:
                if corpus.split_rule["kind"] == "by_path":
                    files = corpus.train_files if split == "train" else corpus.val_files
                    globs = corpus.train_globs if split == "train" else corpus.val_globs
                    sources = _resolve_paths(data_dir, files, globs)
                else:
                    sources = _resolve_paths(data_dir, corpus.files, corpus.globs)

                allowed_rows = None
                if corpus.split_rule["kind"] == "random_row_reserve":
                    if corpus.name not in row_split_cache:
                        row_split_cache[corpus.name] = _cv8_split_rows(
                            sources[0],
                            int(corpus.split_rule["reserve_val"]),
                            int(corpus.split_rule.get("seed_offset", 30)),
                        )
                    allowed_rows = row_split_cache[corpus.name][split]

                rows = extract_examples(
                    sources,
                    list(corpus.columns),
                    rust.extract_features,
                    align,
                    limit,
                    rng,
                    f"{corpus.name} {split}",
                    keep=make_row_keep(corpus, split),
                    allowed_rows=allowed_rows,
                    augment_band=augment_band,
                    noise_bank=split_noise_bank,
                    noise_prob=noise_prob,
                    noise_snr=noise_snr,
                )
            save_features(cache, rows, version=version)
