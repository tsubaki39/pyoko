"""Declarative corpus loading, row filtering/splitting, feature extraction, and NPZ caching."""

import concurrent.futures
import json
import zlib
from collections import deque
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf

from pyoko.audio import RustFrontend, labels, read_audio
from pyoko.recipes import CorpusSpec, RecipeSpec
from pyoko.teachers.base import TeacherPool, labeled_phones

SEED = 1729
FEATURE_ARRAYS = ("x", "vowel", "soft", "confidence", "controls", "closure_mask")
CACHE_VERSION = 8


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


def _featurize_candidate(row, raw_src, augment_flag, band_seed, extract):
    from pyoko.augment import band_augment_audio

    try:
        audio = read_audio(raw_src)
    except sf.LibsndfileError, RuntimeError:
        return None
    if not 16_000 * 0.3 <= len(audio) <= 16_000 * 24:
        return None
    student_audio = (
        band_augment_audio(audio, np.random.default_rng(band_seed)) if augment_flag else audio
    )
    feats = extract(student_audio)
    if len(feats) < 12:
        return None
    return row, audio, feats


def _collect_extracted(candidates, extract, align, limit, rng, status, augment_band=False):
    rows = []
    window = deque()
    max_inflight = 8
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:

        def fill_window():
            while len(window) < max_inflight:
                item = next(candidates, None)
                if item is None:
                    break
                row, raw_src = item
                band_flag = augment_band and (rng.random() < 0.20)
                band_seed = int(rng.integers(0, 2**31 - 1)) if band_flag else 0
                window.append(
                    pool.submit(_featurize_candidate, row, raw_src, band_flag, band_seed, extract)
                )

        fill_window()
        while window:
            prepared = window.popleft().result()
            fill_window()
            if prepared is None:
                continue
            row, audio, feats = prepared
            item = labels(feats, align(row, audio))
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
        iter_candidates(), extract, align, limit, rng, status, augment_band=augment_band
    )
    if rows is None:
        raise RuntimeError(f"only suitable samples fewer than requested {limit} in {sources}")
    return rows


def extract_media_examples(entries, extract, align, limit, rng, status, augment_band=False):
    def iter_candidates():
        for idx in rng.permutation(len(entries)):
            audio_path, row = entries[int(idx)]
            yield row, audio_path

    rows = _collect_extracted(
        iter_candidates(), extract, align, limit, rng, status, augment_band=augment_band
    )
    if rows is None:
        raise RuntimeError(f"only suitable media samples fewer than requested {limit} in {status}")
    return rows


def save_features(cache: Path, rows) -> None:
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


def cache_matches(path: Path, count: int) -> bool:
    if not path.exists():
        return False
    with np.load(path) as data:
        return (
            "version" in data
            and int(data["version"]) == CACHE_VERSION
            and int(data["utterances"]) == count
        )


def _build_aligner(corpus: CorpusSpec, split: str, teachers: TeacherPool):
    if corpus.teacher == "labeled":
        return lambda row, _: labeled_phones(row)
    teacher = teachers.get(corpus.teacher)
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

    for data_index, corpus in enumerate(recipe.active_corpora):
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
            if cache_matches(cache, limit):
                print(f"Using {cache}", flush=True)
                continue

            align = _build_aligner(corpus, split, teachers)
            rng = np.random.default_rng(SEED + 10 + data_index * 2 + split_index)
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
                )
            save_features(cache, rows)
