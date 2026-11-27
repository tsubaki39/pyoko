"""Declarative TOML recipe loader and validation for Pyoko dataset/training tracks."""

import tomllib
from dataclasses import dataclass, field
from pathlib import Path

RECIPES_DIR = Path(__file__).resolve().parents[1] / "recipes"
REPO_ROOT = Path(__file__).resolve().parents[2]
VALID_TEACHERS = frozenset({"labeled", "mandarin", "japanese", "english"})
VALID_READERS = frozenset({"parquet", "media_json", "aishell3", "noise_neg"})
VALID_ROLES = frozenset({"train_eval", "heldout_eval"})
VALID_ALIGN_MODES = frozenset({"distill", "eval_fallback"})
VALID_SPLIT_KINDS = frozenset(
    {"by_path", "field_in", "modulo", "crc32_mod", "random_row_reserve", "parent_in"}
)


@dataclass(frozen=True)
class ShardRule:
    pattern: str
    stop: int | None = None
    start: int = 0
    step: int = 1
    values: tuple[int, ...] = ()
    ranges: tuple[tuple[int, int, int], ...] = ()

    def expand(self) -> list[str]:
        if self.values:
            indices = self.values
        elif self.ranges:
            merged: set[int] = set()
            for lo, hi, stride in self.ranges:
                merged.update(range(lo, hi, stride))
            indices = tuple(sorted(merged))
        elif self.stop is not None:
            indices = tuple(range(self.start, self.stop, self.step))
        else:
            raise ValueError(f"ShardRule for {self.pattern!r} requires stop, values, or ranges")
        return [self.pattern.format(shard=shard) for shard in indices]


@dataclass(frozen=True)
class UnpackZipSpec:
    archive: str
    target: str
    marker: str = "version"


@dataclass(frozen=True)
class AssetSpec:
    key: str
    repo: str
    kind: str
    revision: str
    local_dir: str
    revision_key: str | None = None
    files: tuple[str, ...] = ()
    shards: tuple[ShardRule, ...] = ()
    include: tuple[str, ...] = ()
    exclude: tuple[str, ...] = ()
    max_workers: int | None = None
    skip_if_exists: str | None = None
    unpack_zip: UnpackZipSpec | None = None

    def resolved_files(self) -> list[str]:
        expanded = list(self.files)
        for rule in self.shards:
            expanded.extend(rule.expand())
        return expanded


@dataclass(frozen=True)
class CorpusSpec:
    name: str
    asset: str
    role: str
    reader: str
    columns: tuple[str, ...] = ()
    text_col: str | None = None
    teacher: str = "labeled"
    align_mode: str = "distill"
    files: tuple[str, ...] = ()
    globs: tuple[str, ...] = ()
    train_files: tuple[str, ...] = ()
    val_files: tuple[str, ...] = ()
    train_globs: tuple[str, ...] = ()
    val_globs: tuple[str, ...] = ()
    root_dir: str | None = None
    audio_ext: str = ".mp3"
    split_rule: dict = field(default_factory=lambda: {"kind": "by_path"})
    filters: tuple[dict, ...] = ()
    train_count: int = 0
    val_count: int = 0
    weight: float = 1.0
    vowel_scales: dict[int, float] = field(default_factory=dict)
    noise_prob: float | None = None
    noise_snr: tuple[float, float] = (12.0, 26.0)
    enabled: bool = True

    def count_for(self, split: str) -> int:
        return self.train_count if split == "train" else self.val_count


@dataclass(frozen=True)
class RecipeSpec:
    name: str
    default_output: Path
    weights_filename: str
    model_card: Path
    license_files: tuple[Path, ...]
    assets: dict[str, AssetSpec]
    corpora: tuple[CorpusSpec, ...]
    noise_asset: str | None = None

    @property
    def active_corpora(self) -> tuple[CorpusSpec, ...]:
        return tuple(c for c in self.corpora if c.enabled)

    @property
    def train_corpora(self) -> tuple[CorpusSpec, ...]:
        return tuple(c for c in self.active_corpora if c.role == "train_eval" and c.train_count > 0)

    @property
    def eval_corpora(self) -> tuple[CorpusSpec, ...]:
        return tuple(c for c in self.active_corpora if c.val_count > 0)

    def revision_metadata(self) -> dict[str, str]:
        return {
            asset.revision_key: asset.revision
            for asset in self.assets.values()
            if asset.revision_key
        }

    def publish_filenames(self) -> tuple[str, ...]:
        return (
            self.weights_filename,
            "metrics.json",
            "README.md",
            *(path.name for path in self.license_files),
        )


def resolve_recipe_path(name_or_path: str | Path) -> Path:
    candidate = Path(name_or_path)
    if candidate.is_file():
        return candidate.resolve()
    by_name = RECIPES_DIR / f"{name_or_path}.toml"
    if by_name.is_file():
        return by_name.resolve()
    if candidate.suffix == ".toml":
        raise FileNotFoundError(f"Recipe file not found: {candidate}")
    raise FileNotFoundError(
        f"Unknown recipe {name_or_path!r}; expected a file or name in {RECIPES_DIR}"
    )


def _read_toml(path: Path) -> dict:
    with path.open("rb") as fh:
        return tomllib.load(fh)


def _merge_recipe_dicts(path: Path, seen: set[Path]) -> dict:
    resolved = path.resolve()
    if resolved in seen:
        raise ValueError(f"Cyclic recipe inheritance involving {resolved}")
    seen.add(resolved)
    raw = _read_toml(resolved)
    parent_ref = raw.get("extends")
    if not parent_ref:
        return raw

    parent_path = (
        (resolved.parent / parent_ref)
        if Path(parent_ref).suffix == ".toml"
        else resolve_recipe_path(parent_ref)
    )
    base = _merge_recipe_dicts(parent_path, seen)

    merged_assets = {k: dict(v) for k, v in base.get("assets", {}).items()}
    for k, v in raw.get("assets", {}).items():
        merged_assets[k] = {**merged_assets.get(k, {}), **v}

    merged_corpora = {k: dict(v) for k, v in base.get("corpora", {}).items()}
    for k, v in raw.get("corpora", {}).items():
        merged_corpora[k] = {**merged_corpora.get(k, {}), **v}

    shared = list(dict.fromkeys([*base.get("shared_assets", ()), *raw.get("shared_assets", ())]))
    out = {**base, **raw}
    out["shared_assets"] = shared
    out["assets"] = merged_assets
    out["corpora"] = merged_corpora
    out.pop("extends", None)
    return out


def _parse_asset(key: str, data: dict) -> AssetSpec:
    kind = data.get("kind", "dataset")
    if kind not in ("dataset", "model"):
        raise ValueError(f"Asset {key!r} has invalid kind {kind!r}")
    shards = tuple(
        ShardRule(
            pattern=item["pattern"],
            stop=item.get("stop"),
            start=int(item.get("start", 0)),
            step=int(item.get("step", 1)),
            values=tuple(int(x) for x in item.get("values", ())),
            ranges=tuple(tuple(int(n) for n in r) for r in item.get("ranges", ())),
        )
        for item in data.get("shards", ())
    )
    unpack_raw = data.get("unpack_zip")
    unpack = (
        UnpackZipSpec(
            archive=unpack_raw["archive"],
            target=unpack_raw["target"],
            marker=unpack_raw.get("marker", "version"),
        )
        if unpack_raw is not None
        else None
    )
    return AssetSpec(
        key=key,
        repo=data["repo"],
        kind=kind,
        revision=data["revision"],
        local_dir=data["local_dir"],
        revision_key=data.get("revision_key"),
        files=tuple(data.get("files", ())),
        shards=shards,
        include=tuple(data.get("include", ())),
        exclude=tuple(data.get("exclude", ())),
        max_workers=int(data["max_workers"]) if "max_workers" in data else None,
        skip_if_exists=data.get("skip_if_exists"),
        unpack_zip=unpack,
    )


def _parse_corpus(name: str, data: dict, known_assets: set[str]) -> CorpusSpec:
    asset = data["asset"]
    if asset not in known_assets:
        raise ValueError(f"Corpus {name!r} references unknown asset {asset!r}")
    role = data.get("role", "train_eval")
    reader = data.get("reader", "parquet")
    teacher = data.get("teacher", "labeled")
    align_mode = data.get("align_mode", "distill")
    split_rule = dict(data.get("split_rule", {"kind": "by_path"}))
    if role not in VALID_ROLES:
        raise ValueError(f"Corpus {name!r} has invalid role {role!r}")
    if reader not in VALID_READERS:
        raise ValueError(f"Corpus {name!r} has invalid reader {reader!r}")
    if teacher not in VALID_TEACHERS:
        raise ValueError(f"Corpus {name!r} has invalid teacher {teacher!r}")
    if align_mode not in VALID_ALIGN_MODES:
        raise ValueError(f"Corpus {name!r} has invalid align_mode {align_mode!r}")
    if split_rule.get("kind") not in VALID_SPLIT_KINDS:
        raise ValueError(f"Corpus {name!r} has invalid split_rule {split_rule!r}")
    vowel_scales = {int(k): float(v) for k, v in data.get("vowel_scales", {}).items()}
    raw_noise_prob = data.get("noise_prob")
    noise_prob = float(raw_noise_prob) if raw_noise_prob is not None else None
    if noise_prob is not None and not (0.0 <= noise_prob <= 1.0):
        raise ValueError(f"Corpus {name!r} has invalid noise_prob {noise_prob!r}; expected [0, 1]")
    raw_snr = data.get("noise_snr", (12.0, 26.0))
    if len(raw_snr) != 2:
        raise ValueError(f"Corpus {name!r} noise_snr must have 2 values, got {raw_snr!r}")
    noise_snr = (float(raw_snr[0]), float(raw_snr[1]))
    if noise_snr[0] > noise_snr[1]:
        raise ValueError(f"Corpus {name!r} has inverted noise_snr {noise_snr!r}")
    return CorpusSpec(
        name=name,
        asset=asset,
        role=role,
        reader=reader,
        columns=tuple(data.get("columns", ())),
        text_col=data.get("text_col"),
        teacher=teacher,
        align_mode=align_mode,
        files=tuple(data.get("files", ())),
        globs=tuple(data.get("globs", ())),
        train_files=tuple(data.get("train_files", ())),
        val_files=tuple(data.get("val_files", ())),
        train_globs=tuple(data.get("train_globs", ())),
        val_globs=tuple(data.get("val_globs", ())),
        root_dir=data.get("root_dir"),
        audio_ext=data.get("audio_ext", ".mp3"),
        split_rule=split_rule,
        filters=tuple(dict(item) for item in data.get("filters", ())),
        train_count=int(data.get("train_count", 0)),
        val_count=int(data.get("val_count", 0)),
        weight=float(data.get("weight", 1.0)),
        vowel_scales=vowel_scales,
        noise_prob=noise_prob,
        noise_snr=noise_snr,
        enabled=bool(data.get("enabled", True)),
    )


def parse_count_overrides(items: list[str] | tuple[str, ...]) -> dict[tuple[str, str], int]:
    """Parse `--count CORPUS=N` or `--count CORPUS.val=N` overrides."""
    parsed: dict[tuple[str, str], int] = {}
    for raw in items:
        if "=" not in raw:
            raise ValueError(
                f"Invalid --count override {raw!r}; expected CORPUS=N or CORPUS.split=N"
            )
        key, value_str = raw.split("=", 1)
        count = int(value_str)
        if count < 0:
            raise ValueError(f"Count override for {key!r} must be >= 0, got {count}")
        if "." in key:
            corpus, split = key.split(".", 1)
            if split not in ("train", "val"):
                raise ValueError(f"Invalid split in --count {raw!r}; expected 'train' or 'val'")
        else:
            corpus, split = key, "train"
        parsed[(corpus, split)] = count
    return parsed


def _resolve_repo_path(raw: str) -> Path:
    path = Path(raw)
    return path if path.is_absolute() else (REPO_ROOT / path)


def load_recipe(
    name_or_path: str | Path = "acoustic",
    count_overrides: list[str] | tuple[str, ...] = (),
    asset_overrides: dict[str, dict[str, str]] | None = None,
) -> RecipeSpec:
    """Load, resolve inheritance, validate, and apply overrides to a training recipe."""
    path = resolve_recipe_path(name_or_path)
    raw = _merge_recipe_dicts(path, seen=set())
    shared_raw = _read_toml(RECIPES_DIR / "assets.toml").get("assets", {})

    raw_assets: dict[str, dict] = {}
    for key in raw.get("shared_assets", ()):
        if key not in shared_raw:
            raise ValueError(f"Recipe {path.name} references unknown shared asset {key!r}")
        raw_assets[key] = dict(shared_raw[key])
    for key, asset_dict in raw.get("assets", {}).items():
        raw_assets[key] = {**raw_assets.get(key, {}), **asset_dict}
    if asset_overrides:
        for key, patch in asset_overrides.items():
            if key not in raw_assets:
                raise ValueError(f"Unknown asset override key {key!r}")
            raw_assets[key] = {**raw_assets[key], **patch}

    assets = {key: _parse_asset(key, val) for key, val in raw_assets.items()}
    overrides = parse_count_overrides(count_overrides)
    raw_corpora = raw.get("corpora", {})
    for corpus_name, _ in overrides:
        if corpus_name not in raw_corpora:
            raise ValueError(f"Unknown corpus {corpus_name!r} in --count override")

    corpora_list: list[CorpusSpec] = []
    known_assets = set(assets.keys())
    for name, cdict in raw_corpora.items():
        patched = dict(cdict)
        if (name, "train") in overrides:
            patched["train_count"] = overrides[(name, "train")]
        if (name, "val") in overrides:
            patched["val_count"] = overrides[(name, "val")]
        corpora_list.append(_parse_corpus(name, patched, known_assets))

    model_card = _resolve_repo_path(raw["model_card"])
    if not model_card.is_file():
        raise FileNotFoundError(f"Recipe model card does not exist: {model_card}")
    license_files = tuple(_resolve_repo_path(p) for p in raw.get("license_files", ()))
    for lf in license_files:
        if not lf.is_file():
            raise FileNotFoundError(f"Recipe license file does not exist: {lf}")

    noise_asset = raw.get("noise_asset")
    if noise_asset is not None and noise_asset not in known_assets:
        raise ValueError(f"Recipe {raw['name']!r} references unknown noise_asset {noise_asset!r}")

    return RecipeSpec(
        name=raw["name"],
        default_output=_resolve_repo_path(raw["default_output"]),
        weights_filename=raw.get("weights_filename", "acoustic.pyk"),
        model_card=model_card,
        license_files=license_files,
        assets=assets,
        corpora=tuple(corpora_list),
        noise_asset=noise_asset,
    )
