"""Manifest-driven Hugging Face Hub downloads, unpacking, and publishing."""

import json
import shutil
import subprocess
import time
import zipfile
from pathlib import Path, PurePosixPath

from pyoko.recipes import AssetSpec, RecipeSpec


def hf(*args: object) -> None:
    cmd = ["hf", *map(str, args)]
    for attempt in range(4):
        try:
            subprocess.run(cmd, check=True)
            return
        except subprocess.CalledProcessError:
            if attempt == 3 or (args and args[0] != "download"):
                raise
            time.sleep(3)


def unpack_zip(archive: Path, target: Path, marker: str = "version") -> None:
    """Extract a zip archive into target without nesting its top-level folder."""
    if (target / marker).is_file():
        return
    staging = target.with_name(f"{target.name}.tmp")
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            parts = PurePosixPath(info.filename).parts
            rel = PurePosixPath(*parts[1:]) if len(parts) > 1 else PurePosixPath(*parts)
            dest = staging / Path(*rel.parts)
            dest.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, dest.open("wb") as dst:
                shutil.copyfileobj(src, dst)
    shutil.rmtree(target, ignore_errors=True)
    staging.replace(target)


def fetch_asset(asset: AssetSpec, data_dir: Path) -> None:
    """Download one declared dataset or model asset into data_dir."""
    local_dir = data_dir / asset.local_dir
    if asset.skip_if_exists and (local_dir / asset.skip_if_exists).is_file():
        return

    cmd: list[object] = ["download", asset.repo]
    if asset.kind == "dataset":
        cmd.extend(["--type", "dataset"])
    cmd.extend(["--revision", asset.revision, "--local-dir", local_dir])
    if asset.max_workers is not None:
        cmd.extend(["--max-workers", str(asset.max_workers)])
    for pattern in asset.include:
        cmd.extend(["--include", pattern])
    for pattern in asset.exclude:
        cmd.extend(["--exclude", pattern])
    cmd.extend(asset.resolved_files())
    hf(*cmd)

    if asset.unpack_zip is not None:
        unpack_zip(
            local_dir / asset.unpack_zip.archive,
            data_dir / asset.unpack_zip.target,
            marker=asset.unpack_zip.marker,
        )


def fetch_recipe(recipe: RecipeSpec, data_dir: Path, only: set[str] | None = None) -> None:
    """Fetch all (or filtered) Hugging Face assets declared by a recipe."""
    for key, asset in recipe.assets.items():
        if only is not None and key not in only:
            continue
        print(
            f"Fetching [{key}] {asset.repo}@{asset.revision[:10]} -> {asset.local_dir}", flush=True
        )
        fetch_asset(asset, data_dir)


def resolve_publish_files(directory: Path, recipe: RecipeSpec | None = None) -> tuple[str, ...]:
    metrics_path = directory / "metrics.json"
    if metrics_path.is_file():
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        listed = metrics.get("publish_files")
        if listed:
            return tuple(listed)
    if recipe is not None:
        return recipe.publish_filenames()
    return ("acoustic.pyk", "metrics.json", "README.md", "LICENSE-MIT", "LICENSE-APACHE")


def publish_artifacts(
    repo: str,
    directory: Path,
    recipe: RecipeSpec | None = None,
    create_private: bool = False,
) -> tuple[str, ...]:
    """Validate required model/card/license artifacts in directory and upload to HF Hub."""
    files = resolve_publish_files(directory, recipe=recipe)
    for name in files:
        if not (directory / name).is_file():
            raise FileNotFoundError(f"missing {name} in {directory}")
    if create_private:
        hf("repos", "create", repo, "--type", "model", "--private", "--exist-ok")
    hf(
        "upload",
        repo,
        directory,
        ".",
        *(value for name in files for value in ("--include", name)),
    )
    return files
