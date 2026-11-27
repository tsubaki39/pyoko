#!/usr/bin/env python3
"""Fetch pinned recipe assets, inspect recipe manifests, or publish artifacts to HF Hub."""

import argparse
from pathlib import Path

from pyoko.hub_ops import fetch_recipe, publish_artifacts
from pyoko.recipes import load_recipe


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    fetch = sub.add_parser("fetch", help="download datasets and teachers declared by a recipe")
    fetch.add_argument("--recipe", default="acoustic", help="recipe name or .toml path")
    fetch.add_argument("--data", type=Path, default=Path("training/data"))
    fetch.add_argument("--only", nargs="*", default=None, help="subset of asset keys to fetch")
    fetch.add_argument("--fleurs-revision", default=None, help="override pinned fleurs revision")

    info = sub.add_parser("list", help="print assets and corpora configured in a recipe")
    info.add_argument("--recipe", default="acoustic", help="recipe name or .toml path")

    publish = sub.add_parser("publish", help="upload trained model and metadata to HF Hub")
    publish.add_argument("repo", help="namespace/model")
    publish.add_argument("directory", type=Path, help="generated model and model card directory")
    publish.add_argument(
        "--recipe", default=None, help="optional fallback recipe for publish files"
    )
    publish.add_argument("--create-private", action="store_true")

    args = parser.parse_args()
    if args.command == "fetch":
        asset_overrides = (
            {"fleurs": {"revision": args.fleurs_revision}} if args.fleurs_revision else None
        )
        recipe = load_recipe(args.recipe, asset_overrides=asset_overrides)
        only = set(args.only) if args.only else None
        if only:
            unknown = only - set(recipe.assets.keys())
            if unknown:
                parser.error(f"unknown asset key(s): {', '.join(sorted(unknown))}")
        fetch_recipe(recipe, args.data, only=only)
    elif args.command == "list":
        recipe = load_recipe(args.recipe)
        print(
            f"Recipe: {recipe.name}\nOutput: {recipe.default_output}\nCard:   {recipe.model_card}"
        )
        print("Assets:")
        for key, asset in recipe.assets.items():
            print(
                f"  {key:18s} {asset.kind:7s} {asset.repo}@{asset.revision[:10]} -> {asset.local_dir}"
            )
        print("Corpora:")
        for c in recipe.active_corpora:
            print(
                f"  {c.name:16s} role={c.role:12s} teacher={c.teacher:8s} "
                f"train={c.train_count:<5d} val={c.val_count:<4d} w={c.weight:.2f}"
            )
    else:
        recipe = load_recipe(args.recipe) if args.recipe else None
        try:
            publish_artifacts(
                args.repo, args.directory, recipe=recipe, create_private=args.create_private
            )
        except FileNotFoundError as exc:
            parser.error(f"{exc} in {args.directory}")


if __name__ == "__main__":
    main()
