#!/usr/bin/env python3
"""Train the 70-D Log-Mel+Cepstral+Delta Causal SwiGLU-TCN (PYKO) from a declarative recipe."""

import argparse
from pathlib import Path

import torch

from pyoko.audio import RustFrontend, default_library_path
from pyoko.datasets import prepare_recipe
from pyoko.recipes import load_recipe
from pyoko.teachers import select_device
from pyoko.trainer import run_training


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", default="acoustic", help="recipe name or .toml path")
    parser.add_argument("--data", type=Path, default=Path("training/data"))
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="output directory for weights, metrics, and card (defaults to recipe default_output)",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="optional directory containing prepared .npz caches",
    )
    parser.add_argument(
        "--lib",
        type=Path,
        default=default_library_path(),
        help="path to built pyoko_c shared library",
    )
    parser.add_argument(
        "--count",
        action="append",
        default=[],
        metavar="CORPUS[.val]=N",
        help="override sample count for a corpus (repeatable, e.g. --count thchs30=200)",
    )
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="override mini-batch size (default 96 GPU/XPU, 32 CPU)",
    )
    parser.add_argument(
        "--no-bf16", action="store_true", help="disable bfloat16 autocast on GPU/XPU"
    )
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--fleurs-revision", default=None)
    parser.add_argument("--train-only", action="store_true", help="reuse prepared .npz caches")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="evaluate an existing PYKO weight file without training",
    )
    args = parser.parse_args()

    if args.epochs < 1 or args.threads < 1 or (args.batch_size is not None and args.batch_size < 1):
        parser.error("epochs, batch-size, and threads must be positive")
    if (args.train_only and args.prepare_only) or (args.eval_only and args.prepare_only):
        parser.error("select at most one stage override")

    asset_overrides = (
        {"fleurs": {"revision": args.fleurs_revision}} if args.fleurs_revision else None
    )
    try:
        recipe = load_recipe(
            args.recipe,
            count_overrides=args.count,
            asset_overrides=asset_overrides,
        )
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))

    output = args.output or recipe.default_output
    cache_dir = args.cache_dir or output

    torch.set_num_threads(args.threads)
    device = select_device(args.device)
    rust = RustFrontend(args.lib)
    print(f"Using recipe '{recipe.name}' on {device}", flush=True)
    output.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    if not args.train_only and not args.eval_only:
        prepare_recipe(recipe, args.data, cache_dir, device, rust)
    if not args.prepare_only:
        run_training(
            recipe=recipe,
            output=output,
            cache_dir=cache_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            no_bf16=args.no_bf16,
            eval_only=args.eval_only,
            device=device,
            rust=rust,
        )


if __name__ == "__main__":
    main()
