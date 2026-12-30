"""Run CCR-DRP on the bundled ten-fold benchmark."""
import argparse
from dataclasses import replace
import os
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch

from ccr_drp.training import RECIPES, summarize, train_fold


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=tuple(RECIPES), default="mixed")
    parser.add_argument("--fold", choices=[str(i) for i in range(10)] + ["all"], default="0")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--output", type=Path, default=Path("runs"), help="Root for new results.")
    parser.add_argument("--epochs", type=int, help="Override the epoch cap (minimum 3).")
    parser.add_argument("--patience", type=int, help="Override early stopping patience (minimum 2).")
    parser.add_argument("--batch-size", type=int, help="Override the ordinary training batch size.")
    parser.add_argument("--smoke-test", action="store_true",
                        help="Check a single fold with short updates and no test evaluation.")
    args = parser.parse_args()
    if args.smoke_test and args.fold == "all":
        parser.error("Choose one fold for a smoke test.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this PyTorch environment. Use --device cpu.")
    device = args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(min(6, torch.get_num_threads()) if device == "cpu" else 1)

    overrides = {k: v for k, v in vars(args).items()
                 if k in ("epochs", "patience", "batch_size") and v is not None}
    if args.smoke_test and overrides:
        parser.error("The smoke test uses fixed short updates. Omit training overrides.")
    recipe = replace(RECIPES[args.split], **overrides)
    if recipe.epochs < 3 or recipe.patience < 2 or recipe.batch_size < 1:
        parser.error("Use at least 3 epochs, patience of at least 2 and a positive batch size.")

    folds = range(10) if args.fold == "all" else [int(args.fold)]
    root = args.output / args.split
    if not args.smoke_test:
        for fold in folds:
            if (root / f"fold_{fold}").exists():
                parser.error(f"{root / f'fold_{fold}'} already exists. Choose another --output.")
    results = []
    for fold in folds:
        results.append(train_fold(args.split, fold, recipe, torch.device(device),
                                  root / f"fold_{fold}", args.smoke_test))
    if args.fold == "all":
        summarize(results, root)


if __name__ == "__main__":
    main()
