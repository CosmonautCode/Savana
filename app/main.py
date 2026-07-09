"""Savana command-line interface.

Single entry point for every operation: data prep, pretraining, SFT, and
the interactive TUI. `--size` and `--data` flag the most common overrides
without touching the .env file.

Examples (once `uv sync` has installed the `savana` console script):
    savana                     # open the TUI (same as `savana run`)
    savana run                 # open the TUI menu
    savana chat                # open the TUI on the chat screen
    savana prep --size 75m     # headless dataset prep
    savana train --size 250m   # headless pretraining
    savana sft --size 250m     # headless SFT

`uv run savana ...` works equivalently inside the project venv.
"""

from __future__ import annotations

import argparse
import sys
from typing import get_args

from app.config import DataSource, SizeName, get_settings, reset_settings
from app.model_service import list_variants


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="savana",
        description="Train and chat with an Savana Recurrent-Depth Transformer.",
    )
    sub = p.add_subparsers(dest="cmd")

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--size", choices=list(get_args(SizeName)),
        help="Override settings.SIZE for this run.",
    )
    common.add_argument(
        "--data", choices=list(get_args(DataSource)),
        help="Override settings.DATA.SOURCE for this run.",
    )

    sub.add_parser("run", parents=[common], help="Open the interactive TUI (default).")
    sub.add_parser("ui", parents=[common], help="Alias for `run`.")
    sub.add_parser("chat", parents=[common], help="Open the TUI on the chat screen.")

    sub.add_parser("prep", parents=[common], help="Tokenize the pretrain corpus.")
    sub.add_parser("prep-sft", parents=[common], help="Tokenize Alpaca for SFT.")

    train_p = sub.add_parser("train", parents=[common], help="Pretrain a model headlessly.")
    train_p.add_argument("--steps", type=int, help="Override train.TOTAL_STEPS.")

    sft_p = sub.add_parser("sft", parents=[common], help="SFT headlessly.")
    sft_p.add_argument("--steps", type=int, help="Override sft.TOTAL_STEPS.")

    sub.add_parser("info", parents=[common], help="Print current configuration.")
    sub.add_parser("variants", help="List registered size variants.")
    return p


def _apply_overrides(args: argparse.Namespace) -> None:
    reset_settings()
    settings = get_settings()
    if getattr(args, "size", None):
        settings.SIZE = args.size
    if getattr(args, "data", None):
        settings.DATA.SOURCE = args.data
    if getattr(args, "steps", None):
        if args.cmd == "train":
            settings.TRAIN.TOTAL_STEPS = args.steps
        elif args.cmd == "sft":
            settings.SFT.TOTAL_STEPS = args.steps


def _cmd_run(_args) -> None:
    from app.interface_service import InterfaceService
    InterfaceService(get_settings()).run("main")


def _cmd_chat(_args) -> None:
    from app.interface_service import InterfaceService
    InterfaceService(get_settings()).run("chat")


def _cmd_prep(_args) -> None:
    from app.training_service import TrainingService
    TrainingService(get_settings()).prepare_pretrain()


def _cmd_prep_sft(_args) -> None:
    from app.training_service import TrainingService
    TrainingService(get_settings()).prepare_sft()


def _cmd_train(_args) -> None:
    from app.training_service import TrainingService
    TrainingService(get_settings()).pretrain()


def _cmd_sft(_args) -> None:
    from app.training_service import TrainingService
    TrainingService(get_settings()).sft()


def _cmd_info(_args) -> None:
    s = get_settings()
    print(f"size:               {s.SIZE}")
    print(f"data source:        {s.DATA.SOURCE}")
    print(f"data subdir:        {s.data_subdir()}")
    print(f"pretrain ckpt dir:  {s.pretrain_dir()}")
    print(f"sft ckpt dir:       {s.sft_dir()}")
    print(f"tokenizer:          {s.DATA.TOKENIZER_ID}")
    print(f"train total_steps:  {s.TRAIN.TOTAL_STEPS}")
    print(f"sft total_steps:    {s.SFT.TOTAL_STEPS}")
    print(f"chat use_sft:       {s.CHAT.USE_SFT_CHECKPOINT}")


def _cmd_variants(_args) -> None:
    for name in list_variants():
        print(name)


_DISPATCH = {
    "run": _cmd_run,
    "ui": _cmd_run,
    "chat": _cmd_chat,
    "prep": _cmd_prep,
    "prep-sft": _cmd_prep_sft,
    "train": _cmd_train,
    "sft": _cmd_sft,
    "info": _cmd_info,
    "variants": _cmd_variants,
}


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.cmd is None:
        args.cmd = "run"
    _apply_overrides(args)
    _DISPATCH[args.cmd](args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
