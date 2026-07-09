"""Training run: header panel, trainer logs flow naturally, footer prompt."""

from __future__ import annotations

from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt

from app.config import AppSettings
from app.training_service import TrainingService


def run(console: Console, settings: AppSettings, stage: str) -> None:
    """Run the trainer for `stage`. Frame the output with brand panels."""
    console.clear()
    out_dir = settings.pretrain_dir() if stage == "pretrain" else settings.sft_dir()
    console.print(Panel(
        f"[eyebrow]TRAINING[/]\n"
        f"[title]{settings.SIZE} · {stage}[/]\n"
        f"[meta]Writing to {out_dir}[/]",
        border_style="border_strong", padding=(1, 2),
    ))
    console.print()

    service = TrainingService(settings)
    try:
        if stage == "pretrain":
            service.pretrain()
        elif stage == "sft":
            service.sft()
        else:
            raise ValueError(f"Unknown stage {stage!r}")
        console.print()
        console.print("[ok]Training complete.[/]")
    except KeyboardInterrupt:
        console.print()
        console.print("[accent]Interrupted by user.[/]")
    except Exception as exc:
        console.print()
        console.print(f"[fail]Training failed:[/] {exc}")
    finally:
        Prompt.ask(
            "Press enter to return to menu",
            default="", show_default=False, console=console,
        )
