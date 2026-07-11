"""Main menu: wordmark + numbered choices, returns the chosen action."""

from __future__ import annotations

from rich.align import Align
from rich.console import Console, Group
from rich.panel import Panel
from rich.prompt import Prompt

from app.config import AppSettings
from app.interface_service.views.discover import find_runs
from app.model_service import list_variants


_CHOICES = {"1": "chat", "2": "train", "3": "resume", "4": "quit"}


def _status_line(settings: AppSettings) -> str:
    runs = find_runs(settings)
    if not runs:
        return "[meta]No trained models on disk yet.[/]"
    order = list_variants()
    sizes = sorted({r.size for r in runs}, key=order.index)
    return f"[meta]Trained on disk · {', '.join(sizes)}[/]"


def show(console: Console, settings: AppSettings) -> str:
    """Render the menu and return one of: chat, train, resume, quit."""
    console.clear()
    body = Group(
        Align.center("[brand]Savana[/]"),
        Align.center("[help]Recurrent-Depth Transformer[/]"),
        "",
        Align.center(_status_line(settings)),
        "",
        "  [accent]1.[/]  Chat with a model",
        "  [accent]2.[/]  Train a new model",
        "  [accent]3.[/]  Resume training",
        "  [accent]4.[/]  Quit",
    )
    console.print()
    console.print(Align.center(Panel(
        body, border_style="border_strong", padding=(1, 4), width=56,
    )))
    console.print()
    pick = Prompt.ask(
        "Pick", choices=list(_CHOICES.keys()), default="1", console=console,
    )
    return _CHOICES[pick]
