"""Resume picker: table of runs with checkpoints; pick one to continue."""

from __future__ import annotations

from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt
from rich.table import Table

from app.config import AppSettings
from app.interface_service.views.discover import find_runs


def show(console: Console, settings: AppSettings) -> str | None:
    """Pick a (size, stage) to resume. Mutates settings.SIZE. Returns stage or None."""
    console.clear()
    runs = find_runs(settings)
    console.print(Panel(
        "[eyebrow]RESUME TRAINING[/]\n"
        "[title]Continue a previous run[/]\n"
        "[help]Pick a row by number, or 'b' to go back.[/]",
        border_style="border_strong", padding=(1, 2),
    ))
    console.print()

    if not runs:
        console.print("[help]No resumable runs found in models/.[/]")
        Prompt.ask("Press enter to go back", default="", show_default=False, console=console)
        return None

    table = Table(box=box.SIMPLE, header_style="eyebrow", padding=(0, 2))
    table.add_column("#", justify="right", style="muted_soft")
    table.add_column("Size", style="ink")
    table.add_column("Stage", style="ink")
    table.add_column("Latest step", justify="right", style="ink")
    table.add_column("Checkpoints kept", justify="right", style="muted")
    for i, r in enumerate(runs, 1):
        table.add_row(
            str(i), r.size, r.stage, f"{r.latest_step:,}", str(r.ckpt_count),
        )
    console.print(table)
    console.print()

    choices = [str(i) for i in range(1, len(runs) + 1)] + ["b"]
    pick = Prompt.ask("Pick", choices=choices, default="b", console=console)
    if pick == "b":
        return None
    r = runs[int(pick) - 1]
    settings.SIZE = r.size
    return r.stage
