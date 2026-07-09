"""Train-setup wizard: pick size + stage by number, review the plan, edit, launch.

Flow:
    Size  ->  Stage  ->  Summary
                         1. Start training
                         2. Edit settings   ->  field menu  ->  edit -> back
                         3. Cancel

Every prompt is a numbered pick. Each rendered section opens with a blank
line so its top border stays clear of whatever sits above it.
"""

from __future__ import annotations

from rich import box
from rich.console import Console, Group
from rich.panel import Panel
from rich.prompt import FloatPrompt, IntPrompt, Prompt
from rich.table import Table

from app.config import AppSettings
from app.model_service import list_variants


_SUMMARY_CHOICES = {"1": "start", "2": "edit", "3": "cancel"}
_STAGE_OPTIONS = [("Pretrain", "pretrain"), ("SFT", "sft")]
_DATASET_OPTIONS = [("Wikipedia", "wikipedia"), ("FineWeb-Edu", "fineweb_edu")]


def show(console: Console, settings: AppSettings) -> str | None:
    """Walk size + stage, loop on summary, return the stage to launch or None."""
    console.clear()
    console.print()
    console.print(Panel(
        Group(
            "[eyebrow]TRAIN A NEW MODEL[/]",
            "[title]New training run[/]",
            "[help]Pick a size. Everything else uses sensible defaults.[/]",
        ),
        border_style="border_strong", padding=(1, 2),
    ))

    size_options = [(s, s) for s in list_variants()]
    settings.SIZE = _pick_from(console, "Model size", size_options, settings.SIZE)
    stage = _pick_from(console, "Stage", _STAGE_OPTIONS, "pretrain")

    while True:
        action = _summary_screen(console, settings, stage)
        if action == "start":
            return stage
        if action == "cancel":
            return None
        if action == "edit":
            _edit_loop(console, settings, stage)


def _pick_from(
    console: Console,
    label: str,
    items: list[tuple[str, str]],
    default_value: str,
) -> str:
    """Numbered list. `items` are (display, value) pairs. Returns the chosen value."""
    console.print()
    console.print(f"[muted_soft]{label}[/]")
    default_idx = "1"
    for i, (display, value) in enumerate(items, 1):
        if value == default_value:
            default_idx = str(i)
        console.print(f"  [accent]{i}.[/]  {display}")
    console.print()
    pick = Prompt.ask(
        "Pick",
        choices=[str(i) for i in range(1, len(items) + 1)],
        default=default_idx,
        console=console,
    )
    return items[int(pick) - 1][1]


def _summary_screen(console: Console, settings: AppSettings, stage: str) -> str:
    console.clear()
    console.print()
    console.print(Panel(
        _summary_table(settings, stage),
        title="[brand]Training plan[/]",
        border_style="border_strong",
        padding=(1, 2),
    ))
    console.print()
    console.print("  [accent]1.[/]  Start training")
    console.print("  [accent]2.[/]  Edit settings")
    console.print("  [accent]3.[/]  Cancel")
    console.print()
    pick = Prompt.ask(
        "Pick", choices=list(_SUMMARY_CHOICES), default="1", console=console,
    )
    return _SUMMARY_CHOICES[pick]


def _summary_table(settings: AppSettings, stage: str) -> Table:
    base = settings.SFT if stage == "sft" else settings.TRAIN
    t = Table(box=box.MINIMAL, show_header=False, padding=(0, 2))
    t.add_column(style="muted_soft", justify="right")
    t.add_column(style="ink")
    t.add_row("size", settings.SIZE)
    t.add_row("stage", stage)
    if stage == "pretrain":
        t.add_row("dataset", settings.DATA.SOURCE)
    t.add_row("total steps", f"{base.TOTAL_STEPS:,}")
    t.add_row("micro batch", str(base.MICRO_BATCH))
    t.add_row("grad accum", str(base.GRAD_ACCUM))
    t.add_row("effective batch", f"{base.MICRO_BATCH * base.GRAD_ACCUM} sequences")
    t.add_row("learning rate", str(base.LEARNING_RATE))
    t.add_row("sequence length", str(base.SEQ_LEN))
    return t


def _editable_fields(settings: AppSettings, stage: str) -> list[tuple[str, str]]:
    base = settings.SFT if stage == "sft" else settings.TRAIN
    fields: list[tuple[str, str]] = []
    if stage == "pretrain":
        fields.append(("Dataset", settings.DATA.SOURCE))
    fields += [
        ("Total steps", f"{base.TOTAL_STEPS:,}"),
        ("Micro batch", str(base.MICRO_BATCH)),
        ("Grad accum", str(base.GRAD_ACCUM)),
        ("Learning rate", str(base.LEARNING_RATE)),
        ("Sequence length", str(base.SEQ_LEN)),
    ]
    return fields


def _edit_loop(console: Console, settings: AppSettings, stage: str) -> None:
    """Sub-menu: pick a field, edit it, repeat until 'b'."""
    while True:
        fields = _editable_fields(settings, stage)
        console.clear()
        console.print()
        console.print(Panel(
            "[eyebrow]EDIT SETTINGS[/]\n[title]Pick a field to change[/]",
            border_style="border_strong", padding=(1, 2),
        ))
        console.print()

        t = Table(box=box.MINIMAL, show_header=False, padding=(0, 2))
        t.add_column(style="accent", justify="right")
        t.add_column(style="ink")
        t.add_column(style="muted")
        for i, (name, value) in enumerate(fields, 1):
            t.add_row(f"{i}.", name, value)
        t.add_row("b.", "Back to summary", "")
        console.print(t)
        console.print()

        choices = [str(i) for i in range(1, len(fields) + 1)] + ["b"]
        pick = Prompt.ask("Pick", choices=choices, default="b", console=console)
        if pick == "b":
            return
        _apply_edit(console, settings, stage, fields[int(pick) - 1][0])


def _apply_edit(console: Console, settings: AppSettings, stage: str, field: str) -> None:
    base = settings.SFT if stage == "sft" else settings.TRAIN
    if field == "Dataset":
        settings.DATA.SOURCE = _pick_from(
            console, "Dataset", _DATASET_OPTIONS, settings.DATA.SOURCE,
        )
        return
    console.print()
    if field == "Total steps":
        base.TOTAL_STEPS = IntPrompt.ask(
            "Total steps", default=base.TOTAL_STEPS, console=console,
        )
    elif field == "Micro batch":
        base.MICRO_BATCH = IntPrompt.ask(
            "Micro batch", default=base.MICRO_BATCH, console=console,
        )
    elif field == "Grad accum":
        base.GRAD_ACCUM = IntPrompt.ask(
            "Grad accum", default=base.GRAD_ACCUM, console=console,
        )
    elif field == "Learning rate":
        base.LEARNING_RATE = FloatPrompt.ask(
            "Learning rate", default=base.LEARNING_RATE, console=console,
        )
    elif field == "Sequence length":
        base.SEQ_LEN = IntPrompt.ask(
            "Sequence length", default=base.SEQ_LEN, console=console,
        )
