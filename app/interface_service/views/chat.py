"""Chat REPL: load model, loop on input, slash commands, brand styling."""

from __future__ import annotations

from rich.console import Console
from rich.panel import Panel

from app.config import AppSettings
from app.interface_service.commands import ChatState, handle_command, is_command
from app.interface_service.generation import generate_text
from app.model_service.loading import load_checkpoint
from app.training_service.data import ChatTemplate


def run(console: Console, settings: AppSettings) -> None:
    """Load the configured checkpoint and run an interactive chat loop."""
    console.clear()
    ckpt_dir = (
        settings.sft_dir() if settings.CHAT.USE_SFT_CHECKPOINT
        else settings.pretrain_dir()
    )
    stage = "SFT" if settings.CHAT.USE_SFT_CHECKPOINT else "pretrain"
    console.print(Panel(
        f"[eyebrow]CHAT[/]\n"
        f"[title]Talk to the model[/]\n"
        f"[meta]{settings.SIZE} · {stage} · {ckpt_dir}[/]",
        border_style="border_strong", padding=(1, 2),
    ))
    console.print()

    console.print("[help]Loading model…[/]")
    try:
        loaded = load_checkpoint(ckpt_dir=ckpt_dir)
    except Exception as exc:
        console.print(f"[fail]Could not load checkpoint: {exc}[/]")
        console.input("[muted]Press enter to return to menu[/] ")
        return

    state = ChatState(
        n_loops=settings.CHAT.N_LOOPS,
        max_new_tokens=settings.CHAT.MAX_NEW_TOKENS,
        temperature=settings.CHAT.TEMPERATURE,
        top_k=settings.CHAT.TOP_K,
        use_chat_template=settings.CHAT.USE_CHAT_TEMPLATE,
    )
    template = ChatTemplate()
    params = loaded.model.num_parameters() / 1e6
    console.print(
        f"[help]Loaded {params:.1f}M params · step {loaded.step:,}[/]"
    )
    console.print(
        "[help]Slash: /loops 12 · /temp 0.5 · /topk 50 · /raw · /info · /quit[/]"
    )
    console.print()

    while True:
        try:
            line = console.input("[accent]>[/] ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print()
            break
        if not line:
            continue
        if line in ("/quit", "/exit"):
            break
        if is_command(line):
            result = handle_command(line, state)
            if result:
                console.print(f"[muted]{result}[/]")
            continue

        prompt = (
            template.format_prompt(line) if state.use_chat_template else line
        )
        try:
            with console.status("[muted]thinking…[/]", spinner="dots"):
                full = generate_text(
                    loaded, prompt=prompt,
                    n_loops=state.n_loops,
                    max_new_tokens=state.max_new_tokens,
                    temperature=state.temperature, top_k=state.top_k,
                )
        except KeyboardInterrupt:
            console.print("[muted]cancelled[/]")
            console.print()
            continue
        if state.use_chat_template:
            marker = template.assistant_prefix
            idx = full.rfind(marker)
            reply = full[idx + len(marker):].strip() if idx >= 0 else full
        else:
            reply = full[len(prompt):].strip() if full.startswith(prompt) else full
        console.print(reply)
        console.print()
