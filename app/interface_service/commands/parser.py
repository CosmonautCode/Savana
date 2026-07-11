"""Slash-command parsing for the chat screen.

Each command is a small function that mutates a ChatState in place.
Returning `False` from a command tells the caller to exit.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable


@dataclass
class ChatState:
    """Mutable per-session sampling settings + flags."""

    n_loops: int
    max_new_tokens: int
    temperature: float
    top_k: int
    use_chat_template: bool

    def summary(self) -> str:
        return (
            f"loops={self.n_loops}  temp={self.temperature}  "
            f"topk={self.top_k}  tokens={self.max_new_tokens}  "
            f"template={'ON' if self.use_chat_template else 'OFF'}"
        )


def _cmd_loops(state: ChatState, arg: str) -> str:
    n = int(arg)
    if n < 1:
        return "n_loops must be >= 1"
    state.n_loops = n
    return f"n_loops = {state.n_loops}"


def _cmd_temp(state: ChatState, arg: str) -> str:
    t = float(arg)
    if t <= 0:
        return "temperature must be > 0 (try 0.1 for near-greedy sampling)"
    state.temperature = t
    return f"temperature = {state.temperature}"


def _cmd_topk(state: ChatState, arg: str) -> str:
    k = int(arg)
    if k < 0:
        return "top_k must be >= 0 (0 disables top-k)"
    state.top_k = k
    return f"top_k = {state.top_k}"


def _cmd_tokens(state: ChatState, arg: str) -> str:
    n = int(arg)
    if n < 1:
        return "max_new_tokens must be >= 1"
    state.max_new_tokens = n
    return f"max_new_tokens = {state.max_new_tokens}"


def _cmd_raw(state: ChatState, arg: str) -> str:
    state.use_chat_template = not state.use_chat_template
    return f"chat template = {'ON' if state.use_chat_template else 'OFF (raw)'}"


def _cmd_info(state: ChatState, arg: str) -> str:
    return state.summary()


_COMMANDS: dict[str, Callable[[ChatState, str], str]] = {
    "loops": _cmd_loops,
    "temp": _cmd_temp,
    "topk": _cmd_topk,
    "tokens": _cmd_tokens,
    "raw": _cmd_raw,
    "info": _cmd_info,
}


def is_command(line: str) -> bool:
    """True if `line` looks like a slash command."""
    return line.startswith("/")


def handle_command(line: str, state: ChatState) -> str | None:
    """Apply a slash command. Returns a status string, or None if not a command."""
    if not is_command(line):
        return None
    parts = line[1:].strip().split(maxsplit=1)
    if not parts:
        return "empty command"
    name = parts[0].lower()
    arg = parts[1] if len(parts) > 1 else ""
    fn = _COMMANDS.get(name)
    if fn is None:
        return f"unknown command: /{name}"
    try:
        return fn(state, arg)
    except (ValueError, TypeError) as exc:
        return f"bad argument for /{name}: {exc}"
