"""Plain-text chat template used by SFT and chat inference.

Format:
    User: {instruction}
    Assistant: {response}

No new special tokens, so the standard GPT-2 tokenizer needs no resizing.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ChatTemplate:
    """Encodes the User/Assistant text format."""

    user_prefix: str = "User: "
    assistant_prefix: str = "Assistant: "
    turn_separator: str = "\n"

    def format_prompt(self, instruction: str, extra_input: str = "") -> str:
        """Format up to and including the assistant prefix; model continues from there."""
        body = instruction.strip()
        if extra_input.strip():
            body = f"{body}\n{extra_input.strip()}"
        return (
            f"{self.user_prefix}{body}"
            f"{self.turn_separator}"
            f"{self.assistant_prefix}"
        )

    def format_full(self, instruction: str, response: str, extra_input: str = "") -> str:
        """Full turn with the assistant response appended."""
        return self.format_prompt(instruction, extra_input) + response.strip()

    def split(
        self,
        instruction: str,
        response: str,
        extra_input: str = "",
    ) -> tuple[str, str]:
        """Return (prompt_text, response_text) so the SFT trainer can mask the prompt."""
        prompt = self.format_prompt(instruction, extra_input)
        return prompt, response.strip()
