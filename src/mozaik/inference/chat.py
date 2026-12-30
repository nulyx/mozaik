"""Multi-turn chat session on top of :class:`Generator`."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

from mozaik.inference.generator import Generator
from mozaik.tokenizer.chat_template import encode_chat, with_system_prompt


class ChatSession:
    def __init__(
        self,
        generator: Generator,
        system_prompt: str | None = None,
        max_bytes: int = 512,
        **sampling,
    ) -> None:
        self.generator = generator
        self.system_prompt = system_prompt
        self.max_bytes = max_bytes
        self.sampling = sampling
        self.history: list[dict] = []

    def reset(self) -> None:
        self.history = []

    def set_system(self, prompt: str | None) -> None:
        self.system_prompt = prompt

    def set(self, **sampling) -> None:
        from dataclasses import fields

        from mozaik.inference.sampling import SamplingConfig

        if "max_bytes" in sampling:
            max_bytes = int(sampling.pop("max_bytes"))
            if max_bytes <= 0:
                raise ValueError("max_bytes must be > 0")
            self.max_bytes = max_bytes
        valid = {f.name for f in fields(SamplingConfig)}
        unknown = sorted(set(sampling) - valid)
        if unknown:
            raise ValueError(
                f"unknown setting(s): {', '.join(unknown)}; "
                f"valid: {', '.join(sorted(valid | {'max_bytes'}))}"
            )
        if "repetition_penalty" in sampling and sampling["repetition_penalty"] <= 0:
            raise ValueError("repetition_penalty must be > 0")
        self.sampling.update(sampling)

    def _fit_history(self) -> None:
        """Drop the oldest turns until prompt + reply fit in the context window."""
        limit = self.generator.cfg.max_seq_len - self.max_bytes
        while len(self.history) > 1:
            ids = encode_chat(
                with_system_prompt(self.history, self.system_prompt),
                add_generation_prompt=True,
                layout=self.generator.layout,
            ).ids
            if len(ids) <= limit:
                return
            self.history = self.history[2:] if len(self.history) > 2 else self.history[1:]

    def ask(self, text: str, seed: int | None = None) -> Iterator[str]:
        """Stream the reply to ``text`` and store both turns in the history."""
        self.history.append({"role": "user", "content": text})
        self._fit_history()
        pieces: list[str] = []
        try:
            for piece in self.generator.chat_stream(
                self.history, self.max_bytes, self.system_prompt, seed, **self.sampling
            ):
                pieces.append(piece)
                yield piece
        except BaseException:
            if self.history and self.history[-1]["role"] == "user":
                self.history.pop()
            raise
        self.history.append({"role": "assistant", "content": "".join(pieces)})

    @property
    def last_stop(self) -> str | None:
        """Why the last reply stopped: ``"end"``/``"eos"`` (the model ended it) or ``"limit"``."""
        return self.generator.last_stop

    def save(self, path: str | Path) -> None:
        data = {"system": self.system_prompt, "messages": self.history}
        Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
