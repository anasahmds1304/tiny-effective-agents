"""LLM plumbing. A model, for every pattern here, is one callable: llm(prompt) -> str.

The source post's advice is to use models directly and skip framework layers,
so this file is the whole "framework": an error type, an offline scripted
stand-in for tests, and an optional real-API adapter.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Tuple, Union

LLM = Callable[[str], str]


class LLMError(RuntimeError):
    """The model call failed or returned nothing usable."""


Rule = Tuple[str, Union[str, Callable[[str], str]]]


@dataclass
class ScriptedLLM:
    """Offline stand-in used by the held-out scenarios.

    `rules` is an ordered list of (substring, response). The first rule whose
    substring appears in the prompt wins. `response` may be a callable of the
    full prompt. Every prompt is recorded in `.calls`.

    A prompt matching no rule raises LLMError on purpose: a scenario should
    fail loudly when the code under test sends a prompt the scenario never
    planned for, instead of passing on a default.
    """

    rules: List[Rule]
    calls: List[str] = field(default_factory=list)

    def __call__(self, prompt: str) -> str:
        self.calls.append(prompt)
        for needle, resp in self.rules:
            if needle in prompt:
                return resp(prompt) if callable(resp) else resp
        raise LLMError(f"no scripted response for prompt: {prompt[:120]!r}")


def anthropic_llm(model: str = "claude-sonnet-5-5", max_tokens: int = 1024) -> LLM:
    """Real adapter, optional. Needs `pip install anthropic` and ANTHROPIC_API_KEY.

    Kept here so the patterns run against a live model unchanged; nothing in
    this repo or its tests requires it.
    """
    try:
        import anthropic  # type: ignore
    except ImportError as e:  # pragma: no cover - depends on environment
        raise LLMError("pip install anthropic to use the live adapter") from e

    client = anthropic.Anthropic()

    def call(prompt: str) -> str:  # pragma: no cover - network
        msg = client.messages.create(
            model=model,
            max_tokens=max_tokens,
            messages=[{"role": "user", "content": prompt}],
        )
        return "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")

    return call
