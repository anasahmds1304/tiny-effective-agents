"""Prompt chaining: fixed sequence of LLM calls, each step feeding the next,
with optional programmatic gates between steps.

Post section: "Workflow: Prompt chaining".
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

from .llm import LLM


@dataclass
class Step:
    name: str
    prompt: Callable[[str], str]           # builds this step's prompt from the running text
    gate: Optional[Callable[[str], bool]] = None  # programmatic check on this step's output


@dataclass
class ChainResult:
    ok: bool
    output: str                    # final output (or the output that failed its gate)
    failed_step: Optional[str]     # name of the step whose gate failed, else None
    outputs: Dict[str, str] = field(default_factory=dict)  # every step's output by name


def run_chain(llm: LLM, steps: List[Step], text: str) -> ChainResult:
    """Run steps in order. A failing gate stops the chain at that step."""
    outputs: Dict[str, str] = {}
    for step in steps:
        out = llm(step.prompt(text))
        outputs[step.name] = out
        if step.gate is not None and not step.gate(out):
            return ChainResult(ok=False, output=out, failed_step=step.name, outputs=outputs)
        text = out
    return ChainResult(ok=True, output=text, failed_step=None, outputs=outputs)
