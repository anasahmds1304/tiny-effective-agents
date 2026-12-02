"""Evaluator-optimizer: one model generates, another evaluates and feeds its
criticism back into the next attempt, in a bounded loop.

Post section: "Workflow: Evaluator-optimizer".
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Optional, Tuple

from .llm import LLM


class ProtocolError(RuntimeError):
    """The evaluator's reply didn't start with PASS or FAIL:."""


@dataclass
class RefineResult:
    accepted: bool
    rounds: int
    output: str                                   # last candidate produced
    transcript: List[Tuple[str, str]] = field(default_factory=list)  # (candidate, verdict)


def refine(
    llm: LLM,
    generate_prompt: Callable[[str, Optional[str]], str],  # (task, feedback_or_None) -> prompt
    evaluate_prompt: Callable[[str, str], str],            # (task, candidate) -> prompt
    task: str,
    max_rounds: int = 3,
) -> RefineResult:
    """Generate → evaluate → regenerate with feedback. Never unbounded.

    The evaluator must answer `PASS` or `FAIL: <feedback>`; anything else
    raises ProtocolError rather than being guessed at.
    """
    if max_rounds < 1:
        raise ValueError("max_rounds must be >= 1")
    feedback: Optional[str] = None
    transcript: List[Tuple[str, str]] = []
    candidate = ""
    for round_no in range(1, max_rounds + 1):
        candidate = llm(generate_prompt(task, feedback))
        verdict = llm(evaluate_prompt(task, candidate)).strip()
        transcript.append((candidate, verdict))
        if verdict.upper().startswith("PASS"):
            return RefineResult(accepted=True, rounds=round_no, output=candidate, transcript=transcript)
        if not verdict.upper().startswith("FAIL:"):
            raise ProtocolError(f"evaluator must say PASS or FAIL:, got {verdict[:80]!r}")
        feedback = verdict[5:].strip()
    return RefineResult(accepted=False, rounds=max_rounds, output=candidate, transcript=transcript)
