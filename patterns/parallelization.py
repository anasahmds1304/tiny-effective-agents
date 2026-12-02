"""Parallelization: sectioning (split work, do pieces independently, combine)
and voting (same task several times, majority wins).

Post section: "Workflow: Parallelization". The post's point is the control
flow, so pieces run in a simple loop here; swapping in a thread pool changes
nothing about the contract.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence

from .llm import LLM


def sectioned(
    llm: LLM,
    make_prompt: Callable[[str], str],
    sections: Sequence[str],
    combine: Callable[[List[str]], str],
) -> str:
    """One call per section; outputs handed to `combine` in input order."""
    outputs = [llm(make_prompt(s)) for s in sections]
    return combine(outputs)


@dataclass
class VoteResult:
    winner: Optional[str]   # None when tied
    votes: List[str]        # normalized votes, in call order
    tie: bool


def vote(
    llm: LLM,
    prompts: Sequence[str],
    normalize: Callable[[str], str] = lambda s: s.strip().lower(),
) -> VoteResult:
    """One call per prompt variant; majority answer after normalization.

    A tie is reported, not resolved: `winner=None, tie=True`. What a tie means
    (retry, escalate, fail safe) is the caller's decision, so this function
    refuses to pick silently.
    """
    votes = [normalize(llm(p)) for p in prompts]
    counts = Counter(votes)
    top_count = counts.most_common(1)[0][1]
    leaders = [v for v, c in counts.items() if c == top_count]
    if len(leaders) > 1:
        return VoteResult(winner=None, votes=votes, tie=True)
    return VoteResult(winner=leaders[0], votes=votes, tie=False)
