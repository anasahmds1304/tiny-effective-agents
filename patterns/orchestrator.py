"""Orchestrator-workers: a central model breaks the task into subtasks it
invents at runtime, workers do them, a synthesizer combines the results.

Post section: "Workflow: Orchestrator-workers". The difference from plain
parallelization, per the post, is that the subtasks aren't known in advance —
so the orchestrator's plan is model output and must be gated, not trusted.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence, Tuple

from .llm import LLM, LLMError


class OrchestrationError(RuntimeError):
    """The orchestrator's plan was unusable (not a JSON array, or empty)."""


@dataclass
class WorkerResult:
    subtask: str
    output: Optional[str]      # None means the worker failed after retry
    attempts: int
    error: Optional[str] = None


@dataclass
class Orchestration:
    answer: str
    workers: List[WorkerResult] = field(default_factory=list)


def orchestrate(
    llm: LLM,
    plan_prompt: Callable[[str], str],         # must instruct: reply with a JSON array of subtask strings
    worker_prompt: Callable[[str], str],
    synth_prompt: Callable[[str, Sequence[Tuple[str, str]]], str],
    task: str,
    worker_retries: int = 1,
) -> Orchestration:
    raw_plan = llm(plan_prompt(task))
    try:
        subtasks = json.loads(raw_plan)
    except (json.JSONDecodeError, TypeError) as e:
        raise OrchestrationError(f"plan is not valid JSON: {raw_plan[:120]!r}") from e
    if not isinstance(subtasks, list) or not subtasks or not all(isinstance(s, str) for s in subtasks):
        raise OrchestrationError(f"plan must be a non-empty JSON array of strings: {raw_plan[:120]!r}")

    results: List[WorkerResult] = []
    for sub in subtasks:
        last_err: Optional[str] = None
        done = False
        for attempt in range(1, worker_retries + 2):
            try:
                out = llm(worker_prompt(sub))
                results.append(WorkerResult(subtask=sub, output=out, attempts=attempt))
                done = True
                break
            except LLMError as e:
                last_err = str(e)
        if not done:
            results.append(WorkerResult(subtask=sub, output=None, attempts=worker_retries + 1, error=last_err))

    successes = [(r.subtask, r.output) for r in results if r.output is not None]
    answer = llm(synth_prompt(task, successes))
    return Orchestration(answer=answer, workers=results)
