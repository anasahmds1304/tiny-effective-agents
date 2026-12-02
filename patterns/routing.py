"""Routing: classify an input, then dispatch it to a specialized handler.

Post section: "Workflow: Routing".
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict

from .llm import LLM

Handler = Callable[[LLM, str], str]


@dataclass
class RouteResult:
    route: str       # the route actually taken (may be the fallback)
    raw_label: str   # what the classifier actually said, before normalization
    output: str


def route(
    llm: LLM,
    classify_prompt: Callable[[str], str],
    routes: Dict[str, Handler],
    fallback: str,
    text: str,
) -> RouteResult:
    """One classification call, then one handler.

    The classifier's label is normalized (strip + lowercase). An unknown label
    goes to `fallback`. A missing fallback handler is a configuration error and
    raises, rather than silently dropping the input.
    """
    raw = llm(classify_prompt(text))
    label = raw.strip().lower()
    chosen = label if label in routes else fallback
    if chosen not in routes:
        raise ValueError(f"no handler for route {chosen!r} (classifier said {raw!r})")
    output = routes[chosen](llm, text)
    return RouteResult(route=chosen, raw_label=raw, output=output)
