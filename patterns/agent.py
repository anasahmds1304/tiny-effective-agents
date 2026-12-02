"""The agent loop: an LLM using tools based on environmental feedback, in a
loop, with explicit stopping conditions.

Post section: "Agents". The post describes agents as "typically just LLMs
using tools based on environmental feedback in a loop" with stopping
conditions such as a maximum number of iterations — this file is that
sentence, written out.

Action protocol (the caller's prompt must teach it):
    TOOL <name> <json-args>     e.g.  TOOL search {"query": "n8n retries"}
    DONE <final answer>
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

from .llm import LLM

Tool = Callable[..., str]


@dataclass
class AgentStep:
    action: str                 # the model's raw reply
    observation: Optional[str]  # what the environment fed back (None for DONE)


@dataclass
class AgentResult:
    answer: Optional[str]       # None unless stopped_reason == "done"
    stopped_reason: str         # "done" | "max_iters" | "looping"
    steps: List[AgentStep] = field(default_factory=list)


def run_agent(
    llm: LLM,
    tools: Dict[str, Tool],
    build_prompt: Callable[[str, List[AgentStep]], str],  # (task, history) -> next prompt
    task: str,
    max_iters: int = 8,
) -> AgentResult:
    """Run the loop. Every path out of it is explicit:

    - the model says DONE                      -> "done"
    - `max_iters` model calls happen           -> "max_iters"
    - the same tool+args three times in a row  -> "looping" (runaway guard)

    Tool exceptions and unknown tool names become ERROR observations fed back
    to the model; they never crash the loop.
    """
    steps: List[AgentStep] = []
    repeat_key: Optional[str] = None
    repeat_count = 0

    for _ in range(max_iters):
        action = llm(build_prompt(task, steps)).strip()

        if action.startswith("DONE"):
            steps.append(AgentStep(action=action, observation=None))
            return AgentResult(answer=action[4:].strip(), stopped_reason="done", steps=steps)

        if action.startswith("TOOL "):
            try:
                name, _, arg_str = action[5:].partition(" ")
                args = json.loads(arg_str) if arg_str.strip() else {}
                if not isinstance(args, dict):
                    raise ValueError("args must be a JSON object")
            except (ValueError, json.JSONDecodeError):
                steps.append(AgentStep(action=action,
                                       observation="ERROR: could not parse action. "
                                                   'Use: TOOL <name> {"arg": "value"} or DONE <answer>'))
                continue

            key = f"{name}:{json.dumps(args, sort_keys=True)}"
            repeat_count = repeat_count + 1 if key == repeat_key else 1
            repeat_key = key
            if repeat_count >= 3:
                steps.append(AgentStep(action=action, observation="STOPPED: same call repeated 3x"))
                return AgentResult(answer=None, stopped_reason="looping", steps=steps)

            if name not in tools:
                obs = f"ERROR: unknown tool {name!r}. Available: {sorted(tools)}"
            else:
                try:
                    obs = tools[name](**args)
                except Exception as e:  # noqa: BLE001 - any tool failure is feedback, not a crash
                    obs = f"ERROR: {e}"
            steps.append(AgentStep(action=action, observation=obs))
            continue

        steps.append(AgentStep(action=action,
                               observation="ERROR: reply must start with TOOL or DONE. "
                                           'Use: TOOL <name> {"arg": "value"} or DONE <answer>'))

    return AgentResult(answer=None, stopped_reason="max_iters", steps=steps)
