"""Tiny, stdlib-only implementations of the patterns in Anthropic's
"Building effective agents" (Dec 2024). See SPEC.md for the contracts."""

from .llm import LLM, LLMError, ScriptedLLM, anthropic_llm
from .chaining import Step, ChainResult, run_chain
from .routing import RouteResult, route
from .parallelization import VoteResult, sectioned, vote
from .orchestrator import Orchestration, OrchestrationError, WorkerResult, orchestrate
from .evaluator import ProtocolError, RefineResult, refine
from .agent import AgentResult, AgentStep, run_agent

__all__ = [
    "LLM", "LLMError", "ScriptedLLM", "anthropic_llm",
    "Step", "ChainResult", "run_chain",
    "RouteResult", "route",
    "VoteResult", "sectioned", "vote",
    "Orchestration", "OrchestrationError", "WorkerResult", "orchestrate",
    "ProtocolError", "RefineResult", "refine",
    "AgentResult", "AgentStep", "run_agent",
]
