# tiny-effective-agents

A small, working implementation of every pattern in Anthropic's engineering post ["Building effective agents"](https://www.anthropic.com/engineering/building-effective-agents) (Dec 2024, written by Erik S. and Barry Zhang) — in ~400 lines of stdlib Python, no framework.

**Built with AI coding agents (Claude Code), and I say so up front.** My workflow: the spec ([SPEC.md](SPEC.md)) was written first from the post, the test scenarios ([tests/](tests/)) were written from the spec, and the implementation was written last and judged against them. First-run results, unedited, are in [RESULTS.md](RESULTS.md). I'm Anas — I build automation systems and test them against scenarios the build never saw; my other public sample does the same for three n8n lead workflows against 141 held-out cases, failures published: [n8n-lead-workflows](https://github.com/anasahmds1304/n8n-lead-workflows).

## Why no framework

That's the post's own advice: *start with the simplest solution, use LLM APIs directly, add complexity only when it demonstrably improves outcomes.* So the whole "framework" here is one type: `llm(prompt) -> str`. Every pattern is plain control flow around that callable, which also makes every pattern testable offline with a scripted stand-in — no API key needed to run the tests.

## The patterns, mapped to the post

| Post section | File | What the tiny version enforces | Scenarios |
|---|---|---|---|
| Prompt chaining | [`patterns/chaining.py`](patterns/chaining.py) | programmatic gates between steps; a failing gate stops the chain and names the step | 2 |
| Routing | [`patterns/routing.py`](patterns/routing.py) | classify-then-dispatch; unknown labels take an explicit fallback, raw label kept | 3 |
| Parallelization | [`patterns/parallelization.py`](patterns/parallelization.py) | sectioning + voting; a tie is reported, never silently resolved | 3 |
| Orchestrator-workers | [`patterns/orchestrator.py`](patterns/orchestrator.py) | the plan is model output, so it's gated (JSON array or error); failed workers retried once, then recorded, run continues | 4 |
| Evaluator-optimizer | [`patterns/evaluator.py`](patterns/evaluator.py) | feedback loops back into generation; bounded rounds; off-protocol verdicts raise | 3 |
| Agents | [`patterns/agent.py`](patterns/agent.py) | tool loop on environmental feedback with every exit explicit: `done`, `max_iters`, and a runaway guard for repeated identical calls; tool errors are observations, not crashes | 6 |

Plus the scripted-LLM harness itself (2 scenarios): a prompt the scenario didn't plan for raises instead of returning a default, so tests can't pass by accident.

## Run it

```bash
python -m unittest discover -s tests -v
```

No dependencies. To point any pattern at a live model, pass `anthropic_llm()` from [`patterns/llm.py`](patterns/llm.py) instead of a `ScriptedLLM` (needs `pip install anthropic` + `ANTHROPIC_API_KEY`); nothing else changes.

## Results

First run: **23/23 scenarios passed** — recorded unedited in [RESULTS.md](RESULTS.md). I'd have published the failures too; that's the point of writing the tests before trusting the build (my n8n repo has an open defect published at the top of its results for exactly that reason).

## License

MIT
