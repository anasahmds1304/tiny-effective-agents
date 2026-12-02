# Scenario results

Process: SPEC.md written first (from the post), tests written from the spec, implementation written last, then this run. Nothing below is edited after the fact — if a scenario had failed, the failure would be published here, as in [n8n-lead-workflows](https://github.com/anasahmds1304/n8n-lead-workflows), which has an open defect published at the top of its results.

## First run — 2026-12-02, Python 3.13, Windows 11

```
Ran 23 tests in 0.001s

OK
```

**23 passed, 0 failed.**

| Area | Scenarios | Result |
|---|---|---|
| Scripted-LLM harness | 2 | pass |
| Prompt chaining | 2 | pass |
| Routing | 3 | pass |
| Parallelization (sectioning + voting) | 3 | pass |
| Orchestrator-workers | 4 | pass |
| Evaluator-optimizer | 3 | pass |
| Agent loop (done / max_iters / looping / tool errors) | 6 | pass |

Honest note: a clean first run is less interesting than a failure would have been. The scenarios that earn their keep here are the unhappy paths — the non-JSON orchestrator plan, the evaluator that never passes, the agent that repeats the same tool call forever — because those are the ones that silently burn money in production loops.
