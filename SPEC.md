# Spec — tiny implementations of the "Building effective agents" patterns

Source post: https://www.anthropic.com/engineering/building-effective-agents (Anthropic engineering, Dec 19 2024, written by Erik S. and Barry Zhang).

This spec was written first, from the post. The tests in `tests/` are written from this spec. The implementation in `patterns/` is written last and judged against the tests. Failures found on the first run are recorded in `RESULTS.md` and left visible.

Design rule taken from the post itself: use the model directly, no framework. Every pattern below is plain-Python control flow around one callable, `llm(prompt) -> str`. Stdlib only.

## P0 — LLM interface (`patterns/llm.py`)
- An LLM is any callable `(str) -> str`.
- `ScriptedLLM(rules)` is the offline stand-in for tests: ordered `(substring, response)` rules; first rule whose substring appears in the prompt wins; `response` may be a callable of the prompt. Every call is recorded in `.calls`.
- A prompt that matches no rule raises `LLMError` — tests must not silently pass on prompts the scenario never planned for.

## P1 — Prompt chaining (`patterns/chaining.py`)
- `run_chain(llm, steps, text)` runs `Step`s in order; each step builds its prompt from the previous output.
- A step may carry a programmatic `gate(output) -> bool`. A failing gate stops the chain immediately.
- Result reports: `ok`, final `output`, `failed_step` (name or None), and every intermediate output by step name. The caller must be able to see exactly where a chain died.

## P2 — Routing (`patterns/routing.py`)
- `route(llm, classify_prompt, routes, fallback, text)`: one classification call, then dispatch to the matching handler.
- The raw label is normalized (strip + lowercase) before lookup.
- An unrecognized label dispatches to the `fallback` route; the result records both the raw label and the route actually taken. A missing fallback handler is a hard error, not a silent skip.

## P3 — Parallelization (`patterns/parallelization.py`)
- Sectioning: `sectioned(llm, make_prompt, sections, combine)` — one call per section, outputs combined by `combine` in input order.
- Voting: `vote(llm, prompts, normalize)` — one call per prompt variant; majority answer wins after normalization.
- A tie has no silent winner: the result carries `tie=True` and `winner=None`. Deciding what to do with a tie belongs to the caller.

## P4 — Orchestrator-workers (`patterns/orchestrator.py`)
- The orchestrator LLM is asked to plan: its reply must be a JSON array of subtask strings. A non-JSON or empty plan raises `OrchestrationError` (a gate, not a guess).
- Each subtask goes to a worker call. A worker `LLMError` is retried once; a second failure records the subtask as failed (`output=None`, error kept) and the run continues.
- The synthesizer call receives only the successful results. The final result carries the combined answer plus the full per-subtask record (output or error, attempts used).

## P5 — Evaluator-optimizer (`patterns/evaluator.py`)
- `refine(llm, generate_prompt, evaluate_prompt, task, max_rounds)`: generate, evaluate, feed the evaluator's feedback into the next generation.
- The evaluator's reply must start with `PASS` or `FAIL:` — anything else raises `ProtocolError`.
- The loop ends on PASS or when `max_rounds` is hit; it can never run unbounded. The result reports acceptance, rounds used, the last candidate, and the full transcript of (candidate, verdict) pairs.

## P6 — Agent loop (`patterns/agent.py`)
- `run_agent(llm, tools, task, max_iters)`: the model acts in a loop on environmental feedback, per the post ("LLMs using tools based on environmental feedback in a loop").
- Textual action protocol (documented in the prompt the caller writes): a reply is either `TOOL <name> <json-args>` or `DONE <answer>`.
- Tool results are fed back as the next observation. A tool that raises feeds back `ERROR: <message>` instead of crashing the loop. An unknown tool name feeds back an error listing the tools that do exist.
- Stop conditions, all mandatory: `DONE` (stopped_reason="done"), iteration cap (stopped_reason="max_iters"), and a runaway guard — the same tool called with the same args 3 times consecutively stops the loop (stopped_reason="looping").
- A malformed action line feeds back a format reminder and counts toward `max_iters`.
- The result carries the answer (or None), stopped_reason, and the full step history.

## Held-out scenario rules
- Tests assert on behavior visible in results (ok flags, routes taken, stop reasons, recorded calls), never on implementation internals.
- Every stop condition and failure path above must have at least one scenario.
