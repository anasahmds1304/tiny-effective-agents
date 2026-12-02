"""Held-out scenarios, written from SPEC.md before the implementation was run.

Each test asserts on visible behavior (flags, routes, stop reasons, recorded
calls) — never on implementation internals. Run: python -m unittest discover -s tests
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from patterns import (  # noqa: E402
    LLMError, ScriptedLLM,
    Step, run_chain,
    route,
    sectioned, vote,
    OrchestrationError, orchestrate,
    ProtocolError, refine,
    run_agent,
)


# ---------------------------------------------------------------- P0 scripted llm
class ScriptedLLMScenarios(unittest.TestCase):
    def test_unplanned_prompt_raises(self):
        llm = ScriptedLLM(rules=[("hello", "hi")])
        with self.assertRaises(LLMError):
            llm("completely different prompt")

    def test_rules_match_in_order_and_calls_recorded(self):
        llm = ScriptedLLM(rules=[("summarize", "first"), ("summ", "second")])
        self.assertEqual(llm("please summarize this"), "first")
        self.assertEqual(len(llm.calls), 1)


# ---------------------------------------------------------------- P1 chaining
class ChainingScenarios(unittest.TestCase):
    def steps(self):
        return [
            Step("outline", lambda t: f"OUTLINE: {t}",
                 gate=lambda out: "- " in out),
            Step("draft", lambda t: f"DRAFT from: {t}"),
        ]

    def test_happy_chain_carries_output_forward(self):
        llm = ScriptedLLM(rules=[
            ("OUTLINE:", "- point one\n- point two"),
            ("DRAFT from:", lambda p: "final text built on " + p[11:25]),
        ])
        res = run_chain(llm, self.steps(), "write about retries")
        self.assertTrue(res.ok)
        self.assertIsNone(res.failed_step)
        self.assertIn("outline", res.outputs)
        self.assertIn("draft", res.outputs)
        self.assertTrue(res.output.startswith("final text"))

    def test_failing_gate_stops_chain_and_names_step(self):
        llm = ScriptedLLM(rules=[
            ("OUTLINE:", "no bullets here"),          # gate requires "- "
            ("DRAFT from:", "should never be reached"),
        ])
        res = run_chain(llm, self.steps(), "write about retries")
        self.assertFalse(res.ok)
        self.assertEqual(res.failed_step, "outline")
        # the second step must NOT have run
        self.assertEqual(len(llm.calls), 1)
        self.assertNotIn("draft", res.outputs)


# ---------------------------------------------------------------- P2 routing
class RoutingScenarios(unittest.TestCase):
    def setup_routes(self):
        return {
            "refund": lambda llm, t: "refund handled",
            "technical": lambda llm, t: "tech handled",
            "general": lambda llm, t: "general handled",
        }

    def test_known_label_routes_to_handler(self):
        llm = ScriptedLLM(rules=[("classify", "  Refund \n")])
        res = route(llm, lambda t: f"classify: {t}", self.setup_routes(), "general", "I want my money back")
        self.assertEqual(res.route, "refund")
        self.assertEqual(res.output, "refund handled")

    def test_unknown_label_takes_fallback_and_reports_raw(self):
        llm = ScriptedLLM(rules=[("classify", "gibberish-label")])
        res = route(llm, lambda t: f"classify: {t}", self.setup_routes(), "general", "??")
        self.assertEqual(res.route, "general")
        self.assertEqual(res.raw_label, "gibberish-label")

    def test_missing_fallback_handler_is_hard_error(self):
        llm = ScriptedLLM(rules=[("classify", "gibberish-label")])
        with self.assertRaises(ValueError):
            route(llm, lambda t: f"classify: {t}", self.setup_routes(), "nonexistent", "??")


# ---------------------------------------------------------------- P3 parallelization
class ParallelizationScenarios(unittest.TestCase):
    def test_sectioning_combines_in_input_order(self):
        llm = ScriptedLLM(rules=[("CHECK:", lambda p: "ok:" + p.split("CHECK:")[1].strip())])
        out = sectioned(llm, lambda s: f"CHECK: {s}", ["a", "b", "c"], combine="|".join)
        self.assertEqual(out, "ok:a|ok:b|ok:c")
        self.assertEqual(len(llm.calls), 3)

    def test_vote_majority_wins_after_normalization(self):
        answers = iter([" YES ", "yes", "NO"])
        llm = ScriptedLLM(rules=[("vote", lambda p: next(answers))])
        res = vote(llm, ["vote 1", "vote 2", "vote 3"])
        self.assertFalse(res.tie)
        self.assertEqual(res.winner, "yes")

    def test_vote_tie_reports_no_winner(self):
        answers = iter(["yes", "no"])
        llm = ScriptedLLM(rules=[("vote", lambda p: next(answers))])
        res = vote(llm, ["vote 1", "vote 2"])
        self.assertTrue(res.tie)
        self.assertIsNone(res.winner)
        self.assertEqual(res.votes, ["yes", "no"])


# ---------------------------------------------------------------- P4 orchestrator
class OrchestratorScenarios(unittest.TestCase):
    PLAN = 'PLAN for'

    def prompts(self):
        return (
            lambda task: f"{self.PLAN}: {task}",
            lambda sub: f"WORK: {sub}",
            lambda task, pairs: f"SYNTH: {len(pairs)} results for {task}",
        )

    def test_plan_executed_and_synthesized(self):
        plan_p, work_p, synth_p = self.prompts()
        llm = ScriptedLLM(rules=[
            (self.PLAN, '["find sources", "write summary"]'),
            ("WORK:", lambda p: "done " + p[6:]),
            ("SYNTH:", "combined answer"),
        ])
        res = orchestrate(llm, plan_p, work_p, synth_p, "research retries")
        self.assertEqual(res.answer, "combined answer")
        self.assertEqual([w.subtask for w in res.workers], ["find sources", "write summary"])
        self.assertTrue(all(w.output for w in res.workers))

    def test_non_json_plan_raises(self):
        plan_p, work_p, synth_p = self.prompts()
        llm = ScriptedLLM(rules=[(self.PLAN, "I think we should split this into...")])
        with self.assertRaises(OrchestrationError):
            orchestrate(llm, plan_p, work_p, synth_p, "task")

    def test_empty_plan_raises(self):
        plan_p, work_p, synth_p = self.prompts()
        llm = ScriptedLLM(rules=[(self.PLAN, "[]")])
        with self.assertRaises(OrchestrationError):
            orchestrate(llm, plan_p, work_p, synth_p, "task")

    def test_worker_failure_retried_then_recorded_and_run_continues(self):
        plan_p, work_p, synth_p = self.prompts()
        # "bad" subtask matches no WORK rule -> LLMError both attempts.
        llm = ScriptedLLM(rules=[
            (self.PLAN, '["good", "bad"]'),
            ("WORK: good", "good done"),
            ("SYNTH:", lambda p: p),  # echo so we can check only successes passed in
        ])
        res = orchestrate(llm, plan_p, lambda s: f"WORK: {s}", synth_p, "task")
        bad = next(w for w in res.workers if w.subtask == "bad")
        good = next(w for w in res.workers if w.subtask == "good")
        self.assertIsNone(bad.output)
        self.assertEqual(bad.attempts, 2)          # one retry per spec
        self.assertIsNotNone(bad.error)
        self.assertEqual(good.output, "good done")
        self.assertIn("1 results", res.answer)     # synthesizer saw only the success


# ---------------------------------------------------------------- P5 evaluator-optimizer
class EvaluatorScenarios(unittest.TestCase):
    def prompts(self):
        return (
            lambda task, fb: f"GEN ({task}) feedback={fb}",
            lambda task, cand: f"EVAL ({task}): {cand}",
        )

    def test_feedback_reaches_next_generation_and_loop_accepts(self):
        gen_p, eval_p = self.prompts()
        verdicts = iter(["FAIL: too long", "PASS"])
        llm = ScriptedLLM(rules=[
            ("GEN", lambda p: "candidate with feedback=" + p.split("feedback=")[1]),
            ("EVAL", lambda p: next(verdicts)),
        ])
        res = refine(llm, gen_p, eval_p, "write tagline", max_rounds=3)
        self.assertTrue(res.accepted)
        self.assertEqual(res.rounds, 2)
        # round 2's generation prompt must carry round 1's feedback
        self.assertIn("too long", res.output)
        self.assertEqual(len(res.transcript), 2)

    def test_loop_is_bounded_when_evaluator_never_passes(self):
        gen_p, eval_p = self.prompts()
        llm = ScriptedLLM(rules=[("GEN", "candidate"), ("EVAL", "FAIL: still wrong")])
        res = refine(llm, gen_p, eval_p, "task", max_rounds=3)
        self.assertFalse(res.accepted)
        self.assertEqual(res.rounds, 3)
        self.assertEqual(len(res.transcript), 3)

    def test_offprotocol_evaluator_raises(self):
        gen_p, eval_p = self.prompts()
        llm = ScriptedLLM(rules=[("GEN", "candidate"), ("EVAL", "hmm, not sure")])
        with self.assertRaises(ProtocolError):
            refine(llm, gen_p, eval_p, "task", max_rounds=2)


# ---------------------------------------------------------------- P6 agent loop
def build_prompt(task, steps):
    last = steps[-1].observation if steps else None
    return f"TASK: {task}\nLAST_OBS: {last}"


class AgentScenarios(unittest.TestCase):
    def test_tool_result_feeds_back_then_done(self):
        replies = iter([
            'TOOL lookup {"key": "rate"}',
            "DONE the rate is 42",
        ])
        llm = ScriptedLLM(rules=[("TASK:", lambda p: next(replies))])
        res = run_agent(llm, {"lookup": lambda key: f"{key}=42"}, build_prompt, "find rate", max_iters=5)
        self.assertEqual(res.stopped_reason, "done")
        self.assertEqual(res.answer, "the rate is 42")
        self.assertEqual(res.steps[0].observation, "rate=42")
        # second prompt must contain the first observation (environmental feedback)
        self.assertIn("rate=42", llm.calls[1])

    def test_tool_exception_becomes_error_observation_not_crash(self):
        def boom(**kw):
            raise RuntimeError("db unreachable")
        replies = iter(['TOOL boom {}', "DONE gave up"])
        llm = ScriptedLLM(rules=[("TASK:", lambda p: next(replies))])
        res = run_agent(llm, {"boom": boom}, build_prompt, "t", max_iters=5)
        self.assertEqual(res.stopped_reason, "done")
        self.assertIn("ERROR: db unreachable", res.steps[0].observation)

    def test_unknown_tool_feeds_back_available_tools(self):
        replies = iter(['TOOL nope {}', "DONE ok"])
        llm = ScriptedLLM(rules=[("TASK:", lambda p: next(replies))])
        res = run_agent(llm, {"real_tool": lambda: "x"}, build_prompt, "t", max_iters=5)
        self.assertIn("unknown tool", res.steps[0].observation)
        self.assertIn("real_tool", res.steps[0].observation)

    def test_max_iters_stops_runaway(self):
        llm = ScriptedLLM(rules=[("TASK:", "not a valid action at all")])
        res = run_agent(llm, {}, build_prompt, "t", max_iters=3)
        self.assertEqual(res.stopped_reason, "max_iters")
        self.assertIsNone(res.answer)
        self.assertEqual(len(res.steps), 3)

    def test_same_call_three_times_stops_as_looping(self):
        llm = ScriptedLLM(rules=[("TASK:", 'TOOL lookup {"key": "rate"}')])
        res = run_agent(llm, {"lookup": lambda key: "rate=42"}, build_prompt, "t", max_iters=10)
        self.assertEqual(res.stopped_reason, "looping")
        self.assertLess(len(res.steps), 10)

    def test_malformed_json_args_get_format_reminder(self):
        replies = iter(['TOOL lookup {bad json', "DONE ok"])
        llm = ScriptedLLM(rules=[("TASK:", lambda p: next(replies))])
        res = run_agent(llm, {"lookup": lambda **kw: "x"}, build_prompt, "t", max_iters=5)
        self.assertIn("could not parse", res.steps[0].observation)
        self.assertEqual(res.stopped_reason, "done")


if __name__ == "__main__":
    unittest.main()
