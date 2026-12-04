import json
import unittest

from runtime.decision_data import explicit_decision
from runtime.decision_evaluation import evaluate, benchmark
from runtime.qwen_distillation import digest


def pair(query, answer):
    return [{"role": "user", "content": json.dumps(query, ensure_ascii=False)},
            {"role": "assistant", "content": json.dumps(answer, ensure_ascii=False)}]


def query():
    return {"kind": "choice", "state": "変更しない原文", "question": "Choose",
            "options": ["実装", "検証"]}


class DecisionDataTests(unittest.TestCase):
    def test_explicit_soft_and_literal(self):
        q = query()
        messages = pair(q, {"target": [.1, .9]})
        before = digest(messages)
        self.assertEqual(explicit_decision(messages)["target"], [.1, .9])
        self.assertEqual(digest(messages), before)
        self.assertEqual(explicit_decision(pair(q, {"answer": "検証"}))["target"], [0, 1])

    def test_untyped_and_extra_context_not_guessed(self):
        q = query()
        messages = pair(q, {"answer": "検証"})
        messages[1]["content"] = "おそらく検証です"
        self.assertIsNone(explicit_decision(messages))
        self.assertIsNone(explicit_decision([{"role":"system","content":"context"}, *pair(q, {"answer":"検証"})]))

    def test_invalid_literal_and_duplicate_key(self):
        q = query()
        with self.assertRaisesRegex(ValueError, "EXPLICIT_ANSWER"):
            explicit_decision(pair(q, {"answer": "A"}))
        messages = pair(q, {"answer": "検証"})
        messages[1]["content"] = '{"answer":"検証","answer":"実装"}'
        self.assertIsNone(explicit_decision(messages))


class DecisionEvalTests(unittest.TestCase):
    def case(self, cid, family, gold, critical=False):
        return {"case_id": cid, "family": family,
                "row": {**query(), "target":[1.,0.]}, "gold_index": gold, "critical":critical}

    def test_teacher_agreement_is_not_gold_accuracy(self):
        cases = [self.case("1","eval-a",1,True), self.case("2","eval-b",0)]
        out = evaluate(cases=cases, predictions=[[.9,.1],[.5,.5]],
                       confidence_threshold=.8, training_families=["train"],
                       expected_cases_digest=digest(cases))
        self.assertEqual(out["teacher_agreement_rate"], .5)
        self.assertEqual(out["gold_accuracy"], 0.)
        self.assertEqual(out["critical_errors"], 1)
        self.assertEqual(out["coverage"], .5)

    def test_reject_family_leak_and_invalid_prediction(self):
        cases = [self.case("1","train",1)]
        for families, preds in [(["train"],[[.2,.8]]),([],[[.2,.2]])]:
            with self.assertRaises(ValueError):
                evaluate(cases=cases, predictions=preds, confidence_threshold=.8,
                         training_families=families, expected_cases_digest=digest(cases))

    def test_benchmark_reports_batch_latency_and_wall_throughput(self):
        clock = iter([0., 1., 1.2, 2., 2.4, 3.]).__next__
        out = benchmark(predict=lambda rows: [[.2,.8] for _ in rows],
                        batches=[[query()],[query(),query()]], fence=lambda:None, clock=clock)
        self.assertAlmostEqual(out["request_p95_ms"], 400.)
        self.assertAlmostEqual(out["decisions_per_second"], 1.)
        self.assertEqual(len(out["predictions"]), 3)

    def test_benchmark_includes_completion_fence(self):
        ticks = [0.]
        def clock():
            return ticks[0]
        def fence():
            ticks[0] += 0.2
        def predict(rows):
            ticks[0] += 0.1
            return [[.2,.8] for _ in rows]
        out = benchmark(predict=predict, batches=[[query()]], fence=fence, clock=clock)
        self.assertAlmostEqual(out["request_p50_ms"], 300.)
        self.assertAlmostEqual(out["wall_seconds"], .5)


if __name__ == "__main__":
    unittest.main()
