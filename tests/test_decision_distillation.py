import unittest
from types import SimpleNamespace

import torch

from runtime.decision_distillation import (
    DecisionHead, cpu_optimizer, predict_cpu, prepare_batch, train_cpu_step, validate_row,
)


class Tokenizer:
    pad_token_id = 0

    def encode(self, text, add_special_tokens=False):
        return [1 + ord(c) % 31 for c in text]


class Body(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = torch.nn.Embedding(32, 8)

    def forward(self, input_ids):
        return SimpleNamespace(last_hidden_state=self.emb(input_ids))


def row(kind="choice"):
    return {"kind": kind, "state": "原文そのまま", "question": "Choose",
            "options": ["A option", "B option"], "target": [0., 1.]}


class DecisionCPU(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.body, self.head, self.tok = Body(), DecisionHead(torch.zeros(24, 8)), Tokenizer()
        self.optimizer = cpu_optimizer(self.body, self.head, lora_lr=.001, head_lr=.001)

    def test_real_optimizer_reduces_loss_and_changes_head(self):
        before = self.head.weight.detach().clone()
        p0 = predict_cpu(self.body, self.head, self.tok, [row()])[0][1]
        for _ in range(12):
            m = train_cpu_step(self.body, self.head, self.tok, [row()], self.optimizer,
                               assert_current=lambda: None)
        p1 = predict_cpu(self.body, self.head, self.tok, [row()])[0][1]
        self.assertGreater(p1, p0)
        self.assertFalse(torch.equal(before, self.head.weight))
        self.assertEqual(m["examples"], 1)

    def test_reject_overlong_original_without_truncation(self):
        with self.assertRaisesRegex(ValueError, "FULL_CONTEXT"):
            prepare_batch(self.tok, [row()], max_length=8, max_batch_tokens=2048, training=True)

    def test_reject_batch_budget(self):
        with self.assertRaisesRegex(ValueError, "RESOURCE_LIMIT"):
            prepare_batch(self.tok, [row(), row()], max_length=2048,
                          max_batch_tokens=100, training=True)

    def test_reject_invalid_teacher_labels(self):
        for target in ([0, 0], [-1, 2], [True, False], [float("nan"), 1], [1]):
            with self.subTest(target=target):
                with self.assertRaisesRegex(ValueError, "TARGET_INVALID"):
                    validate_row({**row(), "target": target}, training=True)

    def test_owner_denial_does_not_update(self):
        before = self.head.weight.detach().clone()
        calls = []
        def check():
            calls.append(1)
            if len(calls) == 2:
                raise RuntimeError("owner revoked")
        with self.assertRaisesRegex(RuntimeError, "owner revoked"):
            train_cpu_step(self.body, self.head, self.tok, [row()], self.optimizer,
                           assert_current=check)
        self.assertTrue(torch.equal(before, self.head.weight))

    def test_types_and_probability_order(self):
        rows = [row(), {**row("noul"), "options": ["false", "true"]},
                {**row("score"), "options": list("012345")}]
        prob = predict_cpu(self.body, self.head, self.tok, rows)
        self.assertEqual([len(p) for p in prob], [2, 2, 6])
        for p in prob:
            self.assertAlmostEqual(sum(p), 1., places=6)


if __name__ == "__main__":
    unittest.main()
