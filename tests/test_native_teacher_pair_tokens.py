"""Lossless pair encoding. Fixtures do not establish actual model readiness."""
import unittest
from runtime.qwen_distillation import (native_pair_tokens, DistillationError, validate_examples,
    is_teacher_derived, digest, FORMAT_SCHEMA, MODEL, PUBLIC_PAIR_SOURCES, PUBLIC_TEACHER_PROVENANCE, encode_example)
from runtime.training_job import require_teacher_derived_rows
import hashlib


class ReversibleTokenizer:
    def convert_tokens_to_ids(self, text):
        return {"<|im_start|>": 0x110000, "<|im_end|>": 0x110001}[text]

    def convert_ids_to_tokens(self, token):
        return {0x110000: "<|im_start|>", 0x110001: "<|im_end|>"}[token]

    def __call__(self, text, *, add_special_tokens):
        assert not add_special_tokens
        return {"input_ids": [ord(c) for c in text]}

    def decode(self, ids, *, skip_special_tokens, clean_up_tokenization_spaces):
        assert not skip_special_tokens and not clean_up_tokenization_spaces
        return "".join(chr(i) for i in ids)


class NativePairTests(unittest.TestCase):
    def setUp(self):
        self.q = "  問題\r\nコード\n"
        self.a = "\n<think>元の思考</think>\n答え  \n"
        self.messages = [{"role": "user", "content": self.q},
                         {"role": "assistant", "content": self.a}]

    def test_exact_content_and_answer_mask(self):
        t = ReversibleTokenizer()
        ids, labels = native_pair_tokens(t, self.messages, 1000)
        start, eos = t.convert_tokens_to_ids("<|im_start|>"), t.convert_tokens_to_ids("<|im_end|>")
        prefix = [start] + list(map(ord, "user\n" + self.q)) + [eos, ord("\n"), start] + list(map(ord, "assistant\n"))
        answer = list(map(ord, self.a)) + [eos]
        self.assertEqual(ids, prefix + answer + [ord("\n")])
        self.assertEqual(labels, [-100] * len(prefix) + answer + [-100])
        self.assertEqual(self.messages[1]["content"], self.a)

    def test_existing_formal_trainer_routes_native_pair(self):
        repo, (rev, name) = next(iter(PUBLIC_PAIR_SOURCES.items()))
        t = ReversibleTokenizer()
        t.chat_template = "fixture"
        row = dict(schema=FORMAT_SCHEMA, provenance=PUBLIC_TEACHER_PROVENANCE,
                   native_source=dict(repo=repo, revision=rev, file=name, split="train",
                       file_sha256="1"*64, source_row_sha256="2"*64, row_index=0),
                   teacher_model="deepseek-v4-original", student_model=MODEL,
                   case_id="native-1", scenario_group="native-1", source_asset_id="original-1",
                   dataset_version="native-v1", dataset_split="sft", record_kind="NATIVE_TEACHER_PAIR",
                   rights_decision_ref="fixture", source_sha256="3"*64, verifier_digest="4"*64,
                   base_revision="a"*40, tokenizer_sha256="5"*64, purpose="G3",
                   template_sha256=hashlib.sha256(t.chat_template.encode()).hexdigest(),
                   messages=self.messages, assistant_targets=[1],
                   prompt_digest=digest(self.messages[:1]), output_digest=digest(self.messages[1:]))
        row["example_digest"] = digest(row)
        self.assertTrue(is_teacher_derived(row))
        require_teacher_derived_rows([row])
        normalized = validate_examples([row])[0]
        self.assertEqual(normalized[2], self.messages)
        self.assertEqual(encode_example(t, normalized, 1000, "a"*40, {"tokenizer.json":"5"*64})[2:],
                         native_pair_tokens(t, self.messages, 1000))
        bad = {**row, "teacher_model":"unrelated-model"}
        self.assertFalse(is_teacher_derived(bad))
        with self.assertRaises(DistillationError):
            validate_examples([bad])

    def test_overlong_is_not_truncated(self):
        with self.assertRaisesRegex(DistillationError, "SEQUENCE_BUDGET_EXCEEDED"):
            native_pair_tokens(ReversibleTokenizer(), self.messages, 10)

    def test_lossy_tokenizer_is_rejected(self):
        class Lossy(ReversibleTokenizer):
            def decode(self, ids, **kwargs):
                return super().decode(ids, **kwargs).strip()
        with self.assertRaisesRegex(DistillationError, "TOKEN_ROUNDTRIP"):
            native_pair_tokens(Lossy(), self.messages, 1000)


if __name__ == "__main__":
    unittest.main()
