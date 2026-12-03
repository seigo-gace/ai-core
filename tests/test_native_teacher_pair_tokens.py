"""Lossless pair encoding. Fixtures do not establish actual model readiness."""
import unittest
from runtime.qwen_distillation import native_pair_tokens, DistillationError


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
