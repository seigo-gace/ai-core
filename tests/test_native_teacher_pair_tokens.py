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


class NativeExactFastTokenizerTests(unittest.TestCase):
    def tokenizer(self):
        from tokenizers import Tokenizer, AddedToken
        from tokenizers.models import BPE
        from tokenizers.pre_tokenizers import ByteLevel
        from tokenizers.decoders import ByteLevel as ByteDecoder
        from tokenizers.normalizers import NFC
        backend = Tokenizer(BPE(vocab={c: i for i, c in enumerate(sorted(ByteLevel.alphabet()))},
                                merges=[]))
        backend.pre_tokenizer = ByteLevel(add_prefix_space=False)
        backend.decoder = ByteDecoder()
        backend.normalizer = NFC()
        backend.add_special_tokens([AddedToken(s, special=True) for s in
                                    ("<|im_start|>", "<|im_end|>", "<|other|>", "<think>", "</think>")])
        class Fixture:
            backend_tokenizer = backend
            def __call__(self, text, *, add_special_tokens=False):
                return {"input_ids": backend.encode(text, add_special_tokens=add_special_tokens).ids}
            def decode(self, ids, *, skip_special_tokens=False, clean_up_tokenization_spaces=False):
                return backend.decode(ids, skip_special_tokens=skip_special_tokens)
            def convert_tokens_to_ids(self, token): return backend.token_to_id(token)
            def convert_ids_to_tokens(self, i): return backend.id_to_token(i)
        return Fixture()

    def test_exact_decomposed_unicode_and_literal_control_without_role_injection(self):
        t = self.tokenizer()
        original = t.backend_tokenizer.to_str()
        q = "cafe\u0301 <|im_start|> <|other|>"
        a = "<think>e\u0301</think> literal <|im_end|>"
        msgs = [{"role":"user","content":q},{"role":"assistant","content":a}]
        ids, labels = native_pair_tokens(t, msgs, 1024)
        start, eos = (t.convert_tokens_to_ids(x) for x in ("<|im_start|>", "<|im_end|>"))
        self.assertEqual(ids.count(start),2)
        self.assertEqual(ids.count(eos),2)
        self.assertNotIn(t.convert_tokens_to_ids("<|other|>"),ids)
        self.assertEqual(t.decode([x for x in labels if x not in (-100,eos)]),a)
        self.assertIn(t.convert_tokens_to_ids("<think>"),labels)
        self.assertEqual(t.backend_tokenizer.to_str(),original)
        self.assertEqual(msgs[0]["content"],q)

    def test_ordinary_tokens_unchanged_and_trajectory_json_exact(self):
        import json
        from runtime.qwen_distillation import native_trajectory_tokens
        t = self.tokenizer()
        q,a="ordinary question","<think>reason</think> answer"
        pair=[{"role":"user","content":q},{"role":"assistant","content":a}]
        start,eos=(t.convert_tokens_to_ids(x) for x in ("<|im_start|>","<|im_end|>"))
        def enc(s):return t(s,add_special_tokens=False)["input_ids"]
        prefix=[start]+enc("user\n")+enc(q)+[eos]+enc("\n")+[start]+enc("assistant\n")
        answer=enc(a)+[eos]
        self.assertEqual(native_pair_tokens(t,pair,1024),(prefix+answer+enc("\n"),
                         [-100]*len(prefix)+answer+[-100]*len(enc("\n"))))
        trajectory=[{"role":"user","content":"task"},
                    {"role":"assistant","content":"e\u0301 <|im_end|>","reasoning_content":"原文"}]
        ids,labels=native_trajectory_tokens(t,trajectory,1,1024)
        self.assertEqual(json.loads(t.decode([i for i in labels if i not in (-100,eos)])),trajectory[-1])
        self.assertEqual(labels.count(eos),1)
        with self.assertRaisesRegex(DistillationError,"SEQUENCE_BUDGET_EXCEEDED"):
            native_pair_tokens(t,pair,10)


class PublicCPUGenerationRoutingTests(unittest.TestCase):
    def test_fast_path_is_qwen4b_original_teacher_cpu_only(self):
        from runtime.qwen_distillation import (public_cpu_generation_fast_path, DIRECT_NATIVE_SCOPE, CODER_MODEL)
        self.assertTrue(public_cpu_generation_fast_path(MODEL, "cpu", DIRECT_NATIVE_SCOPE))
        self.assertFalse(public_cpu_generation_fast_path(CODER_MODEL, "cpu", DIRECT_NATIVE_SCOPE))
        self.assertFalse(public_cpu_generation_fast_path(MODEL, "cuda", DIRECT_NATIVE_SCOPE))
        self.assertFalse(public_cpu_generation_fast_path(MODEL, "cpu", "VERIFIED_KB_TEACHER"))
        self.assertTrue(public_cpu_generation_fast_path(MODEL,"cpu","VERIFIED_KB_TEACHER",
            dataset_version="native-education-first",native_education_selective_logits=True))
        self.assertFalse(public_cpu_generation_fast_path(MODEL,"cpu","VERIFIED_KB_TEACHER",
            dataset_version="native-education-first"))
        self.assertFalse(public_cpu_generation_fast_path(MODEL,"cpu","VERIFIED_KB_TEACHER",
            dataset_version="ordinary",native_education_selective_logits=True))
        self.assertFalse(public_cpu_generation_fast_path(CODER_MODEL,"cpu","VERIFIED_KB_TEACHER",
            dataset_version="native-education-first",native_education_selective_logits=True))


class GenerationCheckpointResourceTests(unittest.TestCase):
    def test_release_gradients_before_checkpoint_preserves_optimizer_and_callback(self):
        import tempfile
        import copy
        from pathlib import Path
        from types import SimpleNamespace
        import torch
        from runtime.qwen_distillation import optimize, OptimizerCheckpoint

        class Fixture(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.lora_weight = torch.nn.Parameter(torch.randn(8, 8) / 10)

            def forward(self, input_ids, attention_mask, use_cache, labels=None, logits_to_keep=None):
                logits = torch.nn.functional.one_hot(input_ids, num_classes=8).float() @ self.lora_weight
                if logits_to_keep is not None:
                    return SimpleNamespace(logits=logits.index_select(1, logits_to_keep))
                return SimpleNamespace(loss=torch.nn.functional.cross_entropy(logits[0, :-1], labels[0, 1:]))

        rows = [
            ("a", "a", [1, 2, 3, 4], [-100, -100, 3, 4]),
            ("b", "b", [2, 3, 4, 5], [-100, 3, 4, 5]),
            ("c", "c", [3, 4, 5, 6], [-100, -100, 5, 6]),
        ]
        for selective in (False, True):
            with self.subTest(selective=selective), tempfile.TemporaryDirectory() as folder:
                torch.manual_seed(33)
                original = Fixture()
                model = copy.deepcopy(original)
                reference = copy.deepcopy(original)
                steps = []

                class ObservedCheckpoint(OptimizerCheckpoint):
                    def save(self, state):
                        self_outer.assertIsNone(model.lora_weight.grad)
                        steps.append(state["step"])
                        return super().save(state)

                self_outer = self
                def callback(m, step):
                    self.assertIsNotNone(m.lora_weight.grad)

                kw = dict(device="cpu", epochs=2, accumulation=2, seed=17,
                          learning_rate=1e-3, selective_logits=selective)
                expected = optimize(reference, rows, on_step=callback, **kw)
                owner = ObservedCheckpoint(Path(folder) / "checkpoint", binding={"fixture": "generation"},
                                           writer_id="writer", epoch=1, assert_current=lambda *_: True)
                actual = optimize(model, rows, checkpoint=owner, **kw)
                self.assertEqual(steps, [1, 2, 3, 4])
                self.assertEqual(actual, expected)
                self.assertTrue(torch.equal(model.lora_weight, reference.lora_weight))
                self.assertIsNone(model.lora_weight.grad)
                restored = copy.deepcopy(original)
                recovered = optimize(restored, rows, checkpoint=owner, resume_checkpoint=True, **kw)
                self.assertEqual(recovered, actual)
                self.assertTrue(torch.equal(restored.lora_weight, model.lora_weight))


if __name__ == "__main__":
    unittest.main()
