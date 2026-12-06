import unittest
import tempfile
from pathlib import Path
from unittest.mock import Mock, patch
from types import SimpleNamespace

import torch

from runtime.decision_distillation import (
    DecisionHead, cpu_optimizer, predict_cpu, prepare_batch, train_cpu_step, validate_row,
    train_cpu_batches,
)


class Tokenizer:
    pad_token_id = 0

    def encode(self, text, add_special_tokens=False):
        return [1 + ord(c) % 31 for c in text]


class Body(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lora_emb = torch.nn.Embedding(32, 8)

    def forward(self, input_ids):
        return SimpleNamespace(last_hidden_state=self.lora_emb(input_ids))


def row(kind="choice"):
    return {"kind": kind, "state": "原文そのまま", "question": "Choose",
            "options": ["A option", "B option"], "target": [0., 1.]}


class DecisionCPU(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.body, self.head, self.tok = Body(), DecisionHead(torch.zeros(24, 8)), Tokenizer()
        self.optimizer = cpu_optimizer(self.body, self.head, lora_lr=.001, head_lr=.001)

    def test_microbatch_preserves_logical_weighted_step_and_original_rows(self):
        from runtime.decision_distillation import _train_prepared_cpu_step
        import copy
        rows=[{**row(),"weight":1.0},{**row(),"weight":3.0,"target":[1.,0.]},
              {**row(),"weight":2.0,"state":"long original context"}]
        rows,ids=prepare_batch(self.tok,rows,max_length=2048,max_batch_tokens=2048,training=True)
        other_body,other_head=copy.deepcopy(self.body),copy.deepcopy(self.head)
        other_opt=cpu_optimizer(other_body,other_head,lora_lr=.001,head_lr=.001)
        expected=_train_prepared_cpu_step(self.body,self.head,self.tok,rows,ids,self.optimizer,assert_current=lambda:None)
        sizes=[]
        original=other_body.forward
        def observed(input_ids):
            sizes.append(tuple(input_ids.shape))
            return original(input_ids)
        other_body.forward=observed
        actual=_train_prepared_cpu_step(other_body,other_head,self.tok,rows,ids,other_opt,
                                      assert_current=lambda:None,microbatch_tokens=lambda:1)
        self.assertEqual([s[0] for s in sizes],[1,1,1])
        self.assertEqual([s[1] for s in sizes],list(map(len,ids)))
        self.assertEqual(actual["tokens"],expected["tokens"])
        self.assertEqual(actual["examples"],expected["examples"])
        self.assertAlmostEqual(actual["loss"],expected["loss"],places=6)
        for a,b in zip(list(self.body.parameters())+list(self.head.parameters()),
                       list(other_body.parameters())+list(other_head.parameters())):
            torch.testing.assert_close(a,b,rtol=1e-5,atol=1e-6)

    def test_cpu_thread_configuration_is_exact_and_rejects_oversubscription(self):
        from runtime.decision_distillation import configure_decision_cpu_threads
        from unittest.mock import Mock
        engine=Mock()
        engine.get_num_threads.return_value=3
        engine.get_num_interop_threads.side_effect=[12,1]
        configure_decision_cpu_threads(engine,3)
        engine.set_num_threads.assert_called_once_with(3)
        engine.set_num_interop_threads.assert_called_once_with(1)
        with self.assertRaisesRegex(ValueError,"CPU_CONFIG_INVALID"):
            configure_decision_cpu_threads(engine,6)

    def test_real_optimizer_reduces_loss_and_changes_head(self):
        before = self.head.weight.detach().clone()
        p0 = predict_cpu(self.body, self.head, self.tok, [row()])[0][1]
        for _ in range(12):
            m = train_cpu_step(self.body, self.head, self.tok, [row()], self.optimizer,
                               assert_current=lambda: None)
            self.assertTrue(all(p.grad is None for group in self.optimizer.param_groups for p in group["params"]))
        p1 = predict_cpu(self.body, self.head, self.tok, [row()])[0][1]
        self.assertGreater(p1, p0)
        self.assertFalse(torch.equal(before, self.head.weight))
        self.assertEqual(m["examples"], 1)

    def test_reject_overlong_original_without_truncation(self):
        with self.assertRaisesRegex(ValueError, "FULL_CONTEXT"):
            prepare_batch(self.tok, [row()], max_length=8, max_batch_tokens=2048, training=True)

    def test_public_native_batch_tokenizer_without_truncation(self):
        class BatchTokenizer(Tokenizer):
            def __call__(self, texts, **kwargs):
                self.kwargs=kwargs
                self.calls=getattr(self,"calls",0)+1
                return SimpleNamespace(input_ids=[self.encode(t) for t in texts])
        tok=BatchTokenizer()
        rows=[row(),{**row(),"state":"second original"}]
        expected=prepare_batch(self.tok,rows,max_length=2048,max_batch_tokens=2048,training=True)
        actual=prepare_batch(tok,rows,max_length=2048,max_batch_tokens=2048,training=True)
        self.assertEqual(actual,expected)
        self.assertEqual(tok.calls,1)
        self.assertEqual(tok.kwargs,{"add_special_tokens":False,"truncation":False,"padding":False})
        with self.assertRaisesRegex(ValueError,"FULL_CONTEXT"):
            prepare_batch(tok,rows,max_length=8,max_batch_tokens=2048,training=True)

    def test_partitioned_preparation_preserves_checkpoint_binding_and_tokenizes_once(self):
        from runtime.decision_distillation import iter_prepared_batches
        from runtime.decision_job import partition
        from runtime.qwen_distillation import digest

        class CountingTokenizer(Tokenizer):
            def __call__(self, texts, **kwargs):
                self.calls=getattr(self,"calls",0)+1
                return SimpleNamespace(input_ids=[self.encode(t) for t in texts])

        rows=[{**row(),"state":str(i)+" original"} for i in range(257)]
        tok=CountingTokenizer()
        packed=list(iter_prepared_batches(tok,rows,max_length=2048,max_batch_tokens=2048))
        self.assertEqual(tok.calls,3)
        legacy_batches=partition(self.tok,[{"row":r} for r in rows],
                                 {"max_length":2048,"max_batch_tokens":2048})
        legacy=[prepare_batch(self.tok,b,max_length=2048,max_batch_tokens=2048,
                              training=True) for b in legacy_batches]
        self.assertEqual(packed,legacy)
        self.assertEqual(digest(packed),digest(legacy))
        self.assertEqual([r["state"] for batch,_ in packed for r in batch],
                         [r["state"] for r in rows])
        self.assertTrue(all(len(ids)<=16 and len(ids)*max(map(len,ids))<=2048
                            for _,ids in packed))

    def test_token_budget_does_not_split_at_sixteen_rows(self):
        from runtime.decision_distillation import iter_prepared_batches
        class TinyTokenizer:
            def __call__(self, prompts, **kwargs):
                return SimpleNamespace(input_ids=[[1,2] for _ in prompts])
        rows=[{**row(),"state":str(i)} for i in range(37)]
        legacy=list(iter_prepared_batches(TinyTokenizer(),rows,max_length=2048,max_batch_tokens=128))
        candidate=list(iter_prepared_batches(TinyTokenizer(),rows,max_length=2048,max_batch_tokens=128,max_rows=None))
        self.assertEqual([len(r) for r,_ in legacy],[16,16,5])
        self.assertEqual([len(r) for r,_ in candidate],[37])
        self.assertEqual([r["state"] for batch,_ in candidate for r in batch],[r["state"] for r in rows])

    def test_reject_batch_budget(self):
        with self.assertRaisesRegex(ValueError, "RESOURCE_LIMIT"):
            prepare_batch(self.tok, [row(), row()], max_length=2048,
                          max_batch_tokens=100, training=True)

    def test_reject_invalid_teacher_labels(self):
        for target in ([0, 0], [-1, 2], [True, False], [float("nan"), 1], [1]):
            with self.subTest(target=target):
                with self.assertRaisesRegex(ValueError, "TARGET_INVALID"):
                    validate_row({**row(), "target": target}, training=True)

    def test_original_rounded_distribution_preserves_projection_and_loss(self):
        from runtime.third_party.trainjev.losses import pack_targets
        original = {**row(), "options": ["a", "b", "c"],
                    "target": [0.3333, 0.3333, 0.3333]}
        validated = validate_row(original, training=True)
        self.assertEqual(validated["target"], original["target"])
        self.assertEqual(original["target"], [0.3333] * 3)
        rows, _ = prepare_batch(self.tok, [original], max_length=2048,
                                max_batch_tokens=2048, training=True)
        lo, n, target, _, _ = pack_targets(rows)
        torch.testing.assert_close(target[0, lo[0]:lo[0]+n[0]], torch.full((3,), 1/3))
        for bad in ([0.3334]*3, [0.2]*3, [0.33331]*3, [0., 0., 0.]):
            with self.subTest(target=bad):
                with self.assertRaisesRegex(ValueError, "TARGET_INVALID"):
                    validate_row({**original, "target": bad}, training=True)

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


    def test_grouped_prediction_matches_rowwise_head_and_preserves_order(self):
        from runtime.third_party.trainjev.modeling import last_hidden
        rows = [row(), {**row("score"), "options": list("012")},
                {**row(), "options": ["x", "y", "z"]},
                {**row(), "state": "second original"},
                {**row("noul"), "options": ["false", "true"]},
                {**row("score"), "options": list("012")},
                {**row(), "state": "third original"},
                {**row(), "state": "fourth original"}]
        temperatures = {"choice": .8, "score": 1.7, "noul": .5}
        with torch.no_grad():
            self.head.weight.copy_(torch.randn_like(self.head.weight))
            self.head.bias.copy_(torch.randn_like(self.head.bias))
            _, ids = prepare_batch(self.tok, rows, max_length=2048,
                                   max_batch_tokens=8192, training=False)
            h = last_hidden(self.body, ids, self.tok.pad_token_id, "cpu")
            expected = [(self.head.logits(h[i], r["kind"], len(r["options"])) /
                         temperatures[r["kind"]]).softmax(-1)
                        for i, r in enumerate(rows)]
        with patch.object(self.head, "logits", wraps=self.head.logits) as calls:
            actual = predict_cpu(self.body, self.head, self.tok, rows,
                                 max_batch_tokens=8192, temperatures=temperatures)
            self.assertEqual(calls.call_count, 5)
        self.assertTrue(self.body.training and self.head.training)
        for got, want in zip(actual, expected):
            torch.testing.assert_close(torch.tensor(got), want, atol=1e-6, rtol=1e-5)

    def test_grouped_nonfinite_prediction_restores_training_mode(self):
        with torch.no_grad():
            self.head.bias[8] = float("nan")
        for size in (1, 4):
            with self.subTest(size=size):
                with self.assertRaisesRegex(ValueError, "NONFINITE_PREDICTION"):
                    predict_cpu(self.body, self.head, self.tok, [row()] * size)
                self.assertTrue(self.body.training and self.head.training)

    def test_original_score_scale_uses_only_its_existing_slots(self):
        from runtime.third_party.trainjev.losses import pack_targets,kl_rps_batch,kl_rps
        rows=[{**row("score"),"options":list("012"),"target":[.1,.2,.7],"weight":1.0},
              {**row("score"),"options":list("01234"),"target":[.1,.1,.1,.2,.5],"weight":1.0}]
        z=torch.randn(2,24)
        lo,n,t,score,w=pack_targets(rows)
        actual=kl_rps_batch(z,lo,n,t,score,.5)
        expected=torch.stack([kl_rps(z[i,2:2+len(r["options"])],torch.tensor(r["target"]),"score",.5) for i,r in enumerate(rows)])
        self.assertTrue(torch.allclose(actual,expected,atol=1e-6))
        self.assertEqual([len(x) for x in predict_cpu(self.body,self.head,self.tok,rows)],[3,5])
        self.assertEqual(train_cpu_step(self.body,self.head,self.tok,rows,self.optimizer,assert_current=lambda:None)["examples"],2)

    def test_existing_writer_checkpoint_resume(self):
        from runtime.training_writer import TrainingWriter
        from runtime.decision_distillation import _train_prepared_cpu_step as real_step
        writer = Mock(spec=TrainingWriter)
        writer.model = "qwen35"
        writer.record = {"binding_sha256": "a"*64, "run_id": "decision-test"}
        writer.assert_current.return_value = True
        initial_body = {k: v.clone() for k, v in self.body.state_dict().items()}
        initial_head = {k: v.clone() for k, v in self.head.state_dict().items()}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "state"
            writer.checkpoint_state.side_effect = lambda p: {
                "root": p, "writer_id": "test-writer", "epoch": 1,
                "assert_current": writer.assert_current,
            }
            batches = [[row()], [row()]]
            calls = []
            def interrupt(*args, **kwargs):
                calls.append(1)
                if len(calls) == 2:
                    raise RuntimeError("interrupted")
                return real_step(*args, **kwargs)
            with patch("runtime.decision_distillation._train_prepared_cpu_step", side_effect=interrupt):
                with self.assertRaisesRegex(RuntimeError, "interrupted"):
                    train_cpu_batches(self.body, self.head, self.tok, batches,
                                      writer=writer, checkpoint_root=root)
            self.body.load_state_dict(initial_body)
            self.head.load_state_dict(initial_head)
            result = train_cpu_batches(self.body, self.head, self.tok, batches,
                                       writer=writer, checkpoint_root=root, resume=True)
            self.assertEqual(result["steps"], 2)
            self.assertEqual(len(result["metrics"]), 2)
            writer.checkpoint_state.side_effect = lambda p: {
                "root": p, "writer_id": "test-recovery-writer", "epoch": 2,
                "assert_current": writer.assert_current,
            }
            self.body.load_state_dict(initial_body)
            self.head.load_state_dict(initial_head)
            recovered = train_cpu_batches(self.body, self.head, self.tok, batches,
                                           writer=writer, checkpoint_root=root, resume=True)
            self.assertEqual(recovered["optimizer_checkpoint"]["epoch"], 1)
            self.assertEqual(recovered["weights_sha256"], result["weights_sha256"])
            self.assertEqual(len(result["weights_sha256"]), 64)
            self.body.load_state_dict(initial_body)
            self.head.load_state_dict(initial_head)
            with self.assertRaisesRegex(ValueError, "BINDING_MISMATCH"):
                train_cpu_batches(self.body, self.head, self.tok, [[row()]],
                                  writer=writer, checkpoint_root=root, resume=True)

    def test_boundary_pause_commits_exact_step_before_resumption(self):
        from runtime.training_writer import TrainingWriter
        writer=Mock(spec=TrainingWriter);writer.model="qwen35"
        writer.record={"binding_sha256":"a"*64,"run_id":"decision-test"}
        writer.assert_current.return_value=True
        initial_body={k:v.clone() for k,v in self.body.state_dict().items()}
        initial_head={k:v.clone() for k,v in self.head.state_dict().items()}
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/"state"
            writer.checkpoint_state.side_effect=lambda p:{"root":p,"writer_id":"writer1","epoch":1,"assert_current":writer.assert_current}
            seen=[]
            def boundary(ref,step,total):
                seen.append(step)
                if step==1:
                    self.assertEqual(ref["step"],1)
                    raise RuntimeError("pause after committed step")
            with self.assertRaisesRegex(RuntimeError,"pause after committed step"):
                train_cpu_batches(self.body,self.head,self.tok,[[row()],[row()]],writer=writer,checkpoint_root=root,step_boundary=boundary)
            self.assertEqual(seen,[0,1])
            self.body.load_state_dict(initial_body);self.head.load_state_dict(initial_head)
            writer.checkpoint_state.side_effect=lambda p:{"root":p,"writer_id":"writer2","epoch":2,"assert_current":writer.assert_current}
            seen.clear()
            result=train_cpu_batches(self.body,self.head,self.tok,[[row()],[row()]],writer=writer,checkpoint_root=root,resume=True,step_boundary=lambda ref,step,total:seen.append(step))
            self.assertEqual(seen,[1,2])
            self.assertEqual(result["steps"],2)
            self.assertEqual(result["optimizer_checkpoint"]["epoch"],2)

    def test_prepared_batch_tokens_reused_and_update_matches_public_step(self):
        from runtime.training_writer import TrainingWriter
        initial_body = {k: v.clone() for k, v in self.body.state_dict().items()}
        initial_head = {k: v.clone() for k, v in self.head.state_dict().items()}
        rows = [[row()], [{**row(), "state": "second original"}]]
        reference_optimizer = cpu_optimizer(self.body, self.head)
        ref = [train_cpu_step(self.body, self.head, self.tok, batch, reference_optimizer,
                              assert_current=lambda: True) for batch in rows]
        expected = {k: v.clone() for k, v in self.head.state_dict().items()}
        expected_body = {k: v.clone() for k, v in self.body.state_dict().items()}
        self.body.load_state_dict(initial_body)
        self.head.load_state_dict(initial_head)
        writer = Mock(spec=TrainingWriter)
        writer.model = "qwen35"
        writer.record = {"binding_sha256": "a"*64, "run_id": "decision-test"}
        writer.assert_current.return_value = True
        writer.checkpoint_state.side_effect = lambda p: {"root": p, "writer_id": "test-writer",
            "epoch": 1, "assert_current": writer.assert_current}
        with tempfile.TemporaryDirectory() as tmp, patch.object(self.tok, "encode", wraps=self.tok.encode) as encode:
            result = train_cpu_batches(self.body, self.head, self.tok, rows, writer=writer,
                                       checkpoint_root=Path(tmp)/"state")
            self.assertEqual(encode.call_count, 2)
        self.assertEqual(result["metrics"], ref)
        for k, v in self.head.state_dict().items():
            self.assertTrue(torch.equal(v, expected[k]))
        for k, v in self.body.state_dict().items():
            self.assertTrue(torch.equal(v, expected_body[k]))

    def test_completed_chunks_preserve_optimizer_and_rng(self):
        from runtime.training_writer import TrainingWriter
        initial_body = {k: v.clone() for k, v in self.body.state_dict().items()}
        initial_head = {k: v.clone() for k, v in self.head.state_dict().items()}
        initial_rng = torch.get_rng_state()
        rows = [[row()], [{**row(), "state":"second original"}]]
        def writer_for(run, epoch):
            w = Mock(spec=TrainingWriter)
            w.model = "qwen35"
            w.record = {"binding_sha256": str(epoch)*64, "run_id":run}
            w.assert_current.return_value = True
            w.checkpoint_state.side_effect = lambda p: {
                "root":p, "writer_id":"writer-"+str(epoch), "epoch":epoch,
                "assert_current":w.assert_current}
            return w
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            whole=train_cpu_batches(self.body,self.head,self.tok,rows,
                writer=writer_for("decision-whole",1),checkpoint_root=root/"whole")
            final_rng=torch.get_rng_state()
            self.body.load_state_dict(initial_body);self.head.load_state_dict(initial_head)
            torch.set_rng_state(initial_rng)
            first=train_cpu_batches(self.body,self.head,self.tok,rows[:1],
                writer=writer_for("decision-first",2),checkpoint_root=root/"first")
            prior={**first,"generation":2}
            torch.manual_seed(999)
            second=train_cpu_batches(self.body,self.head,self.tok,rows[1:],
                writer=writer_for("decision-second",3),checkpoint_root=root/"second",
                previous_checkpoint=(root/"first",prior))
            self.assertEqual(second["weights_sha256"],whole["weights_sha256"])
            self.assertEqual(second["metrics"],whole["metrics"][1:])
            self.assertTrue(torch.equal(torch.get_rng_state(),final_rng))
            bad={**prior,"weights_sha256":"f"*64}
            with self.assertRaisesRegex(ValueError,"PREDECESSOR_OPTIMIZER_BINDING"):
                train_cpu_batches(self.body,self.head,self.tok,rows[1:],
                    writer=writer_for("decision-bad",4),checkpoint_root=root/"bad",
                    previous_checkpoint=(root/"first",bad))

    def test_interval_checkpoint_preserves_updates_and_saves_on_demand(self):
        import copy
        from runtime.training_writer import TrainingWriter
        from runtime.qwen_distillation import OptimizerCheckpoint
        writer=Mock(spec=TrainingWriter)
        writer.model="qwen35"
        writer.record={"binding_sha256":"a"*64,"run_id":"decision-test"}
        writer.assert_current.return_value=True
        writer.checkpoint_state.side_effect=lambda p:{"root":p,"writer_id":"writer1","epoch":1,"assert_current":writer.assert_current}
        initial_body=copy.deepcopy(self.body.state_dict())
        initial_head=copy.deepcopy(self.head.state_dict())
        rng=torch.get_rng_state()
        batches=[[row()] for _ in range(5)]
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            expected=train_cpu_batches(self.body,self.head,self.tok,batches,writer=writer,checkpoint_root=root/"legacy")
            self.body.load_state_dict(initial_body);self.head.load_state_dict(initial_head);torch.set_rng_state(rng)
            saved=[]
            def boundary(ref,step,total,*,checkpoint_now):
                if step==1:
                    self.assertIsNone(ref)
                if step==2:
                    saved.append(checkpoint_now()["step"])
            actual=train_cpu_batches(self.body,self.head,self.tok,batches,writer=writer,checkpoint_root=root/"interval",save_state_every=3,step_boundary=boundary)
            self.assertEqual(saved,[2])
            self.assertEqual(actual["optimizer_checkpoint"]["step"],5)
            self.assertEqual(actual["optimizer_checkpoint"]["previous"]["step"],3)
            self.assertEqual(actual["weights_sha256"],expected["weights_sha256"])
            self.assertEqual(actual["metrics"],expected["metrics"])
            self.body.load_state_dict(initial_body);self.head.load_state_dict(initial_head);torch.set_rng_state(rng)
            resumed=train_cpu_batches(self.body,self.head,self.tok,batches,writer=writer,checkpoint_root=root/"interval",save_state_every=3,resume=True)
            self.assertEqual(resumed["weights_sha256"],expected["weights_sha256"])
            self.body.load_state_dict(initial_body);self.head.load_state_dict(initial_head);torch.set_rng_state(rng)
            with self.assertRaisesRegex(ValueError,"BINDING_MISMATCH"):
                train_cpu_batches(self.body,self.head,self.tok,batches,writer=writer,checkpoint_root=root/"interval",resume=True)

    def test_continuous_stream_prefetch_and_exact_resume_without_whole_corpus(self):
        import copy
        from runtime.training_writer import TrainingWriter
        writer=Mock(spec=TrainingWriter)
        writer.model="qwen35"
        writer.record={"binding_sha256":"a"*64,"run_id":"decision-stream-test"}
        writer.assert_current.return_value=True
        writer.checkpoint_state.side_effect=lambda p:{"root":p,"writer_id":"writer1","epoch":1,"assert_current":writer.assert_current}
        initial_body=copy.deepcopy(self.body.state_dict())
        initial_head=copy.deepcopy(self.head.state_dict())
        rng=torch.get_rng_state()
        rows=[{**row(),"state":str(i)} for i in range(7)]
        calls=[]
        def read(offset,size):
            calls.append((offset,size))
            return rows[offset:offset+size]
        stream={"source_digest":"c"*64,"row_count":7,"batch_rows":3,"read_rows":read}
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            expected=train_cpu_batches(self.body,self.head,self.tok,[rows[:3],rows[3:6],rows[6:]],writer=writer,checkpoint_root=root/"reference")
            self.body.load_state_dict(initial_body);self.head.load_state_dict(initial_head);torch.set_rng_state(rng)
            def boundary(ref,step,total,*,checkpoint_now):
                if step==1:
                    self.assertEqual(checkpoint_now()["step"],1)
                    raise RuntimeError("safe pause")
            with self.assertRaisesRegex(RuntimeError,"safe pause"):
                train_cpu_batches(self.body,self.head,self.tok,stream,writer=writer,checkpoint_root=root/"stream",save_state_every=2,batch_policy="token-budget",step_boundary=boundary)
            self.body.load_state_dict(initial_body);self.head.load_state_dict(initial_head);torch.set_rng_state(rng)
            calls.clear()
            actual=train_cpu_batches(self.body,self.head,self.tok,stream,writer=writer,checkpoint_root=root/"stream",save_state_every=2,batch_policy="token-budget",resume=True)
            self.assertEqual(calls,[(3,3),(6,1)])
            self.assertEqual(actual["metrics"],expected["metrics"])
            self.assertEqual(actual["weights_sha256"],expected["weights_sha256"])
            self.assertEqual(actual["optimizer_checkpoint"]["step"],3)

    def test_batch_driver_requires_existing_writer(self):
        with self.assertRaisesRegex(ValueError, "WRITER_REQUIRED"):
            train_cpu_batches(self.body, self.head, self.tok, [[row()]],
                              writer=object(), checkpoint_root="unused")



class FrozenBF16ProjectionTests(unittest.TestCase):
    def test_avx2_frozen_projection_preserves_weights_and_backward(self):
        from runtime.decision_distillation import enable_frozen_bf16_cpu_projection
        import torch
        torch.manual_seed(17)
        base = torch.nn.Linear(128, 96, bias=True, dtype=torch.bfloat16)
        base.requires_grad_(False)
        trained = torch.nn.Linear(128, 96, dtype=torch.bfloat16)
        model = torch.nn.ModuleDict({"base": base, "trained": trained})
        before = {k:v.clone() for k,v in model.state_dict().items()}
        x = torch.randn(3, 7, 128, dtype=torch.bfloat16, requires_grad=True)
        dy = torch.randn(3, 7, 96, dtype=torch.bfloat16)
        y = base(x); y.backward(dy); g = x.grad.clone()
        self.assertEqual(enable_frozen_bf16_cpu_projection(model,cpu_capability="AVX2"), 1)
        self.assertEqual(enable_frozen_bf16_cpu_projection(model,cpu_capability="AVX2"), 0)
        x2 = x.detach().clone().requires_grad_(True)
        y2 = base(x2); y2.backward(dy)
        self.assertEqual(y2.dtype,torch.bfloat16)
        self.assertEqual(x2.grad.dtype,torch.bfloat16)
        torch.testing.assert_close(y2.float(),y.detach().float(),rtol=.02,atol=.01)
        torch.testing.assert_close(x2.grad.float(),g.float(),rtol=.02,atol=.02)
        self.assertEqual(set(before),set(model.state_dict()))
        for k,v in model.state_dict().items():self.assertTrue(torch.equal(v,before[k]))
        self.assertIsNone(base.weight.grad);self.assertIsNone(base.bias.grad)
        self.assertTrue(trained.weight.requires_grad)
        self.assertIs(trained.forward.__func__,torch.nn.Linear.forward)

    def test_budgeted_projection_cache_preserves_exact_output_gradient_and_state(self):
        from runtime.decision_distillation import enable_frozen_bf16_cpu_projection
        import copy
        torch.manual_seed(72)
        ref = torch.nn.Sequential(*[torch.nn.Linear(32, 32, dtype=torch.bfloat16).requires_grad_(False) for _ in range(3)])
        cached = copy.deepcopy(ref)
        before = {k: v.clone() for k, v in cached.state_dict().items()}
        self.assertEqual(enable_frozen_bf16_cpu_projection(ref, cpu_capability="AVX2"), 3)
        # One weight only. Inspect saved tensors, not timing, to prove the bound.
        cap = 32 * 32 * 4
        self.assertEqual(enable_frozen_bf16_cpu_projection(cached, cpu_capability="AVX2", cache_budget_bytes=cap), 3)
        x = torch.randn(7, 32, dtype=torch.bfloat16)
        dy = torch.randn(7, 32, dtype=torch.bfloat16)
        def run(model):
            v = x.clone().requires_grad_(True)
            y = model(v)
            y.backward(dy)
            return y.detach(), v.grad.detach()
        for a, b in zip(run(ref), run(cached)):
            self.assertTrue(torch.equal(a, b))
        saved = []
        with torch.autograd.graph.saved_tensors_hooks(lambda x: (saved.append(x), x)[1], lambda x: x):
            cached(x.clone().requires_grad_(True)).backward(dy)
        fp32 = [x for x in saved if x.dtype == torch.float32]
        self.assertEqual(sum(x.numel() * x.element_size() for x in fp32), cap)
        for k, v in cached.state_dict().items():
            self.assertTrue(torch.equal(v, before[k]))
        # A mutated/replaced frozen weight must never use its obsolete cache.
        with torch.no_grad():
            ref[0].weight.add_(1)
            cached[0].weight.add_(1)
        for a, b in zip(run(ref), run(cached)):
            self.assertTrue(torch.equal(a, b))
        with self.assertRaisesRegex(ValueError, "CACHE_BUDGET_INVALID"):
            enable_frozen_bf16_cpu_projection(cached, cache_budget_bytes=-1)

    def test_opt_in_native_attention_forward_preserves_scope_and_gradients(self):
        from runtime.decision_distillation import enable_frozen_bf16_cpu_projection
        import copy
        import torch
        torch.manual_seed(41)
        model = torch.nn.ModuleDict({k: torch.nn.Linear(128, 96, dtype=torch.bfloat16).requires_grad_(False)
                                     for k in ("self_attn", "linear_attn", "mlp")})
        current = copy.deepcopy(model)
        candidate = copy.deepcopy(model)
        self.assertEqual(enable_frozen_bf16_cpu_projection(current, cpu_capability="AVX2"), 3)
        self.assertEqual(enable_frozen_bf16_cpu_projection(candidate, cpu_capability="AVX2",
                         native_attention_forward=True, cache_budget_bytes=128*96*4), 3)
        x = torch.randn(2, 7, 128, dtype=torch.bfloat16)
        dy = torch.randn(2, 7, 96, dtype=torch.bfloat16)
        for name, layer in candidate.items():
            def run(m):
                v = x.clone().requires_grad_(True)
                y = m(v); y.backward(dy)
                return y.detach(), v.grad.detach()
            baseline_y, baseline_g = run(model[name])
            current_y, current_g = run(current[name])
            y, g = run(layer)
            self.assertTrue(torch.equal(y, current_y if name == "mlp" else baseline_y))
            torch.testing.assert_close(g.float(), current_g.float(), rtol=.02, atol=.02)
            torch.testing.assert_close(g.float(), baseline_g.float(), rtol=.02, atol=.02)
            self.assertTrue(torch.equal(layer.weight, model[name].weight))
            self.assertIsNone(layer.weight.grad)
        with self.assertRaisesRegex(ValueError, "NATIVE_ATTENTION_MODE_INVALID"):
            enable_frozen_bf16_cpu_projection(model, native_attention_forward=1)

    def test_generation_attention_only_keeps_native_forward_and_unselected_layers(self):
        from runtime.decision_distillation import enable_frozen_bf16_cpu_projection
        import copy
        torch.manual_seed(91)
        baseline = torch.nn.ModuleDict({key: torch.nn.Linear(32, 24, dtype=torch.bfloat16).requires_grad_(False)
                                        for key in ("self_attn", "linear_attn", "mlp", "lm_head")})
        candidate = copy.deepcopy(baseline)
        self.assertEqual(enable_frozen_bf16_cpu_projection(candidate, cpu_capability="AVX2",
                         native_attention_forward=True, native_attention_only=True), 2)
        self.assertEqual(enable_frozen_bf16_cpu_projection(candidate, cpu_capability="AVX2",
                         native_attention_forward=True, native_attention_only=True), 0)
        for key in ("mlp", "lm_head"):
            self.assertIs(candidate[key].forward.__func__, torch.nn.Linear.forward)
        x = torch.randn(2, 5, 32, dtype=torch.bfloat16)
        dy = torch.randn(2, 5, 24, dtype=torch.bfloat16)
        for key in baseline:
            a = x.clone().requires_grad_(True)
            b = x.clone().requires_grad_(True)
            expected, actual = baseline[key](a), candidate[key](b)
            self.assertTrue(torch.equal(actual, expected))
            expected.backward(dy)
            actual.backward(dy)
            torch.testing.assert_close(b.grad.float(), a.grad.float(), rtol=.02, atol=.02)
            self.assertTrue(torch.equal(candidate[key].weight, baseline[key].weight))
            self.assertIsNone(candidate[key].weight.grad)
        with self.assertRaisesRegex(ValueError, "NATIVE_ATTENTION_MODE_INVALID"):
            enable_frozen_bf16_cpu_projection(candidate, native_attention_only=True)

    def test_no_native_cpu_or_trainable_weight_override(self):
        from runtime.decision_distillation import enable_frozen_bf16_cpu_projection
        import torch
        base=torch.nn.Linear(32,16,dtype=torch.bfloat16).requires_grad_(False)
        self.assertEqual(enable_frozen_bf16_cpu_projection(base,cpu_capability="AVX512"),0)
        self.assertIs(base.forward.__func__,torch.nn.Linear.forward)
        base.weight.requires_grad_(True)
        self.assertEqual(enable_frozen_bf16_cpu_projection(base,cpu_capability="AVX2"),0)


if __name__ == "__main__":
    unittest.main()
