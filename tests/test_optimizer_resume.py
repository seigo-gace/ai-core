import tempfile
import unittest
from pathlib import Path
import random
from types import SimpleNamespace
import torch
from runtime.qwen_distillation import OptimizerCheckpoint, optimize, DistillationError

class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lora_matrix = torch.nn.Parameter(torch.randn(8,8) * .01)
        self.dropout = torch.nn.Dropout(.2)
    def forward(self, input_ids, attention_mask, labels, use_cache):
        logits = self.dropout(self.lora_matrix[input_ids[:, :-1]])
        loss = torch.nn.functional.cross_entropy(logits.flatten(0,1), labels[:,1:].flatten(), ignore_index=-100)
        return SimpleNamespace(loss=loss)

class OptimizerResumeTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)/'state'
        self.owner = ('job',0)
        self.binding = {'dataset':'fixture','revision':'fixture'}
        self.rows = [(str(i),str(i),[0,i+1,2,3],[-100,i+1,2,3]) for i in range(5)]
    def model(self):
        random.seed(42); torch.manual_seed(42); return Model()
    def cp(self, binding=None):
        return OptimizerCheckpoint(self.root,binding=binding or self.binding,writer_id=self.owner[0],epoch=self.owner[1],assert_current=lambda w,e: (w,e)==self.owner)
    def train(self, model=None, **kw):
        return optimize(model or self.model(), self.rows, device='cpu',epochs=3,accumulation=2,seed=42,learning_rate=.001, **kw)
    def interrupt(self, step=2):
        def stop(m,s):
            if s==step: raise InterruptedError('test interruption')
        with self.assertRaises(InterruptedError): self.train(checkpoint=self.cp(),on_step=stop)
    def test_exact_resume_at_every_boundary(self):
        expected=self.train()
        for step in (1,2,3,5,8,9):
            self.root = Path(self.tmp.name)/f'state-{step}'
            self.interrupt(step)
            actual=self.train(checkpoint=self.cp(),resume_checkpoint=True)
            self.assertEqual(actual,expected)
    def test_epoch_takeover_and_stale_writer(self):
        self.interrupt(); old=self.cp(); self.owner=('new-job',1)
        with self.assertRaisesRegex(DistillationError,'STALE_WRITER'): old.load(resume=True)
        self.assertEqual(self.train(checkpoint=self.cp(),resume_checkpoint=True),self.train())
    def test_data_binding_and_payload_mismatch(self):
        self.interrupt()
        with self.assertRaisesRegex(DistillationError,'BINDING_MISMATCH'): self.cp({'dataset':'different'}).load(resume=True)
        self.rows[0]=('changed','0',[0,1,2,3],[-100,1,2,3])
        with self.assertRaisesRegex(DistillationError,'OPTIMIZER_MISMATCH'): self.train(checkpoint=self.cp(),resume_checkpoint=True)
    def test_tamper_and_replay_rejected(self):
        self.interrupt()
        with self.assertRaisesRegex(DistillationError,'ALREADY_EXISTS'): self.train(checkpoint=self.cp())
        latest=self.cp()._latest()
        with (self.root/latest['directory']/'state.pt').open('ab') as f:f.write(b'corrupt')
        with self.assertRaisesRegex(DistillationError,'HASH_MISMATCH'): self.cp().load(resume=True)
    def test_interrupted_publication_preserves_committed_step(self):
        self.interrupt(1)
        cp=self.cp(); original=cp._fence; calls=0
        def fence():
            nonlocal calls
            calls+=1
            if calls==7: raise InterruptedError('before pointer commit')
            original()
        cp._fence=fence
        with self.assertRaises(InterruptedError): self.train(checkpoint=cp,resume_checkpoint=True)
        self.assertEqual(self.cp()._latest()['step'],1)
        self.assertEqual(self.train(checkpoint=self.cp(),resume_checkpoint=True),self.train())

    def test_measured_steps_exclude_prior_checkpoint_work(self):
        from runtime.qwen_distillation import summarize_step_performance
        self.interrupt(2)
        samples=[]
        expected=self.train()
        actual=self.train(checkpoint=self.cp(),resume_checkpoint=True,step_observer=samples.append)
        self.assertEqual(actual,expected)
        self.assertEqual([s["step"] for s in samples],list(range(3,10)))
        report=summarize_step_performance(samples,optimizer_steps=actual["optimizer_steps"],
            supervised_tokens=actual["supervised_tokens"],resumed=True)
        self.assertEqual((report["measured_steps"],report["prior_steps"]),(7,2))
        self.assertEqual(report["measured_supervised_tokens"]+report["prior_supervised_tokens"],
                         actual["supervised_tokens"])
        self.assertEqual(report["scope"],"CURRENT_INVOCATION")
        for s in samples:
            self.assertGreaterEqual(s["input_tokens"],s["supervised_tokens"])
            self.assertGreaterEqual(s["wall_s"],0)
            self.assertAlmostEqual(s["wall_s"],s["compute_s"]+s["checkpoint_s"]+s["step_artifact_s"])
        self.assertGreaterEqual(report["step_p95_s"],report["step_p50_s"])

    def test_performance_fully_completed_resume_has_no_fictitious_steps(self):
        from runtime.qwen_distillation import summarize_step_performance
        self.train(checkpoint=self.cp())
        samples=[]
        actual=self.train(checkpoint=self.cp(),resume_checkpoint=True,step_observer=samples.append)
        self.assertEqual(samples,[])
        report=summarize_step_performance(samples,optimizer_steps=actual["optimizer_steps"],
            supervised_tokens=actual["supervised_tokens"],resumed=True)
        self.assertEqual(report["measured_steps"],0)
        self.assertEqual(report["prior_steps"],actual["optimizer_steps"])
        self.assertIsNone(report["step_p50_s"])
        self.assertIsNone(report["supervised_tokens_per_s"])

    def test_checkpoint_retention_keeps_latest_and_previous(self):
        expected = self.train()
        self.assertEqual(self.train(checkpoint=self.cp()), expected)
        latest = self.cp()._latest()
        self.assertEqual(latest["step"], 9)
        self.assertEqual(latest["previous"]["step"], 8)
        self.assertEqual({p.name for p in self.root.glob("step-*")},
                         {latest["directory"], latest["previous"]["directory"]})
        self.assertEqual(self.train(checkpoint=self.cp(), resume_checkpoint=True), expected)

    def test_retention_never_deletes_unreferenced_directory(self):
        self.interrupt(1)
        foreign = self.root / ("step-00000001-" + "f" * 64)
        foreign.mkdir(mode=0o700)
        (foreign / "unrelated").write_text("keep")
        self.assertEqual(self.train(checkpoint=self.cp(), resume_checkpoint=True), self.train())
        self.assertEqual((foreign / "unrelated").read_text(), "keep")

    def test_retention_refuses_tampered_previous(self):
        self.interrupt(2)
        previous = self.cp()._latest()["previous"]
        state = self.root / previous["directory"] / "state.pt"
        with state.open("ab") as stream:
            stream.write(b"corrupt")
        with self.assertRaisesRegex(DistillationError, "RETENTION_INTEGRITY"):
            self.train(checkpoint=self.cp(), resume_checkpoint=True)
        self.assertTrue(state.exists())
        self.assertEqual(self.cp()._latest()["step"], 3)
