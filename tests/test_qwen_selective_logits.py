"""Qualification candidate; not a production adoption or full-model speed result."""
import copy
import tempfile
import unittest
from pathlib import Path
import torch
from runtime.qwen_distillation import supervised_causal_loss, chunked_supervised_causal_loss, optimize, OptimizerCheckpoint, DistillationError, _mean_loss


class SelectiveLogitsTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(19)

    def model(self):
        from transformers import Qwen3_5TextConfig, Qwen3_5ForCausalLM
        from peft import LoraConfig, TaskType, get_peft_model
        cfg = Qwen3_5TextConfig(vocab_size=128, hidden_size=32, intermediate_size=64,
            num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2,
            head_dim=8, layer_types=["full_attention"], max_position_embeddings=128,
            pad_token_id=0, bos_token_id=1, eos_token_id=2)
        base = Qwen3_5ForCausalLM(cfg)
        model = get_peft_model(base, LoraConfig(task_type=TaskType.CAUSAL_LM,
            r=4, lora_alpha=8, lora_dropout=0.0, target_modules=["q_proj","v_proj"]))
        model.train()
        return model

    def test_real_qwen_class_loss_and_gradient_parity(self):
        full = self.model()
        candidate = copy.deepcopy(full)
        ids = torch.tensor([[1, 7, 9, 10, 11, 12, 13, 2]])
        labels = torch.tensor([[-100, -100, 9, -100, 11, 12, -100, 2]])
        baseline = full(input_ids=ids, attention_mask=torch.ones_like(ids),
                        labels=labels, use_cache=False).loss
        selected = supervised_causal_loss(candidate, ids, labels)
        torch.testing.assert_close(selected, baseline, rtol=1e-6, atol=1e-6)
        baseline.backward()
        selected.backward()
        for (n,p),(m,q) in zip(full.named_parameters(),candidate.named_parameters()):
            self.assertEqual(n,m)
            if p.requires_grad:
                torch.testing.assert_close(p.grad,q.grad,rtol=1e-5,atol=1e-6)

    def test_chunked_projection_preserves_full_context_loss_and_all_adapter_gradients(self):
        full=self.model()
        candidate=copy.deepcopy(full)
        ids=torch.tensor([[1,7,9,10,11,12,13,2]])
        labels=torch.tensor([[-100,-100,9,-100,11,12,-100,2]])
        baseline=full(input_ids=ids,attention_mask=torch.ones_like(ids),labels=labels,use_cache=False).loss
        seen=[]
        head=candidate.get_base_model().get_output_embeddings()
        handle=head.register_forward_pre_hook(lambda _module,args:seen.append(args[0].shape[0]))
        try:
            actual=chunked_supervised_causal_loss(candidate,ids,labels,positions_per_block=2)
            torch.testing.assert_close(actual,baseline,rtol=1e-6,atol=1e-6)
            baseline.backward()
            actual.backward()
        finally:
            handle.remove()
        self.assertGreaterEqual(len(seen),2)
        self.assertTrue(all(0<n<=2 for n in seen))
        for (name,p),(other,q) in zip(full.named_parameters(),candidate.named_parameters()):
            self.assertEqual(name,other)
            if p.requires_grad:
                torch.testing.assert_close(p.grad,q.grad,rtol=1e-5,atol=1e-6)
        with torch.no_grad():
            torch.testing.assert_close(chunked_supervised_causal_loss(candidate,ids,labels,positions_per_block=3),
                                       baseline,rtol=1e-6,atol=1e-6)

    def test_candidate_checkpoint_cannot_resume_as_ordinary_loss(self):
        with tempfile.TemporaryDirectory() as root:
            seed = self.model()
            rows = [("a","a",[1,7,9,2],[-100,-100,9,2])]
            checkpoint = OptimizerCheckpoint(Path(root)/"state",binding={"fixture":True},
                writer_id="job",epoch=0,assert_current=lambda w,e: (w,e)==("job",0))
            params=dict(device="cpu",epochs=1,accumulation=1,seed=19,learning_rate=.001,
                        checkpoint=checkpoint)
            result=optimize(copy.deepcopy(seed),rows,selective_logits=True,**params)
            self.assertEqual(result["optimizer_steps"],1)
            self.assertNotEqual(result["adapter_before_sha256"],result["adapter_after_sha256"])
            with self.assertRaisesRegex(DistillationError,"OPTIMIZER_MISMATCH"):
                optimize(copy.deepcopy(seed),rows,resume_checkpoint=True,**params)

    def test_chunked_optimizer_updates_and_resume_binding(self):
        with tempfile.TemporaryDirectory() as root:
            seed=self.model()
            rows=[("a","a",[1,7,9,10,11,2],[-100,-100,9,10,11,2]),
                  ("b","b",[1,4,5,6,2],[-100,-100,5,6,2])]
            checkpoint=OptimizerCheckpoint(Path(root)/"state",binding={"fixture":True},
                writer_id="job",epoch=0,assert_current=lambda w,e:(w,e)==("job",0))
            opts=dict(device="cpu",epochs=1,accumulation=1,seed=19,learning_rate=.001,selective_logits=True)
            reference=copy.deepcopy(seed)
            candidate=copy.deepcopy(seed)
            expected=optimize(reference,rows,**opts)
            actual=optimize(candidate,rows,checkpoint=checkpoint,chunked_positions=2,**opts)
            self.assertEqual(actual["optimizer_steps"],2)
            self.assertEqual(actual["supervised_tokens"],expected["supervised_tokens"])
            self.assertNotEqual(actual["adapter_before_sha256"],actual["adapter_after_sha256"])
            for (n,p),(m,q) in zip(reference.named_parameters(),candidate.named_parameters()):
                self.assertEqual(n,m)
                if p.requires_grad:
                    torch.testing.assert_close(p,q,rtol=1e-4,atol=1e-6)
            self.assertAlmostEqual(_mean_loss(reference,rows,"cpu",selective_logits=True),
                _mean_loss(candidate,rows,"cpu",selective_logits=True,chunked_positions=2),places=5)
            restored=optimize(copy.deepcopy(seed),rows,checkpoint=checkpoint,resume_checkpoint=True,
                chunked_positions=2,**opts)
            self.assertEqual(restored["adapter_after_sha256"],actual["adapter_after_sha256"])
            for block in (None,3):
                with self.assertRaisesRegex(DistillationError,"OPTIMIZER_MISMATCH"):
                    optimize(copy.deepcopy(seed),rows,checkpoint=checkpoint,resume_checkpoint=True,
                        chunked_positions=block,**opts)

    def test_owner_callback_releases_gradients_before_save_without_changing_weights_or_resume(self):
        seed=self.model()
        rows=[("a","a",[1,7,9,10,2],[-100,-100,9,10,2]),("b","b",[1,4,5,2],[-100,-100,5,2])]
        opts=dict(device="cpu",epochs=1,accumulation=1,seed=19,learning_rate=.001,selective_logits=True,chunked_positions=2)
        def callback(model,step):
            self.assertTrue(any(p.grad is not None for p in model.parameters() if p.requires_grad))
        reference=optimize(copy.deepcopy(seed),rows,on_step=callback,**opts)
        with tempfile.TemporaryDirectory() as root:
            checkpoint=OptimizerCheckpoint(Path(root)/"state",binding={"fixture":True},writer_id="job",epoch=0,assert_current=lambda w,e:(w,e)==("job",0))
            candidate=copy.deepcopy(seed)
            original_save=checkpoint.save
            seen=[]
            def save(state):
                self.assertTrue(all(p.grad is None for p in candidate.parameters()))
                seen.append(state["step"])
                return original_save(state)
            checkpoint.save=save
            def owner_callback(model,step):
                self.assertTrue(all(p.grad is None for p in model.parameters()))
            actual=optimize(candidate,rows,on_step=owner_callback,retain_step_gradients=False,checkpoint=checkpoint,**opts)
            self.assertEqual(seen,[1,2])
            self.assertEqual(actual,reference)
            restored=optimize(copy.deepcopy(seed),rows,checkpoint=checkpoint,resume_checkpoint=True,**opts)
            self.assertEqual(restored,actual)
