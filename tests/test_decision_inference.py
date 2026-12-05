import unittest
from unittest.mock import Mock,patch
from runtime.decision_inference import DecisionInference

def row(state,kind="choice"):
    return {"kind":kind,"state":state,"question":"Choose?","options":["a","b"]}

class DecisionInferenceTests(unittest.TestCase):
    def test_batch_order_dedup_and_zero_generation(self):
        fence=Mock();body=Mock();head=Mock()
        lane=DecisionInference(None,body,head,fence=fence,max_length=8,max_batch_tokens=8)
        rows=[row("long"),row("short"),row("long"),row("mid")]
        ids=[[1]*6,[2]*2,[1]*6,[3]*3]
        def predict(body,head,tok,rs,ts):
            return [[x[0]/10,1-x[0]/10] for x in ts]
        with patch("runtime.decision_inference.prepare_batch",return_value=(rows,ids)) as tokenize,patch("runtime.decision_inference.predict_prepared_cpu",side_effect=predict) as forward:
            out=lane.predict(rows)
        self.assertEqual(out["probabilities"],[[.1,.9],[.2,.8],[.1,.9],[.3,.7]])
        self.assertEqual(out["unique_decisions"],3)
        self.assertEqual(out["forward_calls"],2)
        self.assertEqual(out["padded_forward_tokens"],12)
        self.assertEqual(out["output_tokens"],0)
        self.assertEqual(tokenize.call_count,1)
        self.assertEqual(forward.call_count,2)
        body.generate.assert_not_called()
        out["probabilities"][0][0]=0
        self.assertEqual(out["probabilities"][2],[.1,.9])
    def test_resource_fence_and_row_limit(self):
        lane=DecisionInference(None,Mock(),Mock(),fence=Mock(side_effect=RuntimeError("lease expired")))
        with self.assertRaisesRegex(RuntimeError,"lease expired"):lane.predict([row("x")])
        with self.assertRaisesRegex(ValueError,"ROW_LIMIT"):lane.predict([row("x")]*257)

    def test_systemone_cross_state_batch_and_option_order(self):
        from runtime.decision_inference import predict_systemone
        req={"state":{"context":"原文"},"questions":{
             "ready":{"type":"noul","instructions":"Ready?"},
             "choice":{"type":"choice","instructions":"Pick","criteria":{"b":"Beta","a":"Alpha"}},
             "score":{"type":"score","instructions":"Rate","criteria":["low","mid","high"]}}}
        lane=Mock()
        def forward(rows):
            self.assertEqual(rows[0]["state"],req["state"])
            self.assertEqual(rows[1]["options"],["b: Beta","a: Alpha"])
            self.assertEqual(rows[2]["kind"],"choice")
            return {"probabilities":[[.2,.8],[.9,.1],[.1,.2,.7]]*(len(rows)//3),
                    "decisions":len(rows),"unique_decisions":3,"input_tokens":50,
                    "padded_forward_tokens":50,"forward_calls":1,"output_tokens":0}
        lane.predict_many.side_effect=forward
        result=predict_systemone(lane,[req,req])
        self.assertEqual(result["answers"][0],result["answers"][1])
        self.assertEqual(result["answers"][0]["ready"]["noul"],.8)
        self.assertEqual(result["answers"][0]["choice"]["choice"],"b")
        self.assertAlmostEqual(result["answers"][0]["score"]["score"],1.6)
        self.assertEqual(result["usage"]["decisions"],6)
        self.assertEqual(result["usage"]["output_tokens"],0)
        self.assertEqual(lane.predict_many.call_count,1)
    def test_systemone_rejects_untrained_wide_options_before_any_inference(self):
        from runtime.decision_inference import predict_systemone
        lane=Mock()
        req={"state":"x","questions":{"a":{"type":"choice","instructions":"Pick",
                "criteria":{str(i):str(i) for i in range(17)}}}}
        with self.assertRaisesRegex(ValueError,"CRITERIA_INVALID"):predict_systemone(lane,[req])
        lane.predict_many.assert_not_called()

    def test_merge_is_private_once_and_fenced(self):
        old=Mock();new=Mock();fence=Mock()
        old.merge_and_unload.return_value=new
        lane=DecisionInference(None,old,Mock(),fence=fence)
        with patch("runtime.decision_inference.enable_frozen_bf16_cpu_projection") as accel:
            lane.merge_adapter_for_inference();lane.merge_adapter_for_inference()
        self.assertIs(lane.body,new)
        self.assertTrue(lane.adapter_merged)
        old.merge_and_unload.assert_called_once_with(safe_merge=True)
        new.requires_grad_.assert_called_once_with(False)
        accel.assert_called_once_with(new)
        self.assertEqual(fence.call_count,3)

    def test_int8_uses_real_cpu_kernel_and_only_merged_frozen_mlp(self):
        import torch
        if torch.backends.quantized.engine not in ("x86","fbgemm"):
            self.skipTest("requires installed x86/fbgemm backend")
        torch.manual_seed(9)
        class MLP(torch.nn.Module):
            def __init__(self):
                super().__init__()
                for key in ("gate_proj","up_proj","down_proj"):
                    setattr(self,key,torch.nn.Linear(64,64,bias=False,dtype=torch.bfloat16))
            def forward(self,x):
                return self.down_proj(torch.nn.functional.silu(self.gate_proj(x))*self.up_proj(x))
        body=torch.nn.Module();body.mlp=MLP()
        body.other=torch.nn.Linear(64,64,dtype=torch.bfloat16)
        body.requires_grad_(False);head=torch.nn.Linear(64,24)
        lane=DecisionInference(None,body,head,fence=Mock())
        with self.assertRaisesRegex(ValueError,"REQUIRES_MERGED"):lane.quantize_mlp_for_inference()
        lane.adapter_merged=True
        original=body.other;head_weight=head.weight.detach().clone()
        x=torch.randn(128,64,dtype=torch.bfloat16)
        with torch.no_grad():before=body.mlp(x).float()
        self.assertEqual(lane.quantize_mlp_for_inference(),3)
        self.assertEqual(lane.quantize_mlp_for_inference(),3)
        with torch.no_grad():after=body.mlp(x).float()
        self.assertIs(body.other,original)
        self.assertTrue(torch.equal(head_weight,head.weight))
        self.assertTrue(torch.isfinite(after).all())
        self.assertLess(float((before-after).square().mean().sqrt()/before.square().mean().sqrt()),.08)

    def test_capacity_uses_actual_next_load_and_never_reclaims_resident_coder(self):
        from runtime.decision_inference import qualification_capacity
        from runtime.model_gate import AdmissionError
        from runtime.training_writer import GIB
        guard=Mock();guard.model="qwen35"
        snap={"current":25*GIB,"high":34*GIB,"host_available":30*GIB,
              "owner_current":4*GIB,"owner_max":23*GIB,"swap":0,"oom":0,"oom_kill":0}
        with patch("runtime.training_writer.resource_snapshot",return_value=snap),patch("runtime.training_writer.release_inactive_model_cache") as reclaim:
            with self.assertRaisesRegex(AdmissionError,"TARGET_RESIDENT"):
                qualification_capacity(guard,{"resident":["qwen35","coder"]},load_bytes=8*GIB)
            reclaim.assert_not_called()
        after={**snap,"current":23*GIB}
        for residents in ([],["coder"]):
            with patch("runtime.training_writer.resource_snapshot",side_effect=[snap,after]),patch("runtime.training_writer.release_inactive_model_cache") as reclaim:
                self.assertEqual(qualification_capacity(guard,{"resident":residents},load_bytes=8*GIB),after)
                reclaim.assert_called_once_with(model="qwen35")
        with patch("runtime.training_writer.resource_snapshot",return_value=snap),patch("runtime.training_writer.release_inactive_model_cache") as reclaim,patch("runtime.training_writer.time.sleep"):
            with self.assertRaisesRegex(AdmissionError,"HEADROOM_UNAVAILABLE"):
                qualification_capacity(guard,{"resident":["coder"]},load_bytes=8*GIB)
            reclaim.assert_called_once_with(model="qwen35")
        with patch("runtime.training_writer.resource_snapshot",return_value={**after,"owner_current":20*GIB}),patch("runtime.training_writer.release_inactive_model_cache"),patch("runtime.training_writer.time.sleep"):
            with self.assertRaisesRegex(AdmissionError,"HEADROOM_UNAVAILABLE"):
                qualification_capacity(guard,{"resident":["coder"]},load_bytes=8*GIB)

    def test_video_scale_900_decisions_pack_across_256_row_boundaries(self):
        lane=DecisionInference(None,Mock(),Mock(),fence=Mock(),max_length=8,max_batch_tokens=16)
        rows=[row(str(i%17)) for i in range(900)]
        def tokenize(tok,rs,**kwargs):
            self.assertLessEqual(len(rs),256)
            return rs,[[int(r["state"])+1]*2 for r in rs]
        def predict(body,head,tok,rs,ids):
            return [[seq[0]/20,1-seq[0]/20] for seq in ids]
        with patch("runtime.decision_inference.prepare_batch",side_effect=tokenize) as prep,patch("runtime.decision_inference.predict_prepared_cpu",side_effect=predict):
            result=lane.predict_many(rows)
        self.assertEqual(prep.call_count,4)
        self.assertEqual(result["decisions"],900)
        self.assertEqual(result["unique_decisions"],17)
        self.assertEqual(result["input_tokens"],1800)
        self.assertEqual(result["forward_calls"],3)
        self.assertEqual(result["output_tokens"],0)
        self.assertEqual(result["probabilities"],[[((i%17)+1)/20,1-((i%17)+1)/20] for i in range(900)])
        result["probabilities"][0][0]=0
        self.assertEqual(result["probabilities"][17],[.05,.95])

    def test_large_unique_input_keeps_bounded_token_window_and_order(self):
        lane=DecisionInference(None,Mock(),Mock(),fence=Mock(),max_length=4,max_batch_tokens=16)
        rows=[row(str(i)) for i in range(600)]
        def tokenize(tok,rs,**kwargs):
            return rs,[[int(r["state"])+1]*4 for r in rs]
        def predict(body,head,tok,rs,ids):
            self.assertLessEqual(len(ids)*4,16)
            return [[0.,1.] if seq[0]%2 else [1.,0.] for seq in ids]
        with patch("runtime.decision_inference.prepare_batch",side_effect=tokenize),patch("runtime.decision_inference.predict_prepared_cpu",side_effect=predict):
            result=lane.predict_many(rows)
        self.assertEqual(result["unique_decisions"],600)
        self.assertEqual(result["input_tokens"],2400)
        self.assertEqual(result["forward_calls"],150)
        self.assertEqual(result["probabilities"],[[0.,1.] if i%2==0 else [1.,0.] for i in range(600)])
        with self.assertRaisesRegex(ValueError,"ROW_LIMIT"):
            lane.predict_many(rows*3)
