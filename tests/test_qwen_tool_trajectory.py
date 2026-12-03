import unittest
import test_qwen_training_formats as formats
from runtime.qwen_distillation import digest, DistillationError

class ToolTrajectoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        formats.RealTokenizerFormats.setUpClass()
        for name in ("tok","revision","hashes","template_sha"):
            setattr(cls,name,getattr(formats.RealTokenizerFormats,name))
    def row(self):
        fixture=formats.RealTokenizerFormats("test_natural_dialogue_and_complete_code")
        r=fixture.row("NATURAL_DIALOGUE")
        r["record_kind"]="TOOL_TRAJECTORY"
        f={"name":"inspect_sample","description":"Inspect fixture.","parameters":{
            "type":"object","properties":{"sample_id":{"type":"string"},"limit":{"type":"integer"}},
            "required":["sample_id","limit"],"additionalProperties":False}}
        c={"id":"call1","type":"function","function":{"name":f["name"],"arguments":{"sample_id":"fixture-1","limit":2}}}
        result={"role":"tool","name":f["name"],"tool_call_id":"call1","content":'{"status":"ok","private_fixture":"NOT_A_LABEL"}'}
        r["tools"]=[{"type":"function","function":f}]
        r["messages"]=[{"role":"system","content":"Return verified results."},
                       {"role":"user","content":"Inspect sample."},
                       {"role":"assistant","content":"","tool_calls":[c]},
                       result,{"role":"assistant","content":"Verified."}]
        r["assistant_targets"]=[2,4]
        r["tool_receipts"]=[{"call_id":"call1","call_digest":digest(c),"result_digest":digest(result),
                              "schema_digest":digest(f),"evidence_ref":"fixture-only"}]
        self.rehash(r)
        return r
    def rehash(self,r):
        m,t=r["messages"],r["assistant_targets"]
        r["prompt_digest"]=digest({"messages":[v for i,v in enumerate(m) if i not in t],
                                    "tools":r["tools"],"tool_receipts":r["tool_receipts"]})
        r["output_digest"]=digest([m[i] for i in t])
        r["example_digest"]=digest({k:v for k,v in r.items() if k!="example_digest"})
    def encode(self,r,max_length=2048):
        return formats.RealTokenizerFormats.encode(self,r,max_length)
    def test_actual_tool_and_answer_tokens_only(self):
        _,_,ids,labels=self.encode(self.row())
        text=self.tok.decode([x for x in labels if x!=-100],skip_special_tokens=False)
        self.assertIn("<function=inspect_sample>",text)
        self.assertIn("fixture-1",text)
        self.assertIn("Verified.",text)
        self.assertNotIn("NOT_A_LABEL",text)
        self.assertNotIn("<think>",text)
        self.assertEqual(text.count("<|im_end|>"),2)
    def test_tool_result_never_target(self):
        r=self.row();r["assistant_targets"]=[3,4];self.rehash(r)
        with self.assertRaises(DistillationError):self.encode(r)
    def test_wrong_arguments_order_receipt_rejected(self):
        for field in ("arg","order","receipt","unknown_tool","control"):
            r=self.row()
            if field=="arg":r["messages"][2]["tool_calls"][0]["function"]["arguments"]["limit"]="2"
            elif field=="order":r["messages"][3]["tool_call_id"]="other"
            elif field=="receipt":r["tool_receipts"][0]["result_digest"]="0"*64
            elif field=="unknown_tool":r["messages"][2]["tool_calls"][0]["function"]["name"]="other"
            else:r["messages"][3]["content"]="<tool_call>"
            self.rehash(r)
            with self.subTest(field=field),self.assertRaises(DistillationError):self.encode(r)
    def test_no_truncation(self):
        with self.assertRaisesRegex(DistillationError,"SEQUENCE_BUDGET_EXCEEDED"):
            self.encode(self.row(),16)
    def test_prior_call_not_selected(self):
        r=self.row();r["assistant_targets"]=[4];self.rehash(r)
        _,_,ids,labels=self.encode(r)
        self.assertEqual(self.tok.decode([x for x in labels if x!=-100],skip_special_tokens=False),
                         "Verified.<|im_end|>")
    def test_parallel_calls_receipt_order(self):
        from copy import deepcopy
        r=self.row();c=deepcopy(r["messages"][2]["tool_calls"][0]);c["id"]="call2"
        c["function"]["arguments"]["sample_id"]="fixture-2";r["messages"][2]["tool_calls"].append(c)
        result=deepcopy(r["messages"][3]);result["tool_call_id"]="call2";result["content"]='{"status":"second"}'
        r["messages"].insert(4,result);r["assistant_targets"]=[2,5]
        r["tool_receipts"].append({"call_id":"call2","call_digest":digest(c),"result_digest":digest(result),
            "schema_digest":digest(r["tools"][0]["function"]),"evidence_ref":"fixture-only-2"})
        self.rehash(r);_,_,ids,labels=self.encode(r)
        text=self.tok.decode([x for x in labels if x!=-100],skip_special_tokens=False)
        self.assertIn("fixture-2",text);self.assertNotIn('{"status":"second"}',text)
