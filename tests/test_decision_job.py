import json
import unittest
from unittest.mock import patch
from runtime.decision_job import FIXED, dev_projection, validate_params, partition, dev_score
from runtime.qwen_distillation import digest

def typed():
    return {"kind":"noul","state":"原文","question":"Verified?","options":["false","true"]}

class DecisionJobTests(unittest.TestCase):
    def test_independent_gold_preserves_system(self):
        messages=[{"role":"system","content":"Independent oracle context"},
                  {"role":"user","content":json.dumps(typed())},
                  {"role":"assistant","content":json.dumps({"answer":True})}]
        projected=dev_projection([["case",digest(messages),messages]])
        self.assertEqual(projected[0]["gold_index"],1)
        self.assertEqual(projected[0]["row"]["state"],{"system":messages[0]["content"],"state":"原文"})
        messages[-1]["content"]=json.dumps({"target":[.2,.8]})
        self.assertEqual(dev_projection([["case",digest(messages),messages]]),[])
    def test_decision_params_are_distinct_from_sft(self):
        p={**FIXED,"projection_digest":"a"*64,"dev_projection_digest":"b"*64,
           "max_length":2048,"max_batch_tokens":2048}
        validate_params(p)
        self.assertEqual(FIXED["dtype"],"bfloat16")
        # Previously pinned jobs must remain readable without rebinding.
        validate_params({**p,"dtype":"float32"})
        with self.assertRaises(ValueError):validate_params({**p,"dtype":"float16"})
        for bad in ({**p,"objective":"sft"},{**p,"max_batch_tokens":8192},{**p,"cpu_threads":12}):
            with self.assertRaises(ValueError):validate_params(bad)
    def test_predecessor_identity_is_bound_to_decision_params(self):
        p={**FIXED,"projection_digest":"a"*64,"dev_projection_digest":"b"*64,
           "max_length":2048,"max_batch_tokens":2048,
           "previous_decision":{"run_id":"decision-first","manifest_sha256":"c"*64}}
        validate_params(p)
        with self.assertRaisesRegex(ValueError,"PREDECESSOR_INVALID"):
            validate_params({**p,"previous_decision":{"run_id":"direct-native-sft","manifest_sha256":"c"*64}})

    def test_partition_keeps_order_and_budget(self):
        rows=[{"row":{**typed(),"state":str(i),"target":[0,1]}} for i in range(20)]
        with patch("runtime.decision_job.prepare_batch",side_effect=lambda tok,rows,**k:(rows,[[1]*1100 for _ in rows])):
            result=partition(None,rows,{"max_length":2048,"max_batch_tokens":2048})
        self.assertEqual([r["state"] for batch in result for r in batch],[str(i) for i in range(20)])
        self.assertTrue(all(len(b)==1 for b in result))

    def test_native_token_sizing_batches_without_changing_order(self):
        items=[{"row":{**typed(),"state":str(i),"target":[0,1]}} for i in range(257)]
        def encoded(tok,rows,**kwargs):
            self.assertEqual(kwargs["max_batch_tokens"],2048*len(rows))
            return rows,[[1]*(1000+int(r["state"])%2) for r in rows]
        with patch("runtime.decision_job.prepare_batch",side_effect=encoded) as prepare:
            batches=partition(None,items,{"max_length":2048,"max_batch_tokens":2048})
            self.assertEqual(prepare.call_count,3)
        self.assertEqual([r["state"] for b in batches for r in b],[str(i) for i in range(257)])
        self.assertTrue(all(len(b)<=2 for b in batches))

    def test_dev_score_batches_and_keeps_gold_out_of_inference(self):
        dev=[{"row":{**typed(),"state":str(i),"target":[0,1]},"gold_index":1}
             for i in range(5)]
        params={"max_length":2048,"max_batch_tokens":2048}
        calls=[]
        def predict(body,head,tok,rows,**kwargs):
            self.assertTrue(all(set(row)=={"kind","state","question","options"} for row in rows))
            calls.append([row["state"] for row in rows])
            return [[.25,.75] for row in rows]
        with patch("runtime.decision_job.prepare_batch",side_effect=lambda tok,rows,**k:(rows,[[1]*1000 for _ in rows])), patch("runtime.decision_job.predict_cpu",side_effect=predict):
            result=dev_score(None,None,None,dev,params,lambda:None)
        self.assertEqual(calls,[["0","1"],["2","3"],["4"]])
        self.assertEqual(result["cases"],5)
        self.assertEqual(result["gold_accuracy"],1.)
        with patch("runtime.decision_job.prepare_batch",side_effect=lambda tok,rows,**k:(rows,[[1]*1000 for _ in rows])), patch("runtime.decision_job.predict_cpu",return_value=[]):
            with self.assertRaisesRegex(ValueError,"PREDICTION_COUNT"):
                dev_score(None,None,None,dev,params,lambda:None)

if __name__=="__main__":
    unittest.main()
