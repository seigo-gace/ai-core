import json
import unittest
from unittest.mock import patch
from runtime.decision_job import FIXED, dev_projection, validate_params, partition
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
        with patch("runtime.decision_job.prepare_batch",side_effect=lambda tok,rows,**k:(rows,[[1]*1100])):
            result=partition(None,rows,{"max_length":2048,"max_batch_tokens":2048})
        self.assertEqual([r["state"] for batch in result for r in batch],[str(i) for i in range(20)])
        self.assertTrue(all(len(b)==1 for b in result))

if __name__=="__main__":
    unittest.main()
