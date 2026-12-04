import json,unittest
from runtime.qwen_distillation import MODEL,digest,validate_examples,DIRECT_DECISION_SCHEMA,DECIDER_REVISION,is_teacher_derived,encode_example,DistillationError
from runtime.decision_data import project_rows
class PublicDeciderTests(unittest.TestCase):
    def row(self):
        original={"state":{"task":"check original"},"questions":[
            {"type":"choice","instructions":"which","criteria":{"A":"first","B":"second"},"answer":"B","teacher_ok":True,"teacher_p":.8},
            {"type":"noul","instructions":"ready?","criteria":{"true":"ready"},"answer":True,"teacher_ok":False},
            {"type":"score","instructions":"rate","criteria":["a","b","c"],"answer":2}]}
        return {"schema":DIRECT_DECISION_SCHEMA,"dataset_version":"direct-native-decision-fixture","student_model":MODEL,
                "teacher_model":"Qwen/Qwen3.5-27B","source_locator":{"repo":"Mapika/decider","revision":DECIDER_REVISION,
                "file":"teacher_data/custom_questions.jsonl","file_sha256":"a"*64,"row_index":0,"source_row_sha256":digest(original),"split":"train"},
                "original":original,"messages":[{"role":"user","content":"original questions"},{"role":"assistant","content":"original labels"}]}
    def test_decision_only_exact_source_and_soft_provenance(self):
        row=self.row();norm=validate_examples([row]);self.assertTrue(is_teacher_derived(row))
        decisions,skipped=project_rows([row],norm)
        self.assertEqual(len(decisions),2);self.assertEqual(decisions[0]["row"]["options"],["A","B"])
        self.assertAlmostEqual(decisions[0]["row"]["target"][1],.8)
        self.assertEqual(decisions[0]["target_provenance"],"approximate_uniform_remainder")
        self.assertEqual(decisions[0]["row"]["state"]["candidate_descriptions"],row["original"]["questions"][0]["criteria"])
        self.assertEqual([r["reason"] for r in skipped],["TEACHER_DISAGREED"])
        self.assertEqual(decisions[1]["row"]["target"],[0,0,1])
        self.assertEqual(decisions[1]["row"]["options"],["0","1","2"])
        self.assertEqual(decisions[1]["row"]["state"]["levels"],["a","b","c"])
        with self.assertRaisesRegex(DistillationError,"DECISION_ONLY_SOURCE"):
            encode_example(None,norm[0],2048,"",{},MODEL)
    def test_modified_original_and_wrong_teacher_rejected(self):
        row=self.row();row["original"]["state"]="modified"
        with self.assertRaises(DistillationError):validate_examples([row])
        row=self.row();row["teacher_model"]="deepseek-v4"
        with self.assertRaises(DistillationError):validate_examples([row])

    def test_sargedev_full_distribution_and_exact_source(self):
        from runtime.qwen_distillation import SARGEDEV_REPO,SARGEDEV_REVISION,SARGEDEV_TRAIN_SHA256
        original={"id":"x","kind":"noul","state":"exact","question":"ready?","options":["false","true"],"target":[.13,.87],"domain":"test","family":"technical","source":"yuri_v3"}
        encode=lambda x:json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(",",":"))
        row={"schema":DIRECT_DECISION_SCHEMA,"dataset_version":"direct-native-decision-fixture","student_model":MODEL,"teacher_model":"Jev/1.13",
             "source_locator":{"repo":SARGEDEV_REPO,"revision":SARGEDEV_REVISION,"file":"train.jsonl","file_sha256":SARGEDEV_TRAIN_SHA256,"row_index":1,"source_row_sha256":digest(original),"split":"train"},
             "original":original,"messages":[{"role":"user","content":encode({k:original[k] for k in ("kind","state","question","options")})},{"role":"assistant","content":encode({"target":original["target"]})}]}
        norm=validate_examples([row]);decisions,skipped=project_rows([row],norm)
        self.assertFalse(skipped)
        self.assertEqual(decisions[0]["row"]["target"],[.13,.87])
        self.assertEqual(decisions[0]["target_provenance"],"original_full_distribution")
        with self.assertRaisesRegex(DistillationError,"DECISION_ONLY_SOURCE"):encode_example(None,norm[0],2048,"",{},MODEL)
        with self.assertRaises(DistillationError):validate_examples([{**row,"teacher_model":"deepseek"}])
        with self.assertRaises(DistillationError):validate_examples([{**row,"source_locator":{**row["source_locator"],"file":"test_set_30k.jsonl"}}])
        with self.assertRaises(DistillationError):validate_examples([{**row,"messages":[row["messages"][0],{"role":"assistant","content":'{"target":[0,1]}'}]}])
