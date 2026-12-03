import unittest
from runtime.qwen_distillation import (MODEL, CODER_MODEL, DIRECT_NATIVE_SCHEMA,
    validate_examples, read_verified_batch, digest, DistillationError)

class DirectNativePairTests(unittest.TestCase):
    def row(self,model=MODEL):
        return {"schema":DIRECT_NATIVE_SCHEMA,"dataset_version":"direct-native-test",
                "student_model":model,"source_locator":{"repo":"Banaxi-Tech/Deepseek-V4-Reasoning-Code-2500",
                "revision":"4fe95cc9ffb21c820d22f162f94c232d57e48a62","file":"train.csv",
                "file_sha256":"a"*64,"row_index":0,"source_row_sha256":"b"*64,"split":"train"},
                "teacher_model":"deepseek-v4","messages":[{"role":"user","content":"  question  "},
                {"role":"assistant","content":"\n<think>reason</think>\nanswer  "}]}
    def test_original_pair_without_registered_asset(self):
        for model in (MODEL,CODER_MODEL):
            row=self.row(model)
            result=read_verified_batch(lambda _: [row],row["dataset_version"],model)[0]
            self.assertEqual(result[0],"native-"+digest(row["source_locator"]))
            self.assertEqual(result[1],digest(row))
            self.assertEqual(result[2],row["messages"])
            self.assertTrue(result[3]["direct_original"])
            self.assertNotIn("source_asset_id",row)
            self.assertNotIn("verifier_digest",row)
    def test_wrong_version_duplicate_and_split_are_rejected(self):
        row=self.row()
        with self.assertRaises(DistillationError):
            read_verified_batch(lambda _: [row],"direct-native-other")
        with self.assertRaises(DistillationError):
            validate_examples([row,row])
        with self.assertRaises(DistillationError):
            validate_examples([{**row,"source_locator":{**row["source_locator"],"split":"test"}}])
