import unittest
from unittest.mock import patch
from runtime.training_owner_worker import latest_direct_trained_run,native_sft_first_pass_complete
from runtime.model_gate import AdmissionError
from runtime.training_owner_worker import validate_native_education_weight
class DirectEducationWeightsTests(unittest.TestCase):
    def test_latest_same_model_not_old_live_or_other_model(self):
        j={"state":"RELEASED","completed_runs":{"legacy":{"generation":1,"model":"qwen35"},
             "direct-native-first":{"generation":2,"model":"qwen35"},
             "direct-native-last":{"generation":3,"model":"qwen35"},
             "direct-native-coder":{"generation":4,"model":"coder"}}}
        with patch("runtime.training_writer.read_record",return_value=j):
            self.assertEqual(latest_direct_trained_run("/unused","qwen35","direct-native-first"),"direct-native-last")
            with self.assertRaises(AdmissionError):
                latest_direct_trained_run("/unused","qwen35","legacy")
            with self.assertRaises(AdmissionError):
                latest_direct_trained_run("/unused","coder","direct-native-first")

    def test_optional_decision_does_not_block_second_stage(self):
        decision={"dataset_version":"direct-native-decision-fixture","target_model":"Qwen/Qwen3.5-4B",
                  "dev_holdout_digest":"a"*64,"memory_reservation_bytes":24*1024**3,
                  "previous_version":None,"objective":"decision-v1","run_id":"decision-fixture"}
        self.assertTrue(native_sft_first_pass_complete(None))
        self.assertTrue(native_sft_first_pass_complete(decision))
        for bad in ({"dataset_version":"direct-native-fixture"},{**decision,"run_id":"direct-native-fixture"},
                    {**decision,"objective":"sft"},{**decision,"dev_holdout_digest":"invalid"}):
            self.assertFalse(native_sft_first_pass_complete(bad))

    def test_direct_education_requires_trained_not_live_or_decision_weights(self):
        source={"schema":"gace.direct-native-review/v1","dataset_version":"direct-native-first","review_sha256":"a"*64}
        model="Qwen/Qwen3.5-4B"
        binding={"run_id":source["dataset_version"],"dataset_version":source["dataset_version"],
                 "target_model":model,"review_sha256":source["review_sha256"]}
        weight={"schema":"gace.ai-core.inference-weight/v1","gate_model":"qwen35","model_id":model,
                "status":"NOT_VERIFIED","training_run_id":"direct-native-last",
                "trained_binding_digest":"b"*64,"artifact_sha256":"c"*64}
        record={"binding":binding,"weight_identity":weight}
        validate_native_education_weight(source,record,"qwen35")
        for bad in ({**weight,"training_run_id":"legacy"},{**weight,"training_run_id":"direct-native-decision-fixture"},
                    {**weight,"artifact_sha256":"invalid"},{**weight,"model_id":"Qwen/Qwen2.5-Coder-7B-Instruct"}):
            with self.assertRaises(AdmissionError):
                validate_native_education_weight(source,{**record,"weight_identity":bad},"qwen35")
        with self.assertRaises(AdmissionError):
            validate_native_education_weight(source,{**record,"binding":{**binding,"run_id":"direct-native-other"}},"qwen35")
