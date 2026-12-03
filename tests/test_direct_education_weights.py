import unittest
from unittest.mock import patch
from runtime.training_owner_worker import latest_direct_trained_run,native_sft_first_pass_complete
from runtime.model_gate import AdmissionError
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
