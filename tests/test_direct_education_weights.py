import unittest
from unittest.mock import patch
from runtime.training_owner_worker import latest_direct_trained_run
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
