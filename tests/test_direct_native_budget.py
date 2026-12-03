import unittest
from unittest.mock import patch,Mock
from runtime import training_job
from runtime.model_gate import AdmissionError
class DirectNativeBudgetTests(unittest.TestCase):
    def test_source_sequence_not_truncated(self):
        with patch("transformers.AutoTokenizer.from_pretrained",return_value=Mock()), \
             patch("runtime.qwen_distillation.native_pair_tokens",return_value=([1]*3073,[-100]*3073)), \
             patch("runtime.qwen_distillation.completion_tokens",return_value=([1]*300,[1]*300)):
            row=("case","a"*64,[],{"direct_original":True})
            self.assertEqual(training_job.direct_native_sequence_budget("fixture",[row],[("dev","b"*64,[])],training_job.MODEL),3328)
    def test_only_direct_can_change_sequence_budget(self):
        params={**training_job.INITIAL_SFT_PARAMS,"max_length":4096}
        training_job.validate_sft_params("/unused","qwen35",params,direct=True)
        with self.assertRaises(AdmissionError):
            training_job.validate_sft_params("/unused","qwen35",params)
        with self.assertRaises(AdmissionError):
            training_job.validate_sft_params("/unused","qwen35",{**params,"max_length":8193},direct=True)
