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
    def test_only_original_row_budget_rejection_is_local_not_dev_or_template_failure(self):
        from runtime.qwen_distillation import DistillationError
        native=("case","a"*64,[],{"direct_original":True})
        dev=[("dev","b"*64,[])]
        for row,encoder in ((native,"native_pair_tokens"),
                            ((native[0],native[1],native[2],{**native[3],"trajectory_completion_start":1}),"native_trajectory_tokens")):
            with patch("transformers.AutoTokenizer.from_pretrained",return_value=Mock()), \
                 patch("runtime.qwen_distillation."+encoder,side_effect=DistillationError("DISTILLATION_SEQUENCE_BUDGET_EXCEEDED")):
                with self.assertRaises(training_job.NativeSequenceBudgetExceeded) as err:
                    training_job.direct_native_sequence_budget("fixture",[row],dev,training_job.MODEL)
                self.assertEqual(err.exception.status,422)
                self.assertEqual(err.exception.code,"TRAINING_DIRECT_NATIVE_ROW_OVER_BUDGET")
        with patch("transformers.AutoTokenizer.from_pretrained",return_value=Mock()), \
             patch("runtime.qwen_distillation.native_pair_tokens",return_value=([1,2],[1,2])), \
             patch("runtime.qwen_distillation.completion_tokens",side_effect=DistillationError("DISTILLATION_SEQUENCE_BUDGET_EXCEEDED")):
            with self.assertRaises(DistillationError):
                training_job.direct_native_sequence_budget("fixture",[native],dev,training_job.MODEL)
        with patch("transformers.AutoTokenizer.from_pretrained",return_value=Mock()), \
             patch("runtime.qwen_distillation.native_pair_tokens",side_effect=DistillationError("DISTILLATION_CHAT_TEMPLATE_MISMATCH")):
            with self.assertRaisesRegex(DistillationError,"CHAT_TEMPLATE_MISMATCH"):
                training_job.direct_native_sequence_budget("fixture",[native],dev,training_job.MODEL)

    def test_long_original_and_education_use_full_context(self):
        from runtime.qwen_distillation import NATIVE_CHUNKED_POSITIONS
        row=("case","a"*64,[],{"direct_original":True})
        dev=[("dev","b"*64,[])]
        with patch("transformers.AutoTokenizer.from_pretrained",return_value=Mock()), \
             patch("runtime.qwen_distillation.native_pair_tokens",return_value=([1]*9001,[-100]*9001)) as pair, \
             patch("runtime.qwen_distillation.completion_tokens",return_value=([1]*300,[1]*300)):
            self.assertEqual(training_job.direct_native_sequence_budget("fixture",[row],dev,training_job.MODEL,context_limit=16384),9216)
            self.assertEqual(pair.call_args.args[-1],16384)
        education=("case","a"*64,[],{"targets":[1]})
        with patch("transformers.AutoTokenizer.from_pretrained",return_value=Mock()), \
             patch("runtime.qwen_distillation.text_format_tokens",return_value=([1]*10001,[1]*10001)) as encode, \
             patch("runtime.qwen_distillation.completion_tokens",return_value=([1]*300,[1]*300)):
            self.assertEqual(training_job.direct_native_sequence_budget("fixture",[education],dev,training_job.MODEL,education=True,context_limit=16384),10240)
            self.assertEqual(encode.call_args.args[-2],16384)
        import tempfile,json,hashlib
        from pathlib import Path
        with tempfile.TemporaryDirectory() as root:
            base=Path(root)/"model"; base.mkdir()
            raw=json.dumps({"model_type":"qwen3_5","text_config":{"max_position_embeddings":16384}}).encode()
            (base/"config.json").write_bytes(raw)
            manifest={"sha256":{"config.json":hashlib.sha256(raw).hexdigest()}}
            base.with_name(base.name+".manifest.json").write_text(json.dumps(manifest))
            params={**training_job.INITIAL_SFT_PARAMS,"max_length":9216,"cpu_threads":3,"chunked_positions":NATIVE_CHUNKED_POSITIONS}
            with patch.object(training_job,"BASE",base):
                training_job.validate_sft_params("/unused","qwen35",params,direct=True)
                for bad in ({**params,"max_length":16385},{**params,"chunked_positions":64},{**params,"max_length":4096}):
                    with self.assertRaises(AdmissionError):
                        training_job.validate_sft_params("/unused","qwen35",bad,direct=True)
                with self.assertRaises(AdmissionError):
                    training_job.validate_sft_params("/unused","coder",params,direct=True)
                with self.assertRaises(AdmissionError):
                    training_job.validate_sft_params("/unused","qwen35",params)

    def test_only_direct_can_change_sequence_budget(self):
        params={**training_job.INITIAL_SFT_PARAMS,"max_length":4096}
        training_job.validate_sft_params("/unused","qwen35",params,direct=True)
        with self.assertRaises(AdmissionError):
            training_job.validate_sft_params("/unused","qwen35",params)
        with self.assertRaises(AdmissionError):
            training_job.validate_sft_params("/unused","qwen35",{**params,"max_length":8193},direct=True)

    def test_native_education_fast_path_is_scoped_and_preserves_legacy_params(self):
        from unittest.mock import patch
        prior={**training_job.INITIAL_SFT_PARAMS,"previous_adapter":"/unused/qwen35-formal-direct-native-first",
               "previous_adapter_sha256":{"adapter_config.json":"a"*64,"adapter_model.safetensors":"b"*64}}
        params={**prior,"cpu_threads":3,"max_length":4096}
        with patch.object(training_job,"native_prior_params",return_value=dict(prior)):
            training_job.validate_sft_params("/unused","qwen35",params,direct=True,education=True)
        fast={**params,"native_education_selective_logits":True}
        with patch.object(training_job,"native_prior_params",return_value=dict(prior)):
            training_job.validate_sft_params("/unused","qwen35",fast,direct=True,education=True)
        for invalid in ({**fast,"native_education_selective_logits":False},fast):
            with self.assertRaises(training_job.AdmissionError):
                training_job.validate_sft_params("/unused","qwen35",invalid,direct=True)

    def test_native_qwen_generation_accepts_three_threads_without_rebinding_existing_jobs(self):
        params={**training_job.INITIAL_SFT_PARAMS,"max_length":4096,"cpu_threads":3}
        training_job.validate_sft_params("/unused","qwen35",params,direct=True)
        training_job.validate_sft_params("/unused","qwen35",{**params,"cpu_threads":6},direct=True)
        for model,direct in (("coder",True),("qwen35",False)):
            with self.assertRaises(AdmissionError):
                training_job.validate_sft_params("/unused",model,params,direct=direct)
        with self.assertRaises(AdmissionError):
            training_job.validate_sft_params("/unused","qwen35",{**params,"cpu_threads":4},direct=True)
