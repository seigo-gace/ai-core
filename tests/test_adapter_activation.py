
import hashlib,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from runtime.model_gate import read_adapter_route,AdmissionError
from scripts.host_adapter_cutover import candidate_config

class RuntimeRouteTests(unittest.TestCase):
    def test_switching_route_blocks_inference(self):
        from runtime.training_writer import write_record
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d)
            self.assertIsNone(read_adapter_route(folder,"qwen35"))
            write_record(folder/"runtime-adapter-qwen35.json",
                {"schema":"gace.ai-core.runtime-route/v1","state":"SWITCHING","model":"qwen35"})
            with self.assertRaisesRegex(AdmissionError,"RECOVERY_REQUIRED"):
                read_adapter_route(folder,"qwen35")
            self.assertIsNone(read_adapter_route(folder,"coder"))
    def test_only_selected_compose_service_changed_and_old_mount_removed(self):
        old={"services":{"qwen35":{"command":["-m","base","--lora","/old"],
             "volumes":[{"target":"/models"},{"target":"/old"}]},
             "coder":{"command":["-m","other"],"volumes":[]}}}
        plan={"model":"qwen35","base_command":["-m","base"],"previous":{"backend_path":"/old"},
              "candidate":{"source_path":"/verified/file.gguf","backend_path":"/new"}}
        result=candidate_config(old,plan)
        self.assertEqual(result["services"]["coder"],old["services"]["coder"])
        self.assertEqual(result["services"]["qwen35"]["command"],["-m","base","--lora","/new"])
        self.assertEqual([v["target"] for v in result["services"]["qwen35"]["volumes"]],["/models","/new"])
        self.assertEqual(old["services"]["qwen35"]["command"],["-m","base","--lora","/old"])
    def test_changed_previous_command_rejected(self):
        with self.assertRaisesRegex(RuntimeError,"COMMAND_CHANGED"):
            candidate_config({"services":{"qwen35":{"command":["bad"],"volumes":[]}}},
                {"model":"qwen35","base_command":["-m","base"],"previous":None,
                 "candidate":{"source_path":"/verified/file.gguf","backend_path":"/new"}})

class IndependentOwnerEntryTests(unittest.TestCase):
    def test_missing_private_owner_cannot_evaluate_or_publish(self):
        from runtime.adapter_evaluation_owner import read_approval
        from runtime.model_gate import AdmissionError
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/"evaluation-owner"/"approvals").mkdir(parents=True,mode=0o700)
            from runtime.adapter_receipts import ReceiptError
            with self.assertRaisesRegex(ReceiptError,"APPROVAL_REQUIRED"):
                read_approval(root,"request-1","a"*64)
    def test_unknown_final_result_is_not_an_owner_rejection(self):
        from scripts.host_adapter_cutover import send,OwnerPhaseError,OutcomeUnknown
        from unittest.mock import Mock
        child=Mock()
        with patch("scripts.host_adapter_cutover.get",return_value={"phase":"unknown"}):
            with self.assertRaises(OutcomeUnknown):send(child,"final")
        with patch("scripts.host_adapter_cutover.get",return_value={"phase":"error"}):
            with self.assertRaises(OwnerPhaseError):send(child,"final")

    def test_prepared_packet_binds_both_configs(self):
        from runtime.adapter_activation import receive
        from io import StringIO
        from runtime.adapter_receipts import ReceiptError
        packet={"phase":"prepared","previous_config_sha256":"a"*64,"candidate_config_sha256":"b"*64}
        with patch("runtime.adapter_activation.sys.stdin",StringIO(json.dumps(packet)+"\n")):
            self.assertEqual(receive(),packet)
        with patch("runtime.adapter_activation.sys.stdin",StringIO('{"phase":"prepared"}\n')):
            with self.assertRaisesRegex(ReceiptError,"CONFIG_DIGEST_INVALID"):receive()

    def test_missing_promotion_evidence_refuses_live_route(self):
        from runtime.training_writer import write_record
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);h="a"*64
            route={"schema":"gace.ai-core.runtime-route/v1","state":"PROMOTED","model":"qwen35",
                   **{k:h for k in ("binding_digest","conversion_digest","peft_artifact_sha256",
                     "gguf_sha256","base_gguf_sha256","promotion_receipt_digest",
                     "authorization_digest","rollback_digest","runtime_id")},
                   "source_path":"/home/admin1/projects/ai-core/.ai-core/runs/qwen35-formal-case/runtime-"+h+".gguf",
                   "backend_path":"/runtime-adapter-"+h+".gguf"}
            write_record(root/"runtime-adapter-qwen35.json",route)
            with self.assertRaisesRegex(AdmissionError,"PROMOTION_EVIDENCE_INVALID"):
                read_adapter_route(root,"qwen35")

    def test_missing_target_during_known_switch_does_not_mask_other_failure(self):
        from runtime.training_writer import write_record
        from runtime.model_gate import ExistingContainerDriver
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);driver=ExistingContainerDriver("/tmp/unused");driver.adapter_folder=root
            write_record(root/"runtime-adapter-qwen35.json",
                {"schema":"gace.ai-core.runtime-route/v1","state":"SWITCHING","model":"qwen35"})
            with patch.object(driver,"_inspect",side_effect=AdmissionError(503,"EXISTING_CONTAINER_COMMAND_FAILED")),patch.object(driver,"_run",return_value=""):
                self.assertFalse(driver.running({"service":"qwen35"}))
                with self.assertRaises(AdmissionError):driver.running({"service":"coder"})
