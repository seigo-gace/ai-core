import json
from pathlib import Path
import tempfile
import unittest

import torch
from safetensors.torch import save_file
from runtime.decision_artifacts import (FILES, SCHEMA, apply_base_adapter, read_candidate,
                                        load_decision_head)
from runtime.decision_distillation import DecisionHead
from runtime.qwen_distillation import MODEL, file_digest
from runtime.third_party.trainjev.modeling import VERBALIZER_IDS


class DecisionArtifactTests(unittest.TestCase):
    def test_reject_wrong_prior_identity_before_model_load(self):
        with self.assertRaisesRegex(ValueError, "BASE_ADAPTER_IDENTITY"):
            apply_base_adapter(object(), object(), revision="a"*40, fence=lambda:None)

    def test_roundtrip_and_tamper_detection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rev = "a"*40
            (root / FILES[0]).write_text(json.dumps({"base_model_name_or_path":MODEL,"revision":rev}))
            save_file({"lora":torch.ones(1)}, str(root / FILES[1]))
            weight = torch.ones(24, 8)
            save_file({"weight":weight,"bias":torch.zeros(24)}, str(root / FILES[2]))
            manifest = {"schema":SCHEMA,"model":MODEL,"revision":rev,
                        "base_manifest_sha256":"b"*64,"base_adapter_sha256":None,
                        "verbalizer_ids":VERBALIZER_IDS,"production_adopted":False,
                        "artifact_sha256":{n:file_digest(root/n) for n in FILES}}
            m = root / "decision-result.json"
            m.write_text(json.dumps(manifest))
            kwargs = dict(expected_manifest_sha256=file_digest(m),revision=rev,base_manifest_sha256="b"*64)
            readback, _ = read_candidate(root, **kwargs)
            head = DecisionHead(torch.zeros_like(weight))
            load_decision_head(head, root, readback)
            self.assertTrue(torch.equal(head.weight, weight))
            with self.assertRaisesRegex(ValueError, "IDENTITY_MISMATCH"):
                read_candidate(root, **kwargs, base_adapter_sha256="c"*64)
            save_file({"weight":weight*2,"bias":torch.zeros(24)}, str(root / FILES[2]))
            with self.assertRaisesRegex(ValueError, "IDENTITY_MISMATCH"):
                read_candidate(root, **kwargs)
            with self.assertRaisesRegex(ValueError, "ARTIFACT_MISMATCH"):
                load_decision_head(head, root, readback)


if __name__ == "__main__":
    unittest.main()
