import json
from pathlib import Path
import tempfile
import unittest
import torch
from runtime.decision_public import inspect_public_candidate, read_public_head, REPO
from runtime.qwen_distillation import MODEL, file_digest
from runtime.third_party.trainjev.modeling import VERBALIZER_IDS

class PublicDecisionTests(unittest.TestCase):
    def test_safe_head_and_pinned_file_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/"adapter_config.json").write_text(json.dumps({"base_model_name_or_path":MODEL,"revision":None}))
            (root/"adapter_model.safetensors").write_bytes(b"test")
            torch.save({"weight":torch.ones(24,8),"bias":torch.zeros(24),
                        "verbalizer_ids":VERBALIZER_IDS},root/"head.pt")
            files=["adapter_config.json","adapter_model.safetensors","head.pt"]
            m={"repo":REPO,"revision":"a"*40,"license":"apache-2.0","base_revision":None,
               "scope":"PUBLIC_COMPARISON_NOT_ADOPTED","sha256":{n:file_digest(root/n) for n in files}}
            p=root/"public-candidate-manifest.json";p.write_text(json.dumps(m))
            kw={"expected_manifest_sha256":file_digest(p),"expected_revision":"a"*40,"base_revision":"b"*40}
            manifest,status=inspect_public_candidate(root,**kw)
            self.assertEqual(status,"UPSTREAM_REVISION_UNSPECIFIED")
            w,b=read_public_head(root,manifest,8)
            self.assertEqual(tuple(w.shape),(24,8))
            with self.assertRaisesRegex(ValueError,"HEAD_INVALID"):
                read_public_head(root,manifest,9)
            (root/"adapter_model.safetensors").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError,"ARTIFACT_INVALID"):
                inspect_public_candidate(root,**kw)

if __name__=="__main__":
    unittest.main()
