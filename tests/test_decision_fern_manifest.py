"""Actual pinned Fern filesystem preflight; no weights/model load or torch."""
import json
from pathlib import Path
import tempfile
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from runtime.decision_fern import FILES, REPO, REVISION, inspect_candidate
from runtime.qwen_distillation import MODEL, file_digest


class FernManifestClosureTests(unittest.TestCase):
    def make_candidate(self, root):
        # Original approved manifest enumerates these exact flat files.
        # Synthetic fixture bytes only; no real model or teacher is used.
        for name in FILES:
            p = root / name
            if name == 'config.json':
                p.write_text(json.dumps({'model_type':'qwen3_5_text',
                    'architectures':['Qwen3_5ForCausalLM']}), encoding='utf-8')
            else:
                p.write_bytes(('fixture:'+name).encode())
        m={'repo':REPO,'revision':REVISION,'base':MODEL,
           'scope':'PUBLIC_COMPARISON_NOT_ADOPTED','license':'apache-2.0',
           'teacher':'DeepSeek-V4-Flash','usage':'personal_noncommercial_only_pending_data_rights',
           'sha256':{n:file_digest(root/n) for n in sorted(FILES)}}
        p=root/'public-candidate-manifest.json'
        p.write_text(json.dumps(m), encoding='utf-8')
        return m,file_digest(p)

    def test_exact_existing_flat_manifest_contract_unchanged(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);manifest,pin=self.make_candidate(root)
            self.assertEqual(inspect_candidate(root,pin),manifest)
            with self.assertRaisesRegex(ValueError,'MANIFEST_INVALID'):
                inspect_candidate(root,'0'*64)
            (root/'tokenizer.json').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'ARTIFACT_INVALID'):
                inspect_candidate(root,pin)

    def test_unbound_real_loader_visible_files_are_not_manifest_qualified(self):
        for extra in ('added_tokens.json','model.safetensors.index.json','chat_template.json'):
            with self.subTest(extra=extra),tempfile.TemporaryDirectory() as td:
                root=Path(td);_,pin=self.make_candidate(root)
                # Real, unlisted file, while every listed hash stays exact.
                (root/extra).write_text('{}',encoding='utf-8')
                with self.assertRaisesRegex(ValueError,'ARTIFACT_SET_INVALID'):
                    inspect_candidate(root,pin)

    def test_unbound_nested_or_symlink_entries_are_not_qualified(self):
        for mode in ('dir','link'):
            with self.subTest(mode=mode),tempfile.TemporaryDirectory() as td:
                root=Path(td);_,pin=self.make_candidate(root)
                p=root/'unlisted'
                if mode=='dir':
                    p.mkdir();(p/'chat_template.jinja').write_text('fixture',encoding='utf-8')
                else:p.symlink_to(root/'tokenizer.json')
                with self.assertRaisesRegex(ValueError,'ARTIFACT_SET_INVALID'):
                    inspect_candidate(root,pin)

    def test_real_file_drift_during_hash_does_not_qualify(self):
        for change in ('unlisted','replace_with_same_bytes'):
            with self.subTest(change=change),tempfile.TemporaryDirectory() as td:
                root=Path(td);_,pin=self.make_candidate(root)
                def digest_then_change(path):
                    # Use the actual file digest; inject an actual filesystem
                    # change only after the last pinned manifest artifact read.
                    value=file_digest(path)
                    if path.name=='train_meta.json':
                        if change=='unlisted':
                            (root/'added_tokens.json').write_bytes(b'{}')
                        else:
                            original=(root/'tokenizer.json').read_bytes()
                            replacement=root/'temporary-fixture'
                            replacement.write_bytes(original)
                            replacement.replace(root/'tokenizer.json')
                    return value
                with patch('runtime.decision_fern.file_digest',side_effect=digest_then_change):
                    with self.assertRaisesRegex(ValueError,'ARTIFACT_(SET_INVALID|CHANGED)'):
                        inspect_candidate(root,pin)

    def test_scripted_local_loader_boundary_detects_changed_inputs(self):
        # Only the boundary is scripted: no PyTorch, HF or model loading.
        # Actual filesystem and inspect_candidate run unchanged.
        from runtime.decision_fern import load_candidate
        for drift in (False,True):
            with self.subTest(drift=drift),tempfile.TemporaryDirectory() as td:
                root=Path(td);_,pin=self.make_candidate(root)
                tok=SimpleNamespace(pad_token_id=1)
                model=SimpleNamespace(requires_grad_=lambda x:None,eval=lambda:None)
                calls=[]
                def tokenizer(path,**kwargs):
                    calls.append(("tokenizer",path,kwargs));return tok
                def loader(path,**kwargs):
                    calls.append(("model",path,kwargs))
                    if drift:(root/'model.safetensors.index.json').write_bytes(b'{}')
                    return model,{}
                modules={'torch':SimpleNamespace(set_num_threads=lambda n:None,bfloat16=object()),
                   'transformers':SimpleNamespace(AutoTokenizer=SimpleNamespace(from_pretrained=tokenizer),
                      AutoModelForCausalLM=SimpleNamespace(from_pretrained=loader))}
                with patch.dict(sys.modules,modules):
                    if drift:
                        with self.assertRaisesRegex(ValueError,'ARTIFACT_SET_INVALID|ARTIFACT_CHANGED'):
                            load_candidate(root,expected_manifest_sha256=pin,fence=lambda:True)
                    else:
                        t,m,identity=load_candidate(root,expected_manifest_sha256=pin,fence=lambda:True)
                        self.assertIs(t,tok);self.assertIs(m,model)
                        self.assertEqual(identity['scope'],'PUBLIC_COMPARISON_NOT_ADOPTED')
                self.assertEqual([c[0] for c in calls],['tokenizer','model'])
                self.assertTrue(all(c[2]['local_files_only'] is True and c[2]['trust_remote_code'] is False for c in calls))
                self.assertIs(calls[1][2]['use_safetensors'],True)

if __name__=='__main__':unittest.main()
