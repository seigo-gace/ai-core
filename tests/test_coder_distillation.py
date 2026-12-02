import hashlib,os,unittest
from pathlib import Path
from runtime.qwen_distillation import (MODEL,CODER_MODEL,CODER_REVISION,digest,file_digest,
    validate_examples,read_verified_batch,encode_example,verify_checkpoint,DistillationError)
import test_qwen_training_formats as formats
import test_qwen_tool_trajectory as trajectory
class CoderFormats(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from transformers import AutoTokenizer
        cls.root=Path(os.environ["GACE_CODER_TOKENIZER"])
        cls.revision=CODER_REVISION
        cls.hashes={"tokenizer.json":file_digest(cls.root/"tokenizer.json")}
        assert cls.hashes["tokenizer.json"]=="c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539"
        cls.tok=AutoTokenizer.from_pretrained(cls.root,local_files_only=True,trust_remote_code=False)
        cls.template_sha=hashlib.sha256(cls.tok.chat_template.encode()).hexdigest()
        assert cls.template_sha=="cd8e9439f0570856fd70470bf8889ebd8b5d1107207f67a5efb46e342330527f"
    def row(self,kind,targets=None):
        r=formats.RealTokenizerFormats.row(self,kind,targets)
        r.update(student_model=CODER_MODEL,purpose="C3")
        self.rehash(r)
        return r
    def rehash(self,r):formats.RealTokenizerFormats.rehash(self,r)
    def encode(self,r,max_length=2048):
        return encode_example(self.tok,validate_examples([r],CODER_MODEL)[0],max_length,self.revision,self.hashes,CODER_MODEL)
    def test_code_multi_turn_recovery(self):
        for kind,targets in (("CODE_PATCH",None),("MULTI_TURN",[2,4]),("RECOVERY",[4])):
            r=self.row(kind,targets)
            _,_,ids,labels=self.encode(r)
            supervised=self.tok.decode([x for x in labels if x!=-100],skip_special_tokens=False)
            self.assertEqual(supervised,"".join(r["messages"][i]["content"]+"<|im_end|>" for i in r["assistant_targets"]))
    def test_direct_teacher_recovery_uses_only_exact_answer(self):
        r=self.row("CODE_PATCH")
        r.update(record_kind="RECOVERY",dataset_split="recovery",provenance="case_teacher_direct_verified")
        self.rehash(r)
        _,_,ids,labels=self.encode(r)
        supervised=self.tok.decode([x for x in labels if x!=-100],skip_special_tokens=False)
        self.assertEqual(supervised,r["messages"][2]["content"]+"<|im_end|>")
        r["provenance"]="case_teacher_verified"
        self.rehash(r)
        with self.assertRaisesRegex(DistillationError,"FORMAT_TURNS_INVALID"):
            self.encode(r)

    def test_local_verified_coder_targets(self):
        from runtime.qwen_distillation import LOCAL_VERIFIED_PROVENANCE
        r=self.row("RECOVERY",[4])
        r.update(teacher_model=None,provenance=LOCAL_VERIFIED_PROVENANCE)
        self.rehash(r)
        _,_,ids,labels=self.encode(r)
        self.assertEqual(self.tok.decode([x for x in labels if x!=-100],skip_special_tokens=False),
                         r["messages"][4]["content"]+"<|im_end|>")
        with self.assertRaises(DistillationError):
            validate_examples([r],MODEL)
        r["provenance"]="unknown"
        self.rehash(r)
        with self.assertRaisesRegex(DistillationError,"FORMAT_MODEL_SPLIT_INVALID"):
            self.encode(r)

    def test_cooperation_lineage_retained(self):
        r=self.row("COOPERATION");r.update(purpose="cooperation",handoff_lineage=digest("handoff-fixture"));self.rehash(r)
        norm=validate_examples([r],CODER_MODEL)[0]
        self.assertEqual(norm[3]["handoff_lineage"],r["handoff_lineage"]);self.encode(r)
        r.pop("handoff_lineage");self.rehash(r)
        with self.assertRaisesRegex(DistillationError,"LINEAGE_INVALID"):self.encode(r)
    def test_wrong_model_hash_and_truncation(self):
        r=self.row("CODE_PATCH")
        with self.assertRaises(DistillationError):validate_examples([r],MODEL)
        with self.assertRaises(DistillationError):self.encode(r,16)
        r["tokenizer_sha256"]="0"*64;self.rehash(r)
        with self.assertRaisesRegex(DistillationError,"TOKENIZER_BINDING"):self.encode(r)
    def test_tokenizer_only_checkpoint_never_admitted(self):
        import tempfile,shutil
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            for n in ("config.json","tokenizer.json","tokenizer_config.json"):
                shutil.copyfile(self.root/n,root/n)
            hashes={p.name:file_digest(p) for p in root.iterdir()}
            with self.assertRaisesRegex(DistillationError,"CHECKPOINT_FILES_INVALID"):
                verify_checkpoint(root,self.revision,hashes,CODER_MODEL)
    def test_tool_trajectory(self):
        # Existing structural fixture, rebind only the actual target model and tokenizer.
        r=self.row("CODE_PATCH")
        fixture=trajectory.ToolTrajectoryTests("test_actual_tool_and_answer_tokens_only")
        formats.RealTokenizerFormats.setUpClass()
        f=fixture.row()
        f.update(student_model=CODER_MODEL,purpose="C4",base_revision=self.revision,
                 tokenizer_sha256=self.hashes["tokenizer.json"],template_sha256=self.template_sha)
        fixture.rehash(f)
        _,_,ids,labels=self.encode(f)
        s=self.tok.decode([x for x in labels if x!=-100],skip_special_tokens=False)
        self.assertIn("inspect_sample",s);self.assertIn("Verified.",s)
        self.assertNotIn("NOT_A_LABEL",s);self.assertEqual(s.count("<|im_end|>"),2)
