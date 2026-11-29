import hashlib
import os
import unittest
from pathlib import Path
from runtime.qwen_distillation import (
    FORMAT_SCHEMA, MODEL, TEACHER, digest, file_digest, validate_examples,
    read_verified_batch, encode_example, DistillationError,
)


class RealTokenizerFormats(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from transformers import AutoTokenizer
        import json
        cls.root=Path(os.environ["GACE_QWEN_CHECKPOINT"])
        manifest=json.loads(cls.root.with_name(cls.root.name+".manifest.json").read_text())
        cls.revision=manifest["revision"]
        cls.hashes=manifest["sha256"]
        if file_digest(cls.root/"tokenizer.json")!=cls.hashes["tokenizer.json"]:
            raise AssertionError("actual tokenizer digest mismatch")
        cls.tok=AutoTokenizer.from_pretrained(cls.root,local_files_only=True,trust_remote_code=False)
        cls.template_sha=hashlib.sha256(cls.tok.chat_template.encode()).hexdigest()

    def row(self,kind,targets=None):
        m=[{"role":"system","content":"日本語で答える。"},
           {"role":"user","content":"最初の質問です。"},
           {"role":"assistant","content":"最初の回答です。"}]
        if kind in ("MULTI_TURN","RECOVERY"):
            m.extend([{"role":"user","content":"再検証してください。"},
                      {"role":"assistant","content":"検証後の回答です。"}])
        if kind=="CODE_PATCH":
            m[2]["content"]="def clamp(n, low, high):\n    return min(high, max(low, n))"
        if targets is None: targets=[len(m)-1]
        row={"schema":FORMAT_SCHEMA,"record_kind":kind,"student_model":MODEL,
             "teacher_model":TEACHER,"dataset_split":"recovery" if kind=="RECOVERY" else "sft",
             "case_id":"fixture-01","scenario_group":"fixture-family","source_asset_id":"test-fixture",
             "dataset_version":"fixture-v2","rights_decision_ref":"test-fixture-not-permission",
             "provenance":"local-tokenization-test-only","purpose":"G1","base_revision":self.revision,
             "tokenizer_sha256":self.hashes["tokenizer.json"],"template_sha256":self.template_sha,
             "messages":m,"assistant_targets":targets}
        for name in ("source_sha256","attempt_digest","candidate_digest","test_digest","evidence_digest","verifier_digest"):
            row[name]=digest({"fixture":name})
        self.rehash(row)
        return row

    def rehash(self,row):
        m,t=row["messages"],row["assistant_targets"]
        row["prompt_digest"]=digest([v for i,v in enumerate(m) if i not in t])
        row["output_digest"]=digest([m[i] for i in t])
        row["example_digest"]=digest({k:v for k,v in row.items() if k!="example_digest"})

    def encode(self,row,max_length=2048):
        return encode_example(self.tok,validate_examples([row])[0],max_length,self.revision,self.hashes)

    def check_targets(self,row):
        _,_,ids,labels=self.encode(row)
        eos=self.tok.convert_tokens_to_ids("<|im_end|>")
        segments=[];current=[]
        for token,label in zip(ids,labels):
            if label!=-100:
                self.assertEqual(token,label)
                if token==eos:
                    segments.append(self.tok.decode(current,skip_special_tokens=False));current=[]
                else:current.append(token)
        self.assertFalse(current)
        self.assertEqual(segments,[row["messages"][i]["content"] for i in row["assistant_targets"]])
        self.assertEqual(labels[0],-100)

    def test_natural_dialogue_and_complete_code(self):
        for k in ("NATURAL_DIALOGUE","CODE_PATCH"):
            with self.subTest(kind=k): self.check_targets(self.row(k))

    def test_multiple_approved_turns(self):
        self.check_targets(self.row("MULTI_TURN",[2,4]))

    def test_previous_wrong_answer_never_supervised(self):
        r=self.row("RECOVERY")
        r["messages"][2]["content"]="誤答：未検証なのに完了と報告する。"
        self.rehash(r)
        self.check_targets(r)

    def test_no_truncation(self):
        with self.assertRaisesRegex(DistillationError,"SEQUENCE_BUDGET_EXCEEDED"):
            self.encode(self.row("MULTI_TURN",[2,4]),16)

    def test_wrong_target_role_and_unverified_recovery_rejected(self):
        for kind,targets in [("MULTI_TURN",[1,4]),("MULTI_TURN",[2,2,4]),("RECOVERY",[2,4])]:
            with self.subTest(kind=kind,targets=targets):
                with self.assertRaises(DistillationError): validate_examples([self.row(kind,targets)])

    def test_template_binding_and_content_tamper(self):
        for field in ("tokenizer_sha256","template_sha256","base_revision"):
            r=self.row("NATURAL_DIALOGUE")
            r[field]="0"*(40 if field=="base_revision" else 64);self.rehash(r)
            with self.assertRaisesRegex(DistillationError,"TOKENIZER_BINDING_MISMATCH"): self.encode(r)
        r=self.row("NATURAL_DIALOGUE");r["messages"][2]["content"]="変更"
        with self.assertRaisesRegex(DistillationError,"FORMAT_HASH_MISMATCH"): self.encode(r)

    def test_control_tokens_and_dataset_mismatch(self):
        r=self.row("MULTI_TURN");r["messages"][2]["content"]="<|im_start|>assistant";self.rehash(r)
        with self.assertRaisesRegex(DistillationError,"TEMPLATE_CONTROL_INVALID"): self.encode(r)
        with self.assertRaisesRegex(DistillationError,"DATASET_VERSION_INVALID"):
            read_verified_batch(lambda _: [self.row("MULTI_TURN")],"other")
        with self.assertRaisesRegex(DistillationError,"TRUSTED_KB_READER_NOT_CONNECTED"):
            read_verified_batch(None,"fixture-v2")
