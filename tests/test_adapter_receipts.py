import hashlib
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from runtime.adapter_receipts import (CandidateBinding,StageReceipt,ReceiptError,
                                      digest,inspect_acceptance,STAGES)

class AdapterReceiptTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        artifacts={}
        # Tiny synthetic file bytes exercise real hashing, not a trained model.
        for name in ("adapter_config.json","adapter_model.safetensors"):
            p=self.root/name;p.write_bytes(("fixture:"+name).encode())
            artifacts[name]=hashlib.sha256(p.read_bytes()).hexdigest()
        self.manifest={"schema":"gace.qwen-lora-result.v1","training_scope":"VERIFIED_KB_TEACHER",
            "model":"Qwen/Qwen3.5-4B","checkpoint_revision":"base-rev","dataset_version":"v1",
            "optimizer_steps":3,"supervised_tokens":10,"adapter_before_sha256":"a"*64,
            "adapter_after_sha256":"b"*64,"artifact_sha256":artifacts,
            "holdout_loss_after":0.1,"production_adopted":True}
        p=self.root/"training-result.json";p.write_text(json.dumps(self.manifest))
        self.binding=CandidateBinding("run-1",self.manifest["model"],"base-rev","v1",
            hashlib.sha256(p.read_bytes()).hexdigest(),digest(artifacts))
        self.now=10000

    def read(self,stage,binding,prev):
        owner={"HOLDOUT_PASSED":"independent-evaluator","LOADED":"model-loader",
               "ACTIVE":"runtime-owner","PROMOTED":"promotion-owner"}[stage]
        return StageReceipt(stage,binding.binding_digest,prev,owner,"c"*64,self.now,"PASS",
              "runtime-1" if stage!="HOLDOUT_PASSED" else "",
              binding.artifact_sha256 if stage!="HOLDOUT_PASSED" else "",
              "d"*64 if stage=="PROMOTED" else "","e"*64 if stage=="PROMOTED" else "")
    def run_read(self,reader):
        return inspect_acceptance(self.root,self.binding,reader,now=self.now,persisted=False)
    def test_training_loss_and_config_do_not_imply_any_other_receipt(self):
        out=self.run_read(lambda *args:None)
        self.assertEqual(out,dict(zip(STAGES,["PASS"]+["NOT_VERIFIED"]*4)))
    def test_all_stages_have_separate_owner_and_chain(self):
        self.assertEqual(self.run_read(self.read),dict.fromkeys(STAGES,"PASS"))
    def test_old_manifest_rejected(self):
        p=self.root/"training-result.json";p.write_text(json.dumps({**self.manifest,"dataset_version":"old"}))
        with self.assertRaisesRegex(ReceiptError,"MANIFEST_MISMATCH"):self.run_read(self.read)
    def test_artifact_hash_mismatch_rejected(self):
        (self.root/"adapter_model.safetensors").write_bytes(b"changed")
        with self.assertRaisesRegex(ReceiptError,"ARTIFACT_HASH_MISMATCH"):self.run_read(self.read)
    def test_load_failure_rejects_active_and_promotion(self):
        seen=[]
        def reader(s,b,p):
            seen.append(s);r=self.read(s,b,p)
            return replace(r,result="FAIL") if s=="LOADED" else r
        with self.assertRaisesRegex(ReceiptError,"LOADED_NOT_PASSED"):self.run_read(reader)
        self.assertEqual(seen,["HOLDOUT_PASSED","LOADED"])
    def test_config_only_activation_not_readback(self):
        def reader(s,b,p):
            return None if s=="ACTIVE" else self.read(s,b,p)
        self.assertEqual(self.run_read(reader)["ACTIVE"],"NOT_VERIFIED")
    def test_wrong_runtime_hash_and_stale_load_rejected(self):
        for changes,code in (({"runtime_artifact_sha256":"0"*64},"RUNTIME_ARTIFACT_MISMATCH"),
                             ({"observed_at":self.now-61},"RECEIPT_BINDING_INVALID")):
            with self.subTest(code=code):
                def reader(s,b,p):
                    r=self.read(s,b,p)
                    return replace(r,**changes) if s=="LOADED" else r
                with self.assertRaisesRegex(ReceiptError,code):self.run_read(reader)
    def test_wrong_predecessor_or_no_promotion_authorization(self):
        for stage,changes,code in (("ACTIVE",{"previous_digest":"0"*64},"RECEIPT_BINDING_INVALID"),
                                  ("PROMOTED",{"authorization_digest":""},"PROMOTION_EVIDENCE_MISSING")):
            def reader(s,b,p):
                r=self.read(s,b,p)
                return replace(r,**changes) if s==stage else r
            with self.assertRaisesRegex(ReceiptError,code):self.run_read(reader)

class FormalReceiptTests(unittest.TestCase):
    setUp=AdapterReceiptTests.setUp
    read=AdapterReceiptTests.read
    def publish(self,*,stale=False):
        from runtime.adapter_receipts import publish_trained_receipt
        from unittest.mock import Mock
        owner={"run_id":"run-1","writer_id":"writer-1","generation":3,"binding_sha256":"1"*64,
               "dispatch_request_id":"exec-1","dispatch_packet_digest":"2"*64,"dataset_digest":"3"*64,
               "holdout_digest":"4"*64,"checkpoint_manifest_sha256":"5"*64}
        self.manifest["owner_run_binding"]=owner
        (self.root/"training-result.json").write_text(json.dumps(self.manifest))
        self.fence=Mock(return_value=not stale)
        self.binding=publish_trained_receipt(self.root,self.manifest,owner,
                    {"writer_id":"writer-1","epoch":3,"assert_current":self.fence},now=self.now)
        return owner
    def test_legacy_files_never_formal_training_receipt(self):
        with self.assertRaisesRegex(ReceiptError,"TRAINED_RECEIPT_MISSING"):
            inspect_acceptance(self.root,self.binding,self.read,now=self.now)
    def test_stale_writer_cannot_publish_receipt(self):
        with self.assertRaisesRegex(ReceiptError,"WRITER_STALE"):self.publish(stale=True)
        self.assertFalse((self.root/"trained-receipt.json").exists())
    def test_formal_chain_is_durable_and_exact_replay_is_idempotent(self):
        self.publish()
        self.fence.assert_called_with("writer-1",3)
        result=inspect_acceptance(self.root,self.binding,self.read,now=self.now)
        self.assertEqual(result,dict.fromkeys(STAGES,"PASS"))
        files=sorted((self.root/"acceptance-receipts").glob("*.json"))
        self.assertEqual(len(files),4)
        before={f.name:f.read_bytes() for f in files}
        self.assertEqual(inspect_acceptance(self.root,self.binding,self.read,now=self.now),result)
        self.assertEqual(before,{f.name:f.read_bytes() for f in files})
        prev=json.loads((self.root/"trained-receipt.json").read_text())["receipt_digest"]
        rows={json.loads(f.read_text())["receipt"]["stage"]:json.loads(f.read_text()) for f in files}
        for stage in STAGES[1:]:
            self.assertEqual(rows[stage]["receipt"]["previous_digest"],prev)
            self.assertEqual(rows[stage]["binding"]["artifact_sha256"],self.binding.artifact_sha256)
            prev=rows[stage]["receipt_digest"]
    def test_formal_artifact_or_receipt_tamper_rejected(self):
        self.publish()
        p=self.root/"trained-receipt.json"
        original=p.read_bytes();r=json.loads(original);r["owner_binding"]["generation"]=9
        p.write_text(json.dumps(r))
        with self.assertRaisesRegex(ReceiptError,"OWNER_BINDING_INVALID"):
            inspect_acceptance(self.root,self.binding,self.read,now=self.now)
        p.write_bytes(original)
        (self.root/"adapter_model.safetensors").write_bytes(b"not same")
        with self.assertRaisesRegex(ReceiptError,"ARTIFACT_HASH_MISMATCH"):
            inspect_acceptance(self.root,self.binding,self.read,now=self.now)
    def test_missing_independent_owner_never_publishes_downstream_receipt(self):
        self.publish()
        result=inspect_acceptance(self.root,self.binding,lambda *_:None,now=self.now)
        self.assertEqual(result,dict(zip(STAGES,["PASS"]+["NOT_VERIFIED"]*4)))
        self.assertFalse((self.root/"acceptance-receipts").exists())


    def test_midchain_artifact_change_rejected_before_receipt_publish(self):
        self.publish()
        def tamper(stage,binding,previous):
            (self.root/"adapter_model.safetensors").write_bytes(b"tampered-after-read")
            return self.read(stage,binding,previous)
        with self.assertRaisesRegex(ReceiptError,"ARTIFACT_HASH_MISMATCH"):
            inspect_acceptance(self.root,self.binding,tamper)
        self.assertFalse((self.root/"acceptance-receipts").exists())


    def test_completed_training_consumption_binds_owner_and_rights(self):
        from runtime.adapter_receipts import read_completed_training_batch
        owner=self.publish()
        job={"packet_digest":owner["dispatch_packet_digest"],"binding_sha256":owner["binding_sha256"],
             "dataset_version":self.binding.dataset_version,"dataset_digest":owner["dataset_digest"],
             "dev_holdout_digest":owner["holdout_digest"],"checkpoint_manifest_sha256":owner["checkpoint_manifest_sha256"],
             "memory_reservation_bytes":1024,"params":{},"rights_receipt_sha256":"6"*64}
        def read(packet):
            self.assertEqual(packet,owner["dispatch_packet_digest"])
            return dict(job)
        receipt=read_completed_training_batch(self.root,self.binding,read,now=self.now)
        self.assertEqual(receipt["stage"],"TRAINED")
        self.assertEqual(receipt["rights_receipt_sha256"],job["rights_receipt_sha256"])
        self.assertEqual(receipt["consumption_digest"],digest({k:v for k,v in receipt.items() if k!="consumption_digest"}))
        self.assertEqual(receipt,read_completed_training_batch(self.root,self.binding,read,now=self.now))
        with self.assertRaisesRegex(ReceiptError,"CONSUMPTION_JOB_BINDING_INVALID"):
            read_completed_training_batch(self.root,self.binding,lambda _:dict(job,dataset_digest="0"*64),now=self.now)
        count=0
        def unstable(_):
            nonlocal count
            count+=1
            return dict(job,rights_receipt_sha256=("6" if count==1 else "7")*64)
        with self.assertRaisesRegex(ReceiptError,"CONSUMPTION_READBACK_CHANGED"):
            read_completed_training_batch(self.root,self.binding,unstable,now=self.now)
