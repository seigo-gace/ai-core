import dataclasses
import hashlib
import json
import os
from pathlib import Path
import stat
import tempfile
import unittest
from unittest.mock import patch

from runtime import model_gate
from runtime.gate_lease_migration import (OLD_KEYS, NEW_KEYS, JOURNAL, HANDOFF, WRITER,
    VerifiedOwnerCutover, canonical_four, migrate_gate_lease_journal_locked, zero_lease_layout)
from runtime.model_gate import AdmissionError, model_resource_lock
from runtime.training_owner import digest
from runtime.training_writer import SCHEMA
from runtime import training_job
import test_training_job as owner_tests

def sha(raw):return hashlib.sha256(raw).hexdigest()
def write(path,raw,mode=0o600):
    if path.exists():path.chmod(0o600)
    path.write_bytes(raw);path.chmod(mode)
def dump(value):return json.dumps(value,indent=2).encode()+b"\n"

class LeaseMigrationTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.folder=Path(self.tmp.name)
        self.lock=self.folder/"model-resource-v1.lock";write(self.lock,b"")
        st=self.lock.stat()
        self.writer={"schema":SCHEMA,"epoch":7,"generation":7,"writer_id":"writer-fixture",
                     "run_id":"run-fixture","model":"qwen35","binding_sha256":"a"*64,
                     "gate_instance":"gate-fixture","state":"FAILED","process_id":1,
                     "lock_device":st.st_dev,"lock_inode":st.st_ino}
        self.writer_raw=dump(self.writer);write(self.folder/WRITER,self.writer_raw)
        self.handoff=dump({"schema":1,"handoff":None});write(self.folder/HANDOFF,self.handoff)
        # Original formatting, key order and mode deliberately non-canonical.
        self.original=dump({"schema":1,"active":{m:0 for m in sorted(OLD_KEYS,reverse=True)}})
        write(self.folder/JOURNAL,self.original,0o400)
        self.calls=[]
        self.target_sha=sha(Path(model_gate.__file__).read_bytes())
        self.receipt={"schema":"gace.ai-core.failed-writer-retirement/v1",
            "state":"RETIRED_FAILED_FOR_MAINTENANCE","scope":"ABANDON_FAILED_TRAINING_FOR_MAINTENANCE",
            "binding":{**{k:self.writer[k] for k in ("generation","model","run_id","writer_id","binding_sha256")},"writer_sha256":sha(self.writer_raw),
                       **{k:"e"*64 for k in ("packet_digest","rights_receipt_sha256","original_approval_sha256","job_sha256","dispatch_sha256","launch_sha256","spawn_sha256","worker_log_sha256")}},
            "approval_sha256":"b"*64,"evidence_sha256":"c"*64,"decision_sha256":"d"*64}
        self.receipt["receipt_sha256"]=digest(self.receipt)
        # Synthetic schema cases exercise the cutover contract, not owner
        # retirement; the separate integration cases below use the real proof.
        verifier=patch("runtime.gate_lease_migration._read_failed_writer_retirement_locked",
                       side_effect=lambda *a,**kw:self.receipt)
        verifier.start();self.addCleanup(verifier.stop)

    def verify(self,folder,fd,obs):
        # Explicit isolated test double; not a production owner verifier.
        self.assertEqual(folder,self.folder)
        self.assertEqual(os.fstat(fd).st_ino,self.lock.stat().st_ino)
        self.calls.append(obs.direction)
        return VerifiedOwnerCutover(obs,"1"*64,"2"*64,"3"*64,self.target_sha,
                                   "4"*64,"5"*64,self.receipt,sha(self.original),0o400)

    def run_direction(self,direction,verify=None):
        with model_resource_lock(self.folder,exclusive=True) as fd:
            return migrate_gate_lease_journal_locked(self.folder,fd,direction=direction,
                    verify_owner_plan=self.verify if verify is None else verify)

    def exact_unchanged(self):
        self.assertEqual((self.folder/JOURNAL).read_bytes(),self.original)
        self.assertEqual(stat.S_IMODE((self.folder/JOURNAL).stat().st_mode),0o400)
        self.assertEqual((self.folder/WRITER).read_bytes(),self.writer_raw)
        self.assertEqual((self.folder/HANDOFF).read_bytes(),self.handoff)

    def backup(self):
        return self.folder/("active-leases-cutover-"+"1"*64+".json")

    def test_roundtrip_exact_bytes_mode_writer_and_handoff_preserved(self):
        original_lock=self.lock.stat().st_ino
        result=self.run_direction("MIGRATE")
        self.assertEqual(result["status"],"LEASE_JOURNAL_MIGRATED")
        self.assertFalse(result["deployment_authorized"])
        self.assertEqual((self.folder/JOURNAL).read_bytes(),canonical_four())
        self.assertEqual(stat.S_IMODE((self.folder/JOURNAL).stat().st_mode),0o600)
        backup=self.backup().read_bytes();self.assertEqual(stat.S_IMODE(self.backup().stat().st_mode),0o600)
        self.assertEqual(self.calls,["MIGRATE","MIGRATE"])
        with self.assertRaises(AdmissionError):self.run_direction("MIGRATE")
        result=self.run_direction("ROLLBACK")
        self.assertEqual(result["status"],"LEASE_JOURNAL_RESTORED")
        self.assertEqual(self.backup().read_bytes(),backup)
        self.assertEqual(self.lock.stat().st_ino,original_lock)
        self.assertEqual(self.calls,["MIGRATE","MIGRATE","ROLLBACK","ROLLBACK"])
        self.exact_unchanged()
        with self.assertRaises(AdmissionError):self.run_direction("ROLLBACK")
        self.exact_unchanged()

    def test_existing_coordinator_four_recovery_rejects_old_then_accepts_canonical_cutover(self):
        # Exact existing gate journal reader/persistence, no model driver call.
        class NoDriver:
            def __getattr__(self,name):raise AssertionError("unexpected model operation "+name)
        specs={m:{} for m in NEW_KEYS}
        c=model_gate.Coordinator(specs,NoDriver())
        with self.assertRaises(AdmissionError) as err:c.configure_recovery(self.folder)
        self.assertEqual(err.exception.code,"LEASE_JOURNAL_CORRUPT")
        self.exact_unchanged()
        self.run_direction("MIGRATE")
        c=model_gate.Coordinator(specs,NoDriver())
        c.configure_recovery(self.folder)
        self.assertEqual(c.orphaned,set())
        self.assertEqual(c.active,dict.fromkeys(NEW_KEYS,0))
        self.assertEqual((self.folder/JOURNAL).read_bytes(),canonical_four())
        self.assertEqual(stat.S_IMODE((self.folder/JOURNAL).stat().st_mode),0o600)
        self.run_direction("ROLLBACK")
        self.exact_unchanged()

    def test_literal_absent_handoff_is_verified_and_preserved_without_creation(self):
        (self.folder/HANDOFF).unlink()
        seen=[]
        def verify(*args):
            plan=self.verify(*args)
            seen.append((plan.observation.handoff_sha256,plan.observation.handoff_mode))
            return plan
        self.run_direction("MIGRATE",verify)
        self.assertFalse((self.folder/HANDOFF).exists())
        self.run_direction("ROLLBACK",verify)
        self.assertFalse((self.folder/HANDOFF).exists())
        self.assertEqual(seen,[(None,None)]*4)
        self.assertEqual((self.folder/JOURNAL).read_bytes(),self.original)
        self.assertEqual((self.folder/WRITER).read_bytes(),self.writer_raw)

    def test_second_verifier_backup_changed_no_journal_replace(self):
        def verify(*args):
            p=self.verify(*args)
            if len(self.calls)>1:
                self.backup().write_bytes(self.backup().read_bytes()+b"\n")
            return p
        with self.assertRaises(AdmissionError):self.run_direction("MIGRATE",verify)
        self.exact_unchanged()
        self.assertTrue(self.backup().exists())

    def test_nonzero_unknown_duplicate_bool_and_schema_rejected_pure(self):
        for v in [b'{"schema":1,"active":{"coder":0,"coder":0}}',
                  dump({"schema":True,"active":dict.fromkeys(OLD_KEYS,0)}),
                  dump({"schema":1,"active":{**dict.fromkeys(OLD_KEYS,0),"coder":False}}),
                  dump({"schema":1,"active":{**dict.fromkeys(OLD_KEYS,0),"coder":1}}),
                  dump({"schema":1,"active":{**dict.fromkeys(OLD_KEYS,0),"extra":0}}),
                  dump({"schema":1,"active":dict.fromkeys(NEW_KEYS,0),"extra":None})]:
            with self.subTest(raw=v),self.assertRaises(AdmissionError):zero_lease_layout(v)
        self.assertEqual(zero_lease_layout(self.original),"SIX")
        self.assertEqual(zero_lease_layout(canonical_four()),"FOUR")

    def test_pending_handoff_and_stop_or_dispatch_block_before_verifier(self):
        for file,raw in [(HANDOFF,dump({"schema":1,"handoff":{"pending":True}})),
                         ("training-stop-7.json",b"{}"),("training-dispatch-7.json",b"{}")]:
            with self.subTest(file=file):
                write(self.folder/file,raw)
                with self.assertRaises(AdmissionError):self.run_direction("MIGRATE")
                if file==HANDOFF:write(self.folder/file,self.handoff)
                else:(self.folder/file).unlink()
        self.assertEqual(self.calls,[]);self.assertFalse(self.backup().exists())
        self.exact_unchanged()

    def test_wrong_lock_busy_lock_unverified_plan_and_retirement_reject(self):
        other=self.folder/"unrelated.lock";write(other,b"")
        with other.open("r+b") as fd:
            with self.assertRaises(AdmissionError):migrate_gate_lease_journal_locked(self.folder,fd.fileno(),direction="MIGRATE",verify_owner_plan=self.verify)
        with model_resource_lock(self.folder) as held:
            with self.lock.open("r+b") as fd:
                with self.assertRaises(AdmissionError):migrate_gate_lease_journal_locked(self.folder,fd.fileno(),direction="MIGRATE",verify_owner_plan=self.verify)
        for verify in [lambda *_:True,
                       lambda *args:dataclasses.replace(self.verify(*args),legacy_absence_receipt_sha256="unknown"),
                       lambda *args:dataclasses.replace(self.verify(*args),new_gate_source_sha256="0"*64),
                       lambda *args:dataclasses.replace(self.verify(*args),retirement_receipt={**self.receipt,"state":"RELEASED"}),
                       lambda *args:dataclasses.replace(self.verify(*args),original_journal_sha256="0"*64)]:
            with self.assertRaises(AdmissionError):self.run_direction("MIGRATE",verify)
        self.assertFalse(self.backup().exists());self.exact_unchanged()

    def test_second_verifier_stale_after_private_backup_never_replace(self):
        def verify(*args):
            p=self.verify(*args)
            return dataclasses.replace(p,idle_receipt_sha256="6"*64) if len(self.calls)>1 else p
        with self.assertRaises(AdmissionError):self.run_direction("MIGRATE",verify)
        self.assertTrue(self.backup().is_file());self.exact_unchanged()
        initial=self.backup().read_bytes()
        # A fresh verified original with exact same bound private backup is
        # a known unapplied state, not blindly replaying an unknown mutation.
        self.run_direction("MIGRATE");self.assertEqual(self.backup().read_bytes(),initial)
        self.run_direction("ROLLBACK");self.exact_unchanged()

    def test_rollback_rejects_noncanonical_four_and_changed_backup(self):
        self.run_direction("MIGRATE")
        previous=self.backup().read_bytes()
        write(self.folder/JOURNAL,dump({"schema":1,"active":dict.fromkeys(NEW_KEYS,0)}),0o600)
        with self.assertRaises(AdmissionError):self.run_direction("ROLLBACK")
        self.assertEqual(self.backup().read_bytes(),previous)
        write(self.folder/JOURNAL,canonical_four(),0o600)
        bad=json.loads(previous);bad["original_journal_base64"]="eA=="
        write(self.backup(),dump(bad))
        with self.assertRaises(AdmissionError):self.run_direction("ROLLBACK")
        self.assertEqual((self.folder/JOURNAL).read_bytes(),canonical_four())
        write(self.backup(),previous);self.run_direction("ROLLBACK");self.exact_unchanged()

    def test_atomic_replace_failure_keeps_backup_and_original_no_automatic_retry(self):
        with patch("runtime.gate_lease_migration.os.replace",side_effect=OSError("fixture failure")):
            with self.assertRaises(AdmissionError) as err:self.run_direction("MIGRATE")
        self.assertEqual(err.exception.code,"LEASE_CUTOVER_WRITE_OUTCOME_UNKNOWN")
        self.assertTrue(self.backup().exists());self.exact_unchanged()

    def test_symlink_or_nonprivate_journal_and_writer_changed_fail_closed(self):
        target=self.folder/JOURNAL;alt=self.folder/"other"
        target.rename(alt);target.symlink_to(alt)
        with self.assertRaises(AdmissionError):self.run_direction("MIGRATE")
        target.unlink();alt.rename(target)
        target.chmod(0o644)
        with self.assertRaises(AdmissionError):self.run_direction("MIGRATE")
        target.chmod(0o400)
        changed={**self.writer,"state":"RELEASED"};write(self.folder/WRITER,dump(changed))
        with self.assertRaises(AdmissionError):self.run_direction("MIGRATE")
        write(self.folder/WRITER,self.writer_raw);self.exact_unchanged();self.assertFalse(self.backup().exists())

class ActualOwnerCutoverTests(unittest.TestCase):
    def setUp(self):
        self.owner=owner_tests.FormalJobTests()
        self.owner.setUp();self.addCleanup(self.owner.doCleanups)
        self.folder=self.owner.root
        self.args,self.writer_raw,self.evidence,self.approval=self.owner.make_failed_retirement()
        self.original=dump({"schema":1,"active":dict.fromkeys(sorted(OLD_KEYS),0)})
        write(self.folder/JOURNAL,self.original,0o400)
        self.target_sha=sha(Path(model_gate.__file__).read_bytes())
        self.receipt=training_job.retire_failed_writer(self.folder,**self.args)

    def run_cutover(self,direction,receipt=None):
        def verify(folder,fd,obs):
            return VerifiedOwnerCutover(obs,"1"*64,"2"*64,"3"*64,self.target_sha,
                "4"*64,"5"*64,self.receipt if receipt is None else receipt,sha(self.original),0o400)
        with model_resource_lock(self.folder,exclusive=True) as fd:
            return migrate_gate_lease_journal_locked(self.folder,fd,direction=direction,verify_owner_plan=verify)

    def test_existing_owner_receipt_exact_migration_and_reverse(self):
        prior={p:p.read_bytes() for p in self.folder.rglob("*") if p.is_file() and p.name!=JOURNAL}
        self.assertEqual(self.run_cutover("MIGRATE")["status"],"LEASE_JOURNAL_MIGRATED")
        self.assertEqual((self.folder/JOURNAL).read_bytes(),canonical_four())
        class NoDriver:
            def __getattr__(self,name):raise AssertionError("unexpected model operation "+name)
        gate=model_gate.Coordinator({m:{} for m in NEW_KEYS},NoDriver())
        gate.configure_recovery(self.folder)
        self.assertEqual(gate.active,dict.fromkeys(NEW_KEYS,0))
        self.assertEqual(self.run_cutover("ROLLBACK")["status"],"LEASE_JOURNAL_RESTORED")
        self.assertEqual((self.folder/JOURNAL).read_bytes(),self.original)
        self.assertEqual(stat.S_IMODE((self.folder/JOURNAL).stat().st_mode),0o400)
        self.assertTrue(all(p.read_bytes()==raw for p,raw in prior.items()))

    def test_self_consistent_forged_callback_receipt_rejected(self):
        forged={**self.receipt,"decision_sha256":"f"*64}
        forged["receipt_sha256"]=digest({k:v for k,v in forged.items() if k!="receipt_sha256"})
        with self.assertRaisesRegex(AdmissionError,"LEASE_CUTOVER_RETIREMENT_RECEIPT_INVALID"):
            self.run_cutover("MIGRATE",forged)
        self.assertEqual((self.folder/JOURNAL).read_bytes(),self.original)
        self.assertFalse(list(self.folder.glob("active-leases-cutover-*.json")))

    def test_missing_private_evidence_rejects_callback_with_real_cached_receipt(self):
        self.evidence.unlink()
        with self.assertRaises(AdmissionError):self.run_cutover("MIGRATE")
        self.assertEqual((self.folder/JOURNAL).read_bytes(),self.original)
        self.assertFalse(list(self.folder.glob("active-leases-cutover-*.json")))

if __name__=="__main__":unittest.main()
