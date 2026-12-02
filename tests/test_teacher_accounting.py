import tempfile
import threading
import time
import unittest
from decimal import Decimal
from runtime.teacher_accounting import (TeacherLedger, TeacherPaidOwner,
    PaidAdmission, AccountingError, digest, money)

class LedgerTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.ledger=TeacherLedger(self.tmp.name)
        self.body={"model":"deepseek/fixture","max_tokens":10}
        self.admission_expires_at=int(time.time())+60
    def initialize(self,used="9.90",holds=None):
        self.ledger.initialize(lifetime_usage=used,key_limit="10",limit_reset=None,
            migration_evidence_digest="a"*64,prior_unsettled=[] if holds is None else holds)
    def admission(self,effect="e1",max_charge="0.05"):
        return PaidAdmission(effect,digest(self.body),"b"*64,"c"*64,self.body["model"],
                             "fixture-provider",max_charge,self.admission_expires_at,"exec-"+effect,"teacher")
    def reserve(self,effect="e1",max_charge="0.05"):
        self.ledger.reserve(self.admission(effect,max_charge),self.body,effect)
    def test_missing_and_no_reset(self):
        with self.assertRaisesRegex(AccountingError,"NOT_INITIALIZED"):self.ledger.status()
        self.initialize("0.02119764")
        self.assertEqual(self.ledger.status()["historical_units"],21197640000)
        with self.assertRaisesRegex(AccountingError,"ALREADY_EXISTS"):self.initialize("0")
        self.assertEqual(self.ledger.status()["remaining_units"],money("9.97880236")[0])
    def test_ten_dollar_budget_blocks_new_effect_above_limit(self):
        self.ledger.initialize(lifetime_usage="12",key_limit=None,limit_reset=None,
            migration_evidence_digest="a"*64,prior_unsettled=[])
        with self.assertRaisesRegex(AccountingError,"BUDGET_EXHAUSTED"):self.reserve(max_charge="0.05")
        self.assertEqual(self.ledger.status()["remaining_units"],0)
        self.assertEqual(self.ledger.status()["historical_units"],money("12")[0])
        self.assertEqual(self.ledger.status()["held_units"],0)
    def test_unknown_historical_total_preserves_holds_and_blocks_new_charge(self):
        self.ledger.initialize(lifetime_usage=None,key_limit=None,limit_reset=None,
            migration_evidence_digest="a"*64,prior_unsettled=[
                {"effect_id":"legacy-known","max_charge":"0.04","evidence_digest":"d"*64}])
        self.assertIsNone(self.ledger.status()["historical_units"])
        self.assertEqual(self.ledger.status()["held_units"],money("0.04")[0])
        owner=TeacherPaidOwner(self.ledger,lambda e,b:self.admission(e))
        with self.assertRaisesRegex(AccountingError,"BUDGET_UNKNOWN"):
            owner.execute("e1",self.body,lambda:self.fail("unknown budget dispatched"))
        status=TeacherLedger(self.tmp.name).status()
        self.assertIsNone(status["historical_units"])
        self.assertEqual(status["settled_units"],0)
        self.assertEqual(status["held_units"],money("0.04")[0])
        self.assertIsNone(status["remaining_units"])
        with self.assertRaisesRegex(AccountingError,"BUDGET_UNKNOWN"):
            self.reserve()
        with self.assertRaisesRegex(AccountingError,"ALREADY_EXISTS"):
            self.initialize("0")
    def test_legacy_cap_closure_does_not_bypass_current_budget(self):
        self.initialize("12")
        with self.ledger.tx() as db:
            db.execute("UPDATE meta SET closed='TEACHER_CAP_EXCEEDED' WHERE id=1")
        with self.assertRaisesRegex(AccountingError,"BUDGET_EXHAUSTED"):self.reserve()
        self.assertIsNone(self.ledger.status()["closed"])
    def test_unknown_holds_survive_reopen_and_duplicate_effect(self):
        self.initialize()
        self.reserve();self.ledger.dispatch("e1");self.ledger.unknown("e1")
        other=TeacherLedger(self.tmp.name)
        self.assertEqual(other.status()["held_units"],money("0.05")[0])
        with self.assertRaisesRegex(AccountingError,"ALREADY_RECORDED"):self.reserve()
        with self.assertRaisesRegex(AccountingError,"BUDGET_EXHAUSTED"):self.reserve("e2","0.050000000001")
        self.reserve("e2","0.05")
        self.assertEqual(self.ledger.status()["remaining_units"],0)
    def test_concurrent_reservation(self):
        self.initialize("9.90")
        barrier=threading.Barrier(3);out=[]
        def worker(i):
            barrier.wait()
            try:self.reserve(i,"0.06");out.append("PASS")
            except AccountingError as e:out.append(str(e))
        ts=[threading.Thread(target=worker,args=(x,)) for x in ("a1","a2")]
        for t in ts:t.start()
        barrier.wait()
        for t in ts:t.join()
        self.assertCountEqual(out,["PASS","TEACHER_BUDGET_EXHAUSTED"])
    def test_settle_failure_billed_before_semantic_result(self):
        self.initialize()
        owner=TeacherPaidOwner(self.ledger,lambda e,b:self.admission(e))
        r=owner.execute("e1",self.body,lambda:{"id":"gen1","model":self.body["model"],
              "provider":"fixture-provider","choices":[],"usage":{"cost":Decimal("0.0123")}})
        self.assertEqual(r["choices"],[])
        self.assertEqual(self.ledger.status()["settled_units"],money("0.0123")[0])
        self.assertEqual(self.ledger.status()["held_units"],0)
    def test_projection_error_still_settles_exact_paid_receipt(self):
        self.initialize()
        owner=TeacherPaidOwner(self.ledger,lambda e,b:self.admission(e))
        def broken(value):
            raise RuntimeError("fixture private error")
        for index,project in enumerate((broken,lambda v:{"bad":object()},lambda v:{"bad":float("nan")})):
            effect="e"+str(index+1)
            generation="gen"+str(index+1)
            value={"id":generation,"model":self.body["model"],
                   "provider":"fixture-provider","usage":{"cost":Decimal("0.0123")}}
            with self.assertRaisesRegex(AccountingError,"^TEACHER_COMPLETION_PROJECTION_FAILED$"):
                owner.execute(effect,self.body,lambda:value,project_completion=project)
            receipt=self.ledger.receipt_readback(effect)
            self.assertEqual((receipt["state"],receipt["generation"],receipt["charge_units"]),
                             ("SETTLED",generation,money("0.0123")[0]))
            with self.assertRaisesRegex(AccountingError,"COMPLETION_NOT_RECORDED"):
                self.ledger.read_completion(effect,self.body)
            with self.assertRaisesRegex(AccountingError,"EFFECT_ALREADY_RECORDED"):
                owner.execute(effect,self.body,lambda:self.fail("duplicate paid call"))
        self.assertEqual(self.ledger.status()["settled_units"],money("0.0369")[0])
        self.assertEqual(self.ledger.status()["held_units"],0)
    def test_direct_teacher_missing_output_and_integrity_are_distinct(self):
        self.initialize("0")
        missing="case-teacher-direct-missing"
        self.reserve(missing);self.ledger.dispatch(missing)
        self.ledger.settle(missing,generation="gen-missing",charge="0.01",
            provider="fixture-provider",model=self.body["model"],receipt_digest="d"*64)
        receipt=self.ledger.receipt_readback(missing)
        self.assertEqual(receipt["state"],"SETTLED")
        self.assertNotIn("answer_digest",receipt)
        with self.assertRaisesRegex(AccountingError,"^TEACHER_COMPLETION_NOT_RECORDED$"):
            self.ledger.read_completion(missing,self.body)
        effect="case-teacher-direct-present"
        self.reserve(effect);self.ledger.dispatch(effect)
        value={"choices":[{"finish_reason":"stop","message":{"content":'{"answer":"ok"}'}}]}
        self.ledger.settle(effect,generation="gen-present",charge="0.01",
            provider="fixture-provider",model=self.body["model"],receipt_digest="e"*64,completion=value)
        self.assertEqual(self.ledger.receipt_readback(effect)["answer_digest"],digest("ok"))
        self.assertNotIn("answer_digest",self.ledger.receipt_readback(missing))
        with self.ledger.tx() as db:
            db.execute("UPDATE teacher_completions SET output_digest=? WHERE effect_id=?",("0"*64,effect))
        with self.assertRaisesRegex(AccountingError,"^TEACHER_COMPLETION_BINDING_INVALID$"):
            self.ledger.receipt_readback(effect)
        import json
        value["choices"][0]["message"]["content"]="not a JSON answer"
        with self.ledger.tx() as db:
            db.execute("UPDATE teacher_completions SET output=?,output_digest=? WHERE effect_id=?",
                       (json.dumps(value),digest(value),effect))
        with self.assertRaisesRegex(AccountingError,"^TEACHER_DIRECT_ANSWER_INVALID$"):
            self.ledger.receipt_readback(effect)
        self.assertEqual(self.ledger.status()["settled_units"],money("0.02")[0])

    def test_lost_response_and_missing_receipt(self):
        self.initialize()
        owner=TeacherPaidOwner(self.ledger,lambda e,b:self.admission(e))
        def lost():raise TimeoutError("fixture")
        with self.assertRaises(TimeoutError):owner.execute("e1",self.body,lost)
        with self.assertRaisesRegex(AccountingError,"RECEIPT_UNKNOWN"):
            owner.execute("e2",self.body,lambda:{"usage":{"cost":Decimal("0.001")}})
        self.assertEqual(self.ledger.status()["held_units"],money("0.10")[0])
    def test_provider_drift_or_excess_actual_charge_retained(self):
        for provider,charge,code in (("different","0.01","ROUTE_CHANGED"),
                                     ("fixture-provider","0.06","RESERVATION_EXCEEDED")):
            with self.subTest(code=code),tempfile.TemporaryDirectory() as d:
                ledger=TeacherLedger(d);ledger.initialize(lifetime_usage="0",key_limit="10",
                    limit_reset=None,migration_evidence_digest="a"*64,prior_unsettled=[])
                owner=TeacherPaidOwner(ledger,lambda e,b:self.admission(e))
                with self.assertRaisesRegex(AccountingError,code):
                    owner.execute("e1",self.body,lambda:{"id":"gen1","model":self.body["model"],
                          "provider":provider,"usage":{"cost":Decimal(charge)}})
                self.assertEqual(ledger.status()["settled_units"],money(charge)[0])
                self.assertTrue(ledger.status()["closed"])
                with self.assertRaisesRegex(AccountingError,"LEDGER_CLOSED"):
                    ledger.reserve(self.admission("e2"),self.body,"e2")
    def test_prior_unknown_migration_hold_and_expired_permission(self):
        self.initialize("9.9",[{"effect_id":"previous1","max_charge":"0.08","evidence_digest":"d"*64}])
        with self.assertRaisesRegex(AccountingError,"BUDGET_EXHAUSTED"):self.reserve()
        self.reserve(max_charge="0.02")
        a=self.admission(max_charge="0.01")
        from dataclasses import replace
        with self.assertRaisesRegex(AccountingError,"ADMISSION_INVALID"):
            self.ledger.reserve(replace(a,expires_at=0),self.body,"e1")
    def test_generation_known_cost_unknown_then_exact_reconcile(self):
        self.initialize()
        owner=TeacherPaidOwner(self.ledger,lambda e,b:self.admission(e))
        with self.assertRaisesRegex(AccountingError,"RECEIPT_UNKNOWN"):
            owner.execute("e1",self.body,lambda:{"id":"gen-lost-cost","model":self.body["model"],
                 "provider":"fixture-provider","usage":{}})
        r=self.ledger.receipt_status("e1")
        self.assertEqual((r["state"],r["generation"]),("UNKNOWN","gen-lost-cost"))
        self.assertEqual(r["maximum_units"],money("0.05")[0])
        self.assertIsNone(r["charge_units"])
        with self.assertRaisesRegex(AccountingError,"GENERATION_BINDING_MISMATCH"):
            self.ledger.settle("e1",generation="wrong-id",charge="0.01",
                provider="fixture-provider",model=self.body["model"],receipt_digest="d"*64)
        self.ledger.settle("e1",generation="gen-lost-cost",charge="0.01",
            provider="fixture-provider",model=self.body["model"],receipt_digest="d"*64)
        self.assertEqual(self.ledger.status()["held_units"],0)
        self.assertEqual(self.ledger.status()["settled_units"],money("0.01")[0])
    def test_rights_change_before_dispatch_never_sends(self):
        self.initialize()
        from unittest.mock import Mock
        from dataclasses import replace
        a=self.admission()
        reader=Mock(side_effect=[a,replace(a,rights_digest="e"*64)])
        transport=Mock()
        owner=TeacherPaidOwner(self.ledger,reader)
        with self.assertRaisesRegex(AccountingError,"ADMISSION_CHANGED"):
            owner.execute("e1",self.body,transport)
        transport.assert_not_called()
        self.assertEqual(self.ledger.receipt_status("e1")["state"],"RESERVED")
        self.assertEqual(self.ledger.status()["held_units"],money("0.05")[0])
    def test_duplicate_generation_does_not_drop_new_hold(self):
        self.initialize()
        owner=TeacherPaidOwner(self.ledger,lambda e,b:self.admission(e))
        value={"id":"duplicate","model":self.body["model"],"provider":"fixture-provider",
               "usage":{"cost":Decimal("0.001")}}
        owner.execute("e1",self.body,lambda:value)
        with self.assertRaisesRegex(AccountingError,"GENERATION_ALREADY_RECORDED"):
            owner.execute("e2",self.body,lambda:value)
        self.assertEqual(self.ledger.receipt_status("e2")["state"],"UNKNOWN")
        self.assertEqual(self.ledger.status()["held_units"],money("0.05")[0])
        self.assertEqual(self.ledger.status()["closed"],"TEACHER_GENERATION_CONFLICT")
    def test_corrupt_or_missing_charge_not_zero(self):
        self.initialize()
        for x in (None,True,float("nan"),"-0.01","NaN"):
            with self.assertRaises(AccountingError):money(x)
        self.assertEqual(money("0.0000000000001")[0],1)

if __name__=="__main__":unittest.main()

class SharedLedgerRecoveryTests(unittest.TestCase):
    setUp=LedgerTests.setUp
    initialize=LedgerTests.initialize
    admission=LedgerTests.admission
    reserve=LedgerTests.reserve
    def test_cross_origin_execution_dedup(self):
        from dataclasses import replace
        self.initialize("0")
        first=replace(self.admission("chat"),origin="chat",execution_id="shared-exec")
        self.ledger.reserve(first,self.body,"chat")
        second=replace(self.admission("coord"),origin="coordinator",execution_id="shared-exec")
        with self.assertRaisesRegex(AccountingError,"EXECUTION_ALREADY_RECORDED"):
            self.ledger.reserve(second,self.body,"coord")
        self.reserve("teacher")
        self.assertEqual(self.ledger.status()["held_units"],money("0.10")[0])

    def test_provider_pending_and_exact_reconciliation(self):
        from runtime.teacher_accounting import ProviderReceipt
        self.initialize("0");self.reserve();self.ledger.dispatch("e1")
        self.ledger.unknown("e1",generation="gen-one")
        with self.assertRaisesRegex(AccountingError,"RECONCILE_PENDING"):
            self.ledger.reconcile("e1",lambda e,g:None)
        self.assertEqual(self.ledger.status()["held_units"],money("0.05")[0])
        receipt=ProviderReceipt("e1",digest(self.body),"b"*64,"gen-one","fixture-provider",
                                self.body["model"],"0.01","d"*64)
        from dataclasses import replace
        with self.assertRaisesRegex(AccountingError,"BINDING_INVALID"):
            self.ledger.reconcile("e1",lambda e,g:replace(receipt,generation="other"))
        for _ in range(2):self.ledger.reconcile("e1",lambda e,g:receipt)
        self.assertEqual(self.ledger.status()["settled_units"],money("0.01")[0])
        self.assertEqual(self.ledger.status()["held_units"],0)

    def test_legacy_baseline_credit_no_double_count(self):
        from runtime.teacher_accounting import ProviderReceipt
        self.initialize("0.02",[{"effect_id":"old","max_charge":"0.05","evidence_digest":"d"*64}])
        r=ProviderReceipt("old","d"*64,"d"*64,"old-generation","fixture-provider",
                          self.body["model"],"0.01","e"*64,"0.01","a"*64)
        self.ledger.reconcile("old",lambda e,g:r)
        self.ledger.reconcile("old",lambda e,g:r)
        self.assertEqual(self.ledger.status()["held_units"],0)
        self.assertEqual(self.ledger.status()["settled_units"],0)
        self.assertEqual(self.ledger.receipt_status("old")["charge_units"],money("0.01")[0])

    def test_process_death_after_dispatch_never_resends(self):
        import os,signal
        self.initialize("0");self.reserve()
        pid=os.fork()
        if pid==0:
            self.ledger.dispatch("e1")
            os.kill(os.getpid(),signal.SIGKILL)
        _,status=os.waitpid(pid,0)
        self.assertTrue(os.WIFSIGNALED(status))
        reopened=TeacherLedger(self.tmp.name)
        self.assertEqual(reopened.receipt_status("e1")["state"],"DISPATCHED")
        from unittest.mock import Mock
        transport=Mock()
        with self.assertRaisesRegex(AccountingError,"ALREADY_RECORDED"):
            TeacherPaidOwner(reopened,lambda e,b:self.admission(e)).execute("e1",self.body,transport)
        transport.assert_not_called()
        self.assertEqual(reopened.status()["held_units"],money("0.05")[0])

class LegacyMigrationTests(unittest.TestCase):
    setUp=LedgerTests.setUp
    initialize=LedgerTests.initialize
    admission=LedgerTests.admission
    reserve=LedgerTests.reserve
    def test_exact_migration_preserves_unknown_and_replay(self):
        self.initialize("0.02")
        self.reserve();self.ledger.dispatch("e1");self.ledger.unknown("e1")
        with self.ledger.tx() as db:db.execute("DROP TABLE execution_bindings")
        from unittest.mock import Mock
        def owner(rows):
            return {"source_digest":digest(rows),"evidence_digest":"e"*64,
                    "bindings":[{"effect_id":"e1","origin":"teacher","execution_id":"exec-e1"}]}
        self.assertEqual(self.ledger.migrate_execution_bindings(owner),"MIGRATED")
        reader=Mock()
        self.assertEqual(self.ledger.migrate_execution_bindings(reader),"ALREADY_MIGRATED")
        reader.assert_not_called()
        self.assertEqual(self.ledger.status()["historical_units"],money("0.02")[0])
        self.assertEqual(self.ledger.status()["held_units"],money("0.05")[0])
        self.assertEqual(self.ledger.classify_retry("e1")["unpaid_source_work"],"NOT_BLOCKED_BY_ACCOUNTING")
    def test_migration_invalid_or_interrupted_has_no_partial_table(self):
        self.initialize("0");self.reserve()
        with self.ledger.tx() as db:db.execute("DROP TABLE execution_bindings")
        with self.assertRaisesRegex(AccountingError,"MIGRATION_NOT_VERIFIED"):
            self.ledger.migrate_execution_bindings(lambda rows:{})
        with self.assertRaises(RuntimeError):
            self.ledger.migrate_execution_bindings(lambda rows: (_ for _ in ()).throw(RuntimeError("interrupted")))
        with self.ledger.tx() as db:
            self.assertIsNone(db.execute("SELECT 1 FROM sqlite_master WHERE name='execution_bindings'").fetchone())
            self.assertEqual(db.execute("SELECT state FROM effects").fetchone(),("RESERVED",))
    def test_legacy_direct_settle_rejected_without_migration_evidence(self):
        self.initialize("0.02",[{"effect_id":"old","max_charge":"0.05","evidence_digest":"d"*64}])
        with self.assertRaisesRegex(AccountingError,"LEGACY_EVIDENCE_REQUIRED"):
            self.ledger.settle("old",generation="gen",charge="0.01",provider="fixture-provider",
                model=self.body["model"],receipt_digest="a"*64)
        self.assertEqual(self.ledger.status()["held_units"],money("0.05")[0])

class DispatchFenceTests(unittest.TestCase):
    setUp=LedgerTests.setUp
    initialize=LedgerTests.initialize
    admission=LedgerTests.admission
    reserve=LedgerTests.reserve
    def test_dispatch_rechecks_exact_execution_rights_and_expiry(self):
        from dataclasses import replace
        self.initialize("0");a=self.admission();self.ledger.reserve(a,self.body,"e1")
        for bad in (replace(a,expires_at=0),replace(a,execution_id="other"),
                    replace(a,rights_digest="e"*64),replace(a,max_charge="0.001")):
            with self.assertRaisesRegex(AccountingError,"ADMISSION_CHANGED"):
                self.ledger.dispatch("e1",admission=bad)
        self.assertEqual(self.ledger.receipt_status("e1")["state"],"RESERVED")
        self.ledger.dispatch("e1",admission=a)
        self.assertEqual(self.ledger.receipt_status("e1")["state"],"DISPATCHED")
    def test_unknown_id_cannot_settle_from_guessed_generation(self):
        self.initialize("0");self.reserve();self.ledger.dispatch("e1");self.ledger.unknown("e1")
        with self.assertRaisesRegex(AccountingError,"GENERATION_BINDING_MISMATCH"):
            self.ledger.settle("e1",generation="guess",charge="0",provider="fixture-provider",
                               model=self.body["model"],receipt_digest="d"*64)
        self.assertEqual(self.ledger.status()["held_units"],money("0.05")[0])


class ConfiguredPaidOwnerTests(unittest.TestCase):
    def setUp(self):
        import tempfile,hashlib
        from pathlib import Path
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.ledger=TeacherLedger(self.root)
        self.authority=self.root/"teacher-owner";self.authority.mkdir(mode=0o700)
        self.file=self.authority/"authority.py"
        self.raw=b"""import time
from hashlib import sha256
import json
def authorize_paid_teacher(effect_id,body):
    h=sha256(json.dumps(body,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False).encode()).hexdigest()
    return dict(effect_id=effect_id,request_digest=h,route_digest="b"*64,rights_digest="c"*64,model=body["model"],provider="fixture-provider",max_charge="0.01",expires_at=2000000000,execution_id="exec-"+effect_id,origin="teacher")
"""
        self.file.write_bytes(self.raw);self.file.chmod(0o600)
        self.pin=hashlib.sha256(self.raw).hexdigest()
        self.body={"model":"fixture-model"}
    def init_ledger(self):
        self.ledger.initialize(lifetime_usage="9.90",key_limit="10",limit_reset=None,
            migration_evidence_digest="a"*64,prior_unsettled=[])
    def test_missing_configuration_and_migration_never_create_ledger(self):
        from runtime.teacher_accounting import connect_teacher_paid_owner
        self.assertIsNone(connect_teacher_paid_owner(self.root,None))
        with self.assertRaisesRegex(AccountingError,"NOT_INITIALIZED"):
            connect_teacher_paid_owner(self.root,self.pin)
        self.assertFalse(self.ledger.path.exists())
    def test_bound_owner_uses_existing_ledger_and_denies_duplicate(self):
        from runtime.teacher_accounting import connect_teacher_paid_owner
        self.init_ledger()
        owner=connect_teacher_paid_owner(self.root,self.pin)
        calls=[]
        def upstream():
            calls.append(1)
            return {"id":"fixture-gen","provider":"fixture-provider","model":"fixture-model","usage":{"cost":"0.001"}}
        owner.execute("one",self.body,upstream)
        self.assertEqual(self.ledger.status()["settled_units"],1000000000)
        self.assertEqual(self.ledger.status()["historical_units"],9900000000000)
        with self.assertRaisesRegex(AccountingError,"ALREADY_RECORDED"):
            owner.execute("one",self.body,upstream)
        self.assertEqual(calls,[1])
    def test_shared_core_authority_and_bounded_legacy_hold_do_not_block_independent_effect(self):
        import hashlib
        from runtime.teacher_accounting import connect_teacher_paid_owner
        shared=self.root/"training-owner";shared.mkdir(mode=0o700)
        p=shared/"authority.py";p.write_bytes(self.raw);p.chmod(0o600)
        pin=hashlib.sha256(self.raw).hexdigest()
        # Existing owner-supplied verified bound, not invented settlement.
        self.ledger.initialize(lifetime_usage="9.90",key_limit="10",limit_reset=None,
            migration_evidence_digest="a"*64,prior_unsettled=[{"effect_id":"legacy-one",
                "max_charge":"0.05","evidence_digest":"d"*64}])
        self.file.unlink()
        owner=connect_teacher_paid_owner(self.root,None,training_authority_sha256=pin)
        calls=[]
        def provider():
            calls.append(1)
            return {"id":"fixture-new","provider":"fixture-provider","model":"fixture-model","usage":{"cost":"0.001"}}
        owner.execute("new",self.body,provider)
        self.assertEqual(calls,[1])
        self.assertEqual(self.ledger.receipt_status("legacy-one")["state"],"UNKNOWN")
        self.assertEqual(self.ledger.status()["held_units"],money("0.05")[0])
        self.assertEqual(self.ledger.status()["remaining_units"],money("0.049")[0])
        with self.assertRaises((AccountingError,ValueError)):
            connect_teacher_paid_owner(self.root,"invalid",training_authority_sha256=pin)
        p.write_bytes(b"def read_job(*args): return None\n")
        with self.assertRaisesRegex(AccountingError,"PAID_OWNER_NOT_CONNECTED"):
            connect_teacher_paid_owner(self.root,None,training_authority_sha256=hashlib.sha256(p.read_bytes()).hexdigest())
        self.assertEqual(calls,[1])

    def test_changed_authority_denies_before_reservation_and_transport(self):
        from runtime.teacher_accounting import connect_teacher_paid_owner
        self.init_ledger()
        owner=connect_teacher_paid_owner(self.root,self.pin)
        self.file.write_bytes(self.raw+b"# changed")
        with self.assertRaisesRegex(AccountingError,"AUTHORITY_CHANGED"):
            owner.execute("one",self.body,lambda:self.fail("provider called"))
        self.assertEqual(self.ledger.status()["held_units"],0)
    def test_direct_gate_import_uses_same_owner_class(self):
        import subprocess,sys
        from pathlib import Path
        self.init_ledger()
        code=("import sys;from teacher_accounting import connect_teacher_paid_owner,TeacherPaidOwner;"
              "assert isinstance(connect_teacher_paid_owner(sys.argv[1],sys.argv[2]),TeacherPaidOwner)")
        r=subprocess.run([sys.executable,"-B","-c",code,str(self.root),self.pin],
                         cwd=str(Path(__file__).resolve().parents[1]/"runtime"),
                         capture_output=True,text=True,timeout=10)
        self.assertEqual(r.returncode,0,r.stderr)


class ConfiguredHistoricalReaderTests(ConfiguredPaidOwnerTests):
    def test_historical_owner_is_pinned_and_optional(self):
        import hashlib
        from runtime.teacher_accounting import connect_teacher_paid_owner
        self.init_ledger()
        self.assertIsNone(connect_teacher_paid_owner(self.root,self.pin).read_legacy_receipt)
        raw=self.raw+b"\ndef read_legacy_provider_receipt(effect_id,generation):\n    return None\n"
        self.file.write_bytes(raw)
        owner=connect_teacher_paid_owner(self.root,hashlib.sha256(raw).hexdigest())
        self.assertIsNone(owner.read_legacy_receipt("historical",None))
        self.file.write_bytes(raw+b"# changed")
        with self.assertRaisesRegex(AccountingError,"AUTHORITY_CHANGED"):
            owner.read_legacy_receipt("historical",None)
