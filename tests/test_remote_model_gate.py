import http.client
import json
import time
from decimal import Decimal
from runtime.teacher_accounting import TeacherLedger, TeacherPaidOwner, PaidAdmission, digest
import os
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch
from http.server import ThreadingHTTPServer
from runtime.remote_model_gate import (MODEL_ID, make_remote_handler, read_caller_token,
                                      normalize_completion, RemoteGateError)

class RemoteGateTests(unittest.TestCase):
    def setUp(self):
        self.calls = []
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.ledger=TeacherLedger(self.tmp.name)
        self.ledger.initialize(lifetime_usage="0.02119764",key_limit="10",limit_reset=None,
            migration_evidence_digest="a"*64,prior_unsettled=[])
        expires_at=int(time.time())+60
        self.owner=TeacherPaidOwner(self.ledger,lambda e,b:PaidAdmission(e,digest(b),
            "b"*64,"c"*64,b["model"],"fixture-provider","0.002",expires_at,"exec-"+e,"chat"))
        def upstream(token, body):
            self.calls.append((token, body))
            return {"model": MODEL_ID, "id":"gen-fixture-"+str(len(self.calls)), "provider":"fixture-provider", "choices": [{"finish_reason": "stop", "message": {
                "content": '{"ok":true}', "reasoning": "not returned"}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14, "cost": Decimal("0.001")}}
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), make_remote_handler("test-gate-key", "test-caller-only", upstream, paid_owner=self.owner))
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.body = {"model": MODEL_ID, "messages": [{"role":"system","content":"Return JSON"},{"role":"user","content":"Synthetic example"}],
                     "max_tokens":128,"temperature":0,"stream":False,"response_format":{"type":"json_object"}}

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()

    def call(self, path, body=None, auth=True, external=True,effect_id=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=3)
        headers = {"Content-Type": "application/json","X-AI-Core-Effect-Id":effect_id or "fixture-"+str(len(self.calls)+1)}
        if auth: headers["Authorization"] = "Bearer test-gate-key"
        if external: headers["X-AI-Core-Data-Class"] = external if isinstance(external,str) else "SYNTHETIC_QUALIFICATION"
        try:
            conn.request("POST" if body is not None else "GET", path,
                         json.dumps(body) if body is not None else None, headers)
            response = conn.getresponse()
            return response.status, json.loads(response.read())
        finally: conn.close()

    def test_scoped_provider_and_safe_response(self):
        self.assertEqual(self.call("/v1/models")[1]["data"][0]["id"], MODEL_ID)
        status, result = self.call("/v1/chat/completions", self.body)
        self.assertEqual(status, 200)
        self.assertEqual(result["choices"][0]["message"]["content"], '{"ok":true}')
        self.assertNotIn("reasoning", result["choices"][0]["message"])
        self.assertEqual(result["usage"]["cost"], 0.001)
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(self.ledger.status()["settled_units"],1000000000)
        self.assertEqual(result["id"],"gen-fixture-1")
        self.assertEqual(self.calls[0][0], "test-caller-only")
        p = self.calls[0][1]["provider"]
        self.assertTrue(p["enforce_distillable_text"])
        self.assertEqual(p["data_collection"], "deny")
        self.assertFalse(p["allow_fallbacks"])
        self.assertEqual(p["max_price"], {"prompt":0.20,"completion":1.0})
        self.assertEqual(self.calls[0][1]["reasoning"], {"effort": "none"})

    def test_exact_paid_answer_recovery_is_durable_and_never_redispatches(self):
        effect="recover-original"
        code,original=self.call("/v1/chat/completions",self.body,effect_id=effect)
        self.assertEqual(code,200)
        # Reopen the durable ledger (no process-local response cache).
        self.owner.ledger=TeacherLedger(self.tmp.name)
        for _ in range(2):
            self.assertEqual(self.call("/internal/teacher/result",self.body,effect_id=effect),(200,original))
        self.assertEqual(self.call("/internal/teacher/result",{**self.body,"max_tokens":64},effect_id=effect)[0],409)
        self.assertEqual(self.call("/internal/teacher/result",self.body,effect_id="unissued")[0],409)
        self.assertEqual(self.call("/internal/teacher/result",self.body,effect_id=effect,auth=False)[0],401)
        self.assertEqual(self.call("/internal/teacher/result",self.body,effect_id=effect,external=False)[0],403)
        self.assertEqual(self.call("/v1/chat/completions",self.body,effect_id=effect)[0],409)
        self.assertEqual(len(self.calls),1)
        self.assertEqual(self.ledger.status()["settled_units"],1000000000)
        self.assertNotIn("reasoning",original["choices"][0]["message"])

    def test_case_packet_requires_pinned_full_disclosure_and_cannot_use_generic_gate(self):
        from runtime.remote_model_gate import validate_completion
        baseline="e"*64
        effect="case-teacher-"+digest(["case-guidance-v1",baseline])
        packet={"schema":"gace.ai-core.case-teacher-request/v1","effect_id":effect,
                "binding":{"asset_id":"asset","case_id":"case","review_sha256":"d"*64},
                "baseline_result_digest":baseline,"source_input_digest":"a"*64,
                "source_rights_digest":"f"*64,"request_digest":digest(validate_completion(self.body)),
                "data_class":"LOCAL_ONLY","paid_execution_authorized":False,
                "student_disclosure_authorized":False,"training_execution_authorized":False,
                "request":self.body}
        def call(p):
            return self.call("/internal/teacher/case",p,external="LOCAL_ONLY",effect_id=effect)
        self.assertEqual(self.call("/v1/chat/completions",self.body,effect_id=effect)[0],403)
        self.assertEqual(call(packet),(409,{"error":{"code":"TEACHER_CASE_DISCLOSURE_OWNER_NOT_CONNECTED"}}))
        proof={"schema":"gace.ai-core.teacher-case-disclosure/v1","effect_id":effect,
               "packet_digest":digest(packet),"request_digest":packet["request_digest"],
               "data_class":"SYNTHETIC_QUALIFICATION","rights_digest":"c"*64,
               "expires_at":int(time.time())+120}
        self.owner.read_case_disclosure=lambda _:proof
        self.assertEqual(call({**packet,"source_rights_digest":"0"*64})[0],409)
        self.assertEqual(call({**packet,"request_digest":"0"*64})[0],409)
        self.assertEqual(call({**packet,"student_disclosure_authorized":True})[0],422)
        self.assertEqual(self.calls,[])
        proof["data_class"]="UNAUTHORIZED"
        self.assertEqual(call(packet)[0],409)
        self.assertEqual(self.calls,[])
        proof["data_class"]="AUTHORIZED_KB"
        status,result=call(packet)
        self.assertEqual(status,200)
        self.assertEqual(result["teacher_receipt"]["state"],"SETTLED")
        self.assertEqual(call(packet)[0],409)
        self.assertEqual(len(self.calls),1)
        self.assertEqual(self.ledger.status()["settled_units"],1000000000)
        self.assertEqual(self.call("/internal/teacher/result",self.body,effect_id=effect),(200,result))

    def test_accounting_only_receipt_is_not_a_recoverable_answer(self):
        from runtime.remote_model_gate import validate_completion
        effect="accounting-only"
        body=validate_completion(self.body)
        admission=self.owner.authorize(effect,body)
        self.ledger.reserve(admission,body,effect)
        self.ledger.dispatch(effect)
        self.ledger.settle(effect,generation="old-generation",charge="0.001",provider="fixture-provider",
                           model=MODEL_ID,receipt_digest="d"*64)
        self.assertEqual(self.call("/internal/teacher/result",self.body,effect_id=effect),
                         (409,{"error":{"code":"TEACHER_COMPLETION_NOT_RECORDED"}}))
        self.assertEqual(self.calls,[])

    def test_auth_data_class_and_override_rejected_without_call(self):
        self.assertEqual(self.call("/v1/chat/completions", self.body, auth=False)[0], 401)
        self.assertEqual(self.call("/v1/chat/completions", self.body, external=False)[0], 403)
        for update in ({"model":"another"}, {"max_tokens":4097}, {"stream":True},
                       {"provider":{"data_collection":"allow"}}, {"tools":[]}):
            self.assertIn(self.call("/v1/chat/completions", {**self.body, **update})[0], (400,422))
        self.assertEqual(self.calls, [])

    def test_invalid_model_and_partial_completion_are_not_success(self):
        for value in ({"model":"another"}, {"model":MODEL_ID,"choices":[{"finish_reason":"length","message":{"content":"partial"}}]}):
            with self.assertRaises(RemoteGateError):
                normalize_completion(value)

    def test_caller_file_requires_regular_private_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"token"
            p.write_text("test-private-caller-token-0123456789")
            os.chmod(p,0o600)
            self.assertEqual(read_caller_token(p),"test-private-caller-token-0123456789")
            os.chmod(p,0o640)
            self.assertEqual(read_caller_token(p),"test-private-caller-token-0123456789")
            os.chmod(p,0o644)
            with self.assertRaises(ValueError): read_caller_token(p)

    def test_caller_metadata_exact_match_and_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"token"
            p.write_text("test-private-caller-token-0123456789")
            os.chmod(p,0o600)
            info=p.stat()
            expected={"AI_CORE_CALLER_FILE_EXPECTED_UID":str(info.st_uid),
                      "AI_CORE_CALLER_FILE_EXPECTED_GID":str(info.st_gid),
                      "AI_CORE_CALLER_FILE_EXPECTED_MODE":"0600"}
            with patch.dict(os.environ,expected,clear=True):
                self.assertEqual(read_caller_token(p),"test-private-caller-token-0123456789")
                for key,value in (("AI_CORE_CALLER_FILE_EXPECTED_UID",str(info.st_uid+1)),
                                  ("AI_CORE_CALLER_FILE_EXPECTED_GID",str(info.st_gid+1)),
                                  ("AI_CORE_CALLER_FILE_EXPECTED_MODE","0640")):
                    with patch.dict(os.environ,{key:value}):
                        with self.assertRaisesRegex(ValueError,"CALLER_FILE_METADATA_MISMATCH"):
                            read_caller_token(p)

    def test_caller_metadata_partial_or_malformed_expectation_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"token"
            p.write_text("test-private-caller-token-0123456789")
            os.chmod(p,0o600)
            info=p.stat()
            for expected in ({"AI_CORE_CALLER_FILE_EXPECTED_GID":str(info.st_gid)},
                             {"AI_CORE_CALLER_FILE_EXPECTED_UID":str(info.st_uid),
                              "AI_CORE_CALLER_FILE_EXPECTED_GID":"not-a-gid",
                              "AI_CORE_CALLER_FILE_EXPECTED_MODE":"0600"}):
                with patch.dict(os.environ,expected,clear=True):
                    with self.assertRaisesRegex(ValueError,"CALLER_FILE_EXPECTATION_INVALID"):
                        read_caller_token(p)

class IndependentKBCoverageTests(unittest.TestCase):
    def test_read_only_kb_coverage_without_paid_owner(self):
        need="a"*64
        result={"schema":"gace.kb.auto-coverage/v1","need_digest":need,"decision":"COVERED",
                "topic":"architecture","asset_refs":["asset-1"],"evidence_sha256":"b"*64,
                "owner_id":"kb-owner","expires_at":int(time.time())+60}
        reads=[]
        calls=[]
        def reader(value):
            reads.append(value)
            return dict(result)
        def upstream(*args):
            calls.append(args)
            raise AssertionError("paid transport must remain disabled")
        server=ThreadingHTTPServer(("127.0.0.1",0),
            make_remote_handler("fixture-key","fixture-caller",upstream,kb_coverage_reader=reader))
        thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        def request(path,*,digest_value=need,auth=True,body=None):
            c=http.client.HTTPConnection("127.0.0.1",server.server_port,timeout=3)
            headers={"X-AI-Core-Need-Digest":digest_value,"X-AI-Core-Data-Class":"SYNTHETIC_QUALIFICATION",
                     "Content-Type":"application/json","X-AI-Core-Effect-Id":"fixture-effect"}
            if auth:headers["Authorization"]="Bearer fixture-key"
            try:
                c.request("POST" if body is not None else "GET",path,json.dumps(body) if body is not None else None,headers)
                r=c.getresponse()
                return r.status,json.loads(r.read())
            finally:c.close()
        path="/internal/teacher/coverage"
        self.assertEqual(request(path,auth=False)[0],401)
        self.assertEqual(request(path,digest_value="invalid")[0],422)
        self.assertEqual(reads,[])
        self.assertEqual(request(path),(200,result))
        self.assertEqual(reads,[need])
        result["need_digest"]="c"*64
        self.assertEqual(request(path)[0],409)
        result["need_digest"]=need
        result["asset_refs"]=["asset-1","asset-1"]
        self.assertEqual(request(path)[0],409)
        result["asset_refs"]=["asset-1"]
        result["expires_at"]=int(time.time())-1
        self.assertEqual(request(path)[0],409)
        self.assertEqual(request("/v1/chat/completions",body={"model":MODEL_ID,
            "messages":[{"role":"system","content":"Return JSON"},{"role":"user","content":"Synthetic fixture"}],"max_tokens":32,
            "temperature":0,"stream":False,"response_format":{"type":"json_object"}}),
            (503,{"error":{"code":"REMOTE_PAID_OWNER_NOT_CONNECTED"}}))
        self.assertEqual(calls,[])


class GenerationRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.ledger=TeacherLedger(self.tmp.name)
        self.ledger.initialize(lifetime_usage="0",key_limit="10",limit_reset=None,
            migration_evidence_digest="a"*64,prior_unsettled=[])
        self.body={"model":MODEL_ID,"max_tokens":10}
        self.admission=PaidAdmission("e",digest(self.body),"b"*64,"c"*64,MODEL_ID,
                    "fixture-provider","0.05",int(time.time())+60,"execution-e","chat")
        self.ledger.reserve(self.admission,self.body,"e");self.ledger.dispatch("e")
    def test_read_only_generation_lookup_pending_and_reconcile(self):
        from runtime.remote_model_gate import reconcile_known_generation
        from runtime.teacher_accounting import AccountingError,money
        from unittest.mock import Mock
        self.ledger.unknown("e",generation="gen-fixture")
        pending=Mock(return_value=None)
        with self.assertRaisesRegex(AccountingError,"RECONCILE_PENDING"):
            reconcile_known_generation(self.ledger,"e","fixture-token",pending)
        pending.assert_called_once_with("fixture-token","gen-fixture")
        self.assertEqual(self.ledger.status()["held_units"],money("0.05")[0])
        good=Mock(return_value={"data":{"id":"gen-fixture","model":MODEL_ID,
                              "provider_name":"fixture-provider","total_cost":Decimal("0.012")}})
        result=reconcile_known_generation(self.ledger,"e","fixture-token",good)
        self.assertEqual(result["state"],"SETTLED")
        self.assertEqual(self.ledger.status()["settled_units"],money("0.012")[0])
        reconcile_known_generation(self.ledger,"e","fixture-token",good)
        good.assert_called_once()
    def test_unknown_id_and_wrong_generation_do_not_release_hold(self):
        from runtime.remote_model_gate import reconcile_known_generation
        from runtime.teacher_accounting import AccountingError,money
        from unittest.mock import Mock
        lookup=Mock()
        with self.assertRaisesRegex(AccountingError,"GENERATION_UNKNOWN"):
            reconcile_known_generation(self.ledger,"e","fixture-token",lookup)
        lookup.assert_not_called()
        self.ledger.unknown("e",generation="gen-fixture")
        lookup.return_value={"data":{"id":"other","model":MODEL_ID,
                                 "provider_name":"fixture-provider","total_cost":"0"}}
        with self.assertRaisesRegex(AccountingError,"BINDING_INVALID"):
            reconcile_known_generation(self.ledger,"e","fixture-token",lookup)
        self.assertEqual(self.ledger.status()["held_units"],money("0.05")[0])
    def test_lookup_uses_exact_read_only_vault_metadata_contract(self):
        from runtime import remote_model_gate as gate
        from unittest.mock import patch
        with patch.object(gate,"_vault_request",return_value=None) as transport:
            self.assertIsNone(gate.vault_generation_metadata("fixture-token","gen-1"))
            args,kwargs=transport.call_args
            self.assertEqual(args[1]["method"],"GET")
            self.assertEqual(args[1]["url"],"https://openrouter.ai/api/v1/generation?id=gen-1")
            self.assertNotIn("body",args[1])
            self.assertEqual(kwargs["pending_statuses"],(404,429))

    def test_wrong_route_or_missing_cost_never_releases_unknown(self):
        from runtime.remote_model_gate import reconcile_known_generation
        from runtime.teacher_accounting import AccountingError,money
        self.ledger.unknown("e",generation="gen-fixture")
        good={"id":"gen-fixture","model":MODEL_ID,"provider_name":"fixture-provider","total_cost":"0.01"}
        for edit in ({"model":"other"},{"provider_name":"other"},{"total_cost":None}):
            with self.assertRaises(AccountingError):
                reconcile_known_generation(self.ledger,"e","fixture-token",lambda *_:{"data":{**good,**edit}})
            self.assertEqual(self.ledger.status()["held_units"],money("0.05")[0])


class VaultDenialClassificationTests(unittest.TestCase):
    def test_exact_vault_scope_denial_is_distinct_and_keeps_receipt_pending(self):
        from runtime import remote_model_gate as gate
        from runtime.teacher_accounting import money
        from unittest.mock import Mock
        with tempfile.TemporaryDirectory() as d:
            ledger=TeacherLedger(d)
            ledger.initialize(lifetime_usage="0.02119764",key_limit="10",limit_reset=None,
                migration_evidence_digest="a"*64,prior_unsettled=[])
            body={"model":MODEL_ID}
            a=PaidAdmission("e",digest(body),"b"*64,"c"*64,MODEL_ID,
                           "fixture-provider","0.05",int(time.time())+60,"exec-e","teacher")
            ledger.reserve(a,body,"e")
            ledger.dispatch("e")
            ledger.unknown("e",generation="gen-1")
            cases=[
                (403,{"error":{"code":"AI_CORE_PROVIDER_SCOPE_DENIED","message":"private"}},
                 "REMOTE_VAULT_PROVIDER_SCOPE_DENIED"),
                (403,{"error":{"code":"OTHER","message":"private"}},
                 "REMOTE_VAULT_AUTHORIZATION_DENIED"),
                (200,{"provider":{"status":403,"ok":False,"body":"private"}},
                 "REMOTE_PROVIDER_AUTHORIZATION_DENIED"),
                (200,{"provider":{"status":402,"ok":False,"body":"private"}},
                 "REMOTE_PROVIDER_CREDIT_EXHAUSTED"),
                (504,{"error":{"code":"UPSTREAM_TIMEOUT","message":"private"}},
                 "REMOTE_VAULT_REQUEST_FAILED")]
            for status,value,expected in cases:
                conn=Mock()
                conn.getresponse.return_value.status=status
                conn.getresponse.return_value.read.return_value=json.dumps(value).encode()
                with patch.object(gate.http.client,"HTTPConnection",return_value=conn):
                    with self.assertRaisesRegex(RemoteGateError,expected) as caught:
                        gate.reconcile_known_generation(ledger,"e","fixture-token")
                    self.assertNotIn("private",str(caught.exception))
                    request=conn.request.call_args
                    self.assertEqual(request.args[1],"/internal/v1/actions/http")
                    self.assertEqual(json.loads(request.kwargs["body"])["method"],"GET")
                    self.assertEqual(json.loads(request.kwargs["body"])["url"],
                        "https://openrouter.ai/api/v1/generation?id=gen-1")
                    conn.request.assert_called_once()
                self.assertEqual(ledger.receipt_status("e")["state"],"UNKNOWN")
                self.assertEqual(ledger.status()["held_units"],money("0.05")[0])
                self.assertEqual(ledger.status()["historical_units"],money("0.02119764")[0])


class AutomaticTeacherReconciliationTests(unittest.TestCase):
    def test_pending_receipt_does_not_starve_other_effect_and_no_unknown_id_lookup(self):
        from runtime.remote_model_gate import TeacherReconciliation
        from runtime.teacher_accounting import AccountingError,money
        with tempfile.TemporaryDirectory() as d:
            ledger=TeacherLedger(d)
            ledger.initialize(lifetime_usage="0",key_limit="10",limit_reset=None,
                migration_evidence_digest="a"*64,prior_unsettled=[])
            body={"model":MODEL_ID}
            def admit(effect,b):
                return PaidAdmission(effect,digest(b),"b"*64,"c"*64,MODEL_ID,
                    "fixture-provider","0.05",int(time.time())+60,"exec-"+effect,"teacher")
            owner=TeacherPaidOwner(ledger,admit)
            for e,g in (("a","gen-a"),("b","gen-b"),("c",None)):
                ledger.reserve(admit(e,body),body,e);ledger.dispatch(e);ledger.unknown(e,generation=g)
            calls=[]
            def lookup(token,g):
                calls.append(g)
                if g=="gen-a":return None
                return {"data":{"id":g,"provider_name":"fixture-provider","model":MODEL_ID,"total_cost":"0.01"}}
            worker=TeacherReconciliation(owner,"fixture-token",transport=lookup)
            with self.assertRaisesRegex(AccountingError,"RECONCILE_PENDING"):worker.run_once()
            self.assertTrue(worker.run_once())
            with self.assertRaisesRegex(AccountingError,"RECONCILE_PENDING"):worker.run_once()
            self.assertEqual(calls,["gen-a","gen-b","gen-a"])
            self.assertEqual(ledger.status()["held_units"],money("0.10")[0])
            self.assertEqual(ledger.status()["settled_units"],money("0.01")[0])
            self.assertEqual(ledger.receipt_status("b")["state"],"SETTLED")

    def test_legacy_pending_requires_exact_owner_and_preserves_credit(self):
        from runtime.remote_model_gate import TeacherReconciliation
        from runtime.teacher_accounting import ProviderReceipt,money
        with tempfile.TemporaryDirectory() as d:
            ledger=TeacherLedger(d)
            ledger.initialize(lifetime_usage="0.02",key_limit="10",limit_reset=None,
                migration_evidence_digest="a"*64,prior_unsettled=[{"effect_id":"legacy","max_charge":"0.05","evidence_digest":"d"*64}])
            owner=TeacherPaidOwner(ledger,lambda *a:self.fail("no paid call"))
            lookup=lambda *a:self.fail("no arbitrary generation lookup")
            self.assertFalse(TeacherReconciliation(owner,"fixture",transport=lookup).run_once())
            owner=TeacherPaidOwner(ledger,lambda *a:self.fail("no paid call"),read_legacy_receipt=lambda e,g:
                ProviderReceipt(e,"d"*64,"d"*64,"legacy-generation","fixture-provider",MODEL_ID,
                                "0.01","e"*64,"0.01","a"*64))
            worker=TeacherReconciliation(owner,"fixture",transport=lookup)
            self.assertTrue(worker.run_once())
            self.assertFalse(worker.run_once())
            self.assertEqual(ledger.status()["held_units"],0)
            self.assertEqual(ledger.status()["settled_units"],0)
            self.assertEqual(ledger.status()["historical_units"],money("0.02")[0])
