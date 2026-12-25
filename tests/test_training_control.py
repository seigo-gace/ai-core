import json, tempfile, time, threading, unittest, urllib.request, urllib.error
from pathlib import Path
from http.server import ThreadingHTTPServer
from unittest.mock import Mock
from runtime import training_control as tc
from runtime import training_writer as tw
from runtime.model_gate import AdmissionError, model_resource_lock, make_handler

class TrainingControlTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.folder=Path(self.tmp.name)
        with model_resource_lock(self.folder,initialize=True):pass
        self.request={"request_id":"exec1","run_id":"run1","expected_generation":0,
                      "packet_digest":"a"*64,"approval_digest":"b"*64}
        self.authorize=Mock(side_effect=lambda a,m,r:{**r,"action":a,"model":m,
                   "binding_sha256":"c"*64,"expires_at":int(time.time())+600})
        self.dispatch=Mock(return_value={"request_id":"exec1","worker_id":"worker-fixture","evidence_sha256":"d"*64})
        self.control=tc.TrainingControl(self.folder,self.authorize,self.dispatch)
    def record(self,state="ACTIVE",generation=1):
        p=self.folder/"training-writer-v1.json"
        r={"schema":tw.LEGACY_SCHEMA,"epoch":generation,"writer_id":"writer1","run_id":"run1",
           "model":"qwen35","binding_sha256":"c"*64,"gate_instance":"instance1","state":state}
        tw.write_record(p,r);return r

    def test_decision_qualification_drains_only_idle_target_after_explicit_owner_rejection(self):
        self.record("RELEASED")
        result={"scope":"CANDIDATE_QUALIFICATION_NOT_ADOPTED"}
        callback=Mock(side_effect=[AdmissionError(429,"DECISION_QUALIFICATION_TARGET_RESIDENT"),result])
        prepare=Mock()
        control=tc.TrainingControl(self.folder,self.authorize,self.dispatch,
                                   prepare_training=prepare,decision_qualify=callback)
        self.assertEqual(control.decision_qualify('{"requests":[]}'),result)
        prepare.assert_called_once_with("qwen35")
        self.assertEqual(callback.call_count,2)
        self.authorize.assert_not_called();self.dispatch.assert_not_called()
        for code in ("MODEL_RESOURCE_LEASE_BUSY","DECISION_QUALIFICATION_HEADROOM_UNAVAILABLE",
                     "TRAINING_OWNER_UNAVAILABLE","DECISION_OWNER_NOT_CONFIGURED"):
            callback.reset_mock();prepare.reset_mock()
            callback.side_effect=AdmissionError(429,code)
            with self.assertRaisesRegex(AdmissionError,code):
                control.decision_qualify("{}")
            callback.assert_called_once_with("{}");prepare.assert_not_called()

    def test_decision_qualification_refuses_unsettled_writer_before_callback(self):
        callback=Mock(return_value={"scope":"CANDIDATE_QUALIFICATION_NOT_ADOPTED"})
        prepare=Mock()
        control=tc.TrainingControl(self.folder,self.authorize,self.dispatch,
                                   prepare_training=prepare,decision_qualify=callback)
        journal=self.folder/"training-writer-v1.json"
        # No record, failed/stopped, and orphaned ACTIVE are not RELEASED.
        for state in (None,"FAILED","STOPPED","ACTIVE"):
            if state is not None:self.record(state)
            before=journal.read_bytes() if journal.exists() else None
            with self.assertRaisesRegex(AdmissionError,"DECISION_QUALIFICATION_WRITER_BUSY"):
                control.decision_qualify("{}")
            self.assertEqual(journal.read_bytes() if journal.exists() else None,before)
            callback.assert_not_called();prepare.assert_not_called()
        self.record("RELEASED")
        # Even a RELEASED record cannot permit a new qualification during
        # another exact common lease or a current-generation pending dispatch.
        with model_resource_lock(self.folder,exclusive=True):
            with self.assertRaisesRegex(AdmissionError,"DECISION_QUALIFICATION_WRITER_BUSY"):
                control.decision_qualify("{}")
        pending=tc.dispatch_path(self.folder,1)
        intent={"schema":"gace.ai-core.training-dispatch/v1","request_id":"req","run_id":"newrun",
                "expected_generation":1,"packet_digest":"a"*64,"approval_digest":"b"*64,
                "action":"start","model":"qwen35","binding_sha256":"c"*64,
                "expires_at":int(time.time())+600,"state":"RESERVED"}
        tc.reserve_intent(pending,intent)
        with self.assertRaisesRegex(AdmissionError,"DECISION_QUALIFICATION_WRITER_BUSY"):
            control.decision_qualify("{}")
        self.assertEqual(tc.read_intent(pending),intent)
        callback.assert_not_called();prepare.assert_not_called();self.authorize.assert_not_called();self.dispatch.assert_not_called()
        pending.unlink()
        self.assertEqual(control.decision_qualify("{}"),{"scope":"CANDIDATE_QUALIFICATION_NOT_ADOPTED"})
        callback.assert_called_once_with("{}")

    def test_qualification_holds_existing_auto_dispatch_until_callback_finishes(self):
        from unittest.mock import patch
        active={"state":"ACTIVE","kernel_lock":"EXCLUSIVE_HELD","dispatch":None}
        released={"state":"RELEASED","kernel_lock":"SHARED_AVAILABLE","dispatch":None}
        prepare=Mock(return_value={"state":"NO_NEXT"})
        def qualify(_):
            self.assertIsNone(control.continue_replay_once())
            prepare.assert_not_called()
            return {"scope":"CANDIDATE_QUALIFICATION_NOT_ADOPTED"}
        callback=Mock(side_effect=qualify)
        control=tc.TrainingControl(self.folder,self.authorize,self.dispatch,
                                   prepare_next_replay=prepare,decision_qualify=callback)
        with patch("runtime.training_control.writer_status",side_effect=[active,released]),patch("runtime.training_control.time.sleep"):
            self.assertEqual(control.qualify_decision("{}")["scope"],"CANDIDATE_QUALIFICATION_NOT_ADOPTED")
        callback.assert_called_once_with("{}")
        with patch("runtime.training_control.writer_status",return_value={**released,"record":None}):
            self.assertIsNone(control.continue_replay_once())
        prepare.assert_called_once()
        self.dispatch.assert_not_called()

    def test_start_reserved_and_duplicate_rejected(self):
        r=self.control.execute("start","qwen35",self.request)
        self.assertEqual(r["state"],"DISPATCH_ACKNOWLEDGED")
        self.assertEqual(tc.verify_dispatch(self.folder,request_id="exec1",packet_digest="a"*64,
                 run_id="run1",model="qwen35",binding_sha256="c"*64,previous_generation=0,recover=False)["state"],"ACKNOWLEDGED")
        with self.assertRaisesRegex(AdmissionError,"ALREADY_RECORDED"):
            self.control.execute("start","qwen35",self.request)
        self.dispatch.assert_called_once()
    def test_lost_dispatch_ack_never_resends(self):
        self.dispatch.side_effect=TimeoutError("test lost result")
        with self.assertRaises(TimeoutError):self.control.execute("start","qwen35",self.request)
        self.assertEqual(tc.read_intent(tc.dispatch_path(self.folder,0))["state"],"RESERVED")
        with self.assertRaisesRegex(AdmissionError,"ALREADY_RECORDED"):
            self.control.execute("start","qwen35",self.request)
        self.dispatch.assert_called_once()
    def test_denied_or_stale_packet_never_dispatches(self):
        self.authorize.return_value=None;self.authorize.side_effect=None
        with self.assertRaisesRegex(AdmissionError,"NOT_AUTHORIZED"):
            self.control.execute("start","qwen35",self.request)
        self.dispatch.assert_not_called()
        self.assertIsNone(tc.read_intent(tc.dispatch_path(self.folder,0)))
    def test_recovery_only_matching_generation_after_crash(self):
        self.record()
        with self.assertRaisesRegex(AdmissionError,"RECOVERY_REQUIRED"):
            self.control.execute("start","qwen35",{**self.request,"expected_generation":1})
        self.assertEqual(tc.writer_status(self.folder)["state"],"RECOVERY_REQUIRED")
        with self.assertRaisesRegex(AdmissionError,"GENERATION_STALE"):
            self.control.execute("recovery","qwen35",self.request)
        with self.assertRaisesRegex(AdmissionError,"BINDING_MISMATCH"):
            self.control.execute("recovery","qwen35",{**self.request,"expected_generation":1,"run_id":"other"})
        self.control.execute("recovery","qwen35",{**self.request,"expected_generation":1})
        self.dispatch.assert_called_once()
    def test_stop_bound_to_exact_writer_and_generation(self):
        record=self.record()
        req={**self.request,"expected_generation":1,"writer_id":"writer1"}
        with self.assertRaisesRegex(AdmissionError,"NO_ACTIVE_WRITER"):
            self.control.execute("stop","qwen35",req)
        with model_resource_lock(self.folder,exclusive=True):
            with self.assertRaisesRegex(AdmissionError,"STALE_WRITER"):
                self.control.execute("stop","qwen35",{**req,"writer_id":"wrong"})
            self.assertEqual(self.control.execute("stop","qwen35",req)["state"],"STOP_REQUESTED")
            self.assertTrue(tc.stop_requested(self.folder,record))
            self.assertEqual(self.control.execute("stop","qwen35",req)["state"],"STOP_REQUESTED")
        self.assertFalse(tc.stop_requested(self.folder,{**record,"epoch":2,"writer_id":"writer2"}))
        self.dispatch.assert_not_called()
    def test_http_auth_and_missing_owner_are_real_http_responses(self):
        coordinator=Mock()
        coordinator.training_status.return_value={"schema":1,"writer":tc.writer_status(self.folder)}
        for owner in (None,self.control):
            with self.subTest(owner=owner):
                server=ThreadingHTTPServer(("127.0.0.1",0),make_handler(coordinator,"qwen35","fixture-key",training_owner=owner))
                thread=threading.Thread(target=server.serve_forever);thread.start()
                try:
                    base="http://127.0.0.1:%d"%server.server_port
                    def call(path,key,body=None):
                        h={} if key is None else {"Authorization":"Bearer "+key}
                        if body is not None:h["Content-Type"]="application/json"
                        req=urllib.request.Request(base+path,data=None if body is None else json.dumps(body).encode(),headers=h)
                        try:
                            with urllib.request.urlopen(req,timeout=5) as r:return r.status,json.load(r)
                        except urllib.error.HTTPError as e:return e.code,json.load(e)
                    self.assertEqual(call("/internal/training/status",None)[0],401)
                    self.assertEqual(call("/internal/training/status","fixture-key")[0],200)
                    self.assertEqual(call("/internal/training/start",None,self.request)[0],401)
                    self.assertEqual(call("/internal/training/start","fixture-key",self.request)[0],503 if owner is None else 202)
                finally:server.shutdown();server.server_close();thread.join()


class LaneEControlReadbackTests(unittest.TestCase):
    def test_dispatch_outcome_unknown_is_visible_and_never_resent(self):
        import tempfile
        import time
        from pathlib import Path
        from unittest.mock import Mock
        from runtime import training_control as tc
        from runtime.model_gate import AdmissionError
        with tempfile.TemporaryDirectory() as d:
            (Path(d)/"model-resource-v1.lock").touch(mode=0o600,exist_ok=False)
            req={"request_id":"request-1","run_id":"run-1","expected_generation":0,
                 "packet_digest":"a"*64,"approval_digest":"b"*64}
            def auth(a,m,r):
                return dict(r,action=a,model=m,binding_sha256="c"*64,expires_at=int(time.time())+600)
            worker=Mock(side_effect=RuntimeError("fixture crash"))
            c=tc.TrainingControl(Path(d),auth,worker)
            with self.assertRaises(RuntimeError):c.execute("start","qwen35",req)
            status=tc.writer_status(Path(d))
            self.assertEqual(status["state"],"NO_RECORD")
            self.assertEqual(status["dispatch"]["state"],"OUTCOME_UNKNOWN")
            self.assertEqual(status["dispatch"]["request_id"],req["request_id"])
            with self.assertRaisesRegex(AdmissionError,"EFFECT_ALREADY_RECORDED"):
                c.execute("start","qwen35",req)
            self.assertEqual(worker.call_count,1)

    def test_ack_is_not_active_and_corrupt_intent_fails_closed(self):
        import tempfile
        import time
        from pathlib import Path
        from runtime import training_control as tc
        from runtime.model_gate import AdmissionError
        with tempfile.TemporaryDirectory() as d:
            (Path(d)/"model-resource-v1.lock").touch(mode=0o600,exist_ok=False)
            req={"request_id":"request-2","run_id":"run-2","expected_generation":0,
                 "packet_digest":"a"*64,"approval_digest":"b"*64}
            def auth(a,m,r):
                return dict(r,action=a,model=m,binding_sha256="c"*64,expires_at=int(time.time())+600)
            def ack(r):
                return {"request_id":r["request_id"],"worker_id":"worker-2","evidence_sha256":"d"*64}
            c=tc.TrainingControl(Path(d),auth,ack)
            c.execute("start","qwen35",req)
            status=tc.writer_status(Path(d))
            self.assertEqual(status["state"],"NO_RECORD")
            self.assertEqual(status["dispatch"]["state"],"ACKNOWLEDGED_WAITING_WRITER")
            tc.dispatch_path(Path(d),0).write_text("{}")
            with self.assertRaisesRegex(AdmissionError,"INTENT_INVALID"):
                tc.writer_status(Path(d))

    def test_main_forwards_only_explicit_owner_composition(self):
        from unittest.mock import patch, Mock
        from runtime import model_gate as mg
        import os
        train,paid=object(),object()
        policy={"max_resident":1,"max_active":1,"idle_seconds":1}
        with patch.object(mg,"load_policy",return_value=policy), \
             patch.object(mg,"model_specs_from_compose",return_value={}), \
             patch.object(mg,"verify_parent_budget",return_value={"parent_cpu_cores":6,"parent_memory_max":36}), \
             patch.object(mg,"ExistingContainerDriver",autospec=True),patch.object(mg,"Coordinator"), \
             patch.object(mg,"run_servers") as serve, \
             patch.dict(os.environ,{"AI_CORE_API_KEY":"fixture-only-key-12345"}):
            self.assertEqual(mg.main(["--serve","--exclusive-traffic"],training_owner=train,teacher_paid_owner=paid),0)
            self.assertIs(serve.call_args.kwargs["training_owner"],train)
            self.assertIs(serve.call_args.kwargs["teacher_paid_owner"],paid)


class AtomicIntentPublicationTests(unittest.TestCase):
    def test_worker_never_sees_partial_stop_intent(self):
        import os
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"stop.json"
            value={"request_id":"stop","generation":2}
            original=os.fsync
            observed=[]
            def observe(fd):
                if not observed:
                    observed.append(tc.read_intent(path))
                return original(fd)
            with patch.object(tc.os,"fsync",side_effect=observe):
                tc.reserve_intent(path,value)
            self.assertEqual(observed,[None])
            self.assertEqual(tc.read_intent(path),value)
            self.assertEqual(path.stat().st_nlink,1)
            with self.assertRaisesRegex(AdmissionError,"EFFECT_ALREADY_RECORDED"):
                tc.reserve_intent(path,{"request_id":"different"})
            self.assertEqual(tc.read_intent(path),value)
            self.assertEqual(list(Path(d).iterdir()),[path])

class AutomaticReplayTests(unittest.TestCase):
    def test_existing_gate_dispatch_only_when_idle_and_generation_exact(self):
        from unittest.mock import Mock,patch
        from runtime import training_control as control
        request={"expected_generation":4}
        prepare=Mock(return_value={"state":"READY","model":"qwen35","request":request})
        gate=control.TrainingControl(".",lambda *_:None,lambda *_:None,prepare_next_replay=prepare)
        status={"state":"RELEASED","kernel_lock":"SHARED_AVAILABLE","dispatch":None,
                "record":{"epoch":4,"model":"qwen35"}}
        with patch.object(control,"writer_status",return_value=status),patch.object(gate,"execute") as execute:
            gate.continue_replay_once()
            execute.assert_called_once_with("start","qwen35",request)
            execute.reset_mock()
            status["dispatch"]={"state":"OUTCOME_UNKNOWN"}
            gate.continue_replay_once()
            execute.assert_not_called()
            self.assertEqual(prepare.call_count,1)
            status["dispatch"]=None
            request["expected_generation"]=3
            with self.assertRaisesRegex(Exception,"AUTO_REPLAY_RESPONSE_INVALID"):
                gate.continue_replay_once()
            execute.assert_not_called()


    def test_native_initial_and_cross_model_use_same_gate(self):
        from unittest.mock import Mock,patch
        request={"expected_generation":0}
        prepare=Mock(return_value={"state":"NATIVE_READY","model":"coder","request":request})
        gate=tc.TrainingControl(".",lambda *_:None,lambda *_:None,prepare_next_replay=prepare)
        status={"state":"NO_RECORD","kernel_lock":"SHARED_AVAILABLE","dispatch":None,"record":None}
        with patch.object(tc,"writer_status",return_value=status),patch.object(gate,"execute") as execute:
            gate.continue_replay_once()
            execute.assert_called_once_with("start","coder",request)
            execute.reset_mock()
            status.update(state="RELEASED",record={"epoch":3,"model":"qwen35"})
            request["expected_generation"]=3
            gate.continue_replay_once()
            execute.assert_called_once_with("start","coder",request)
            execute.reset_mock()
            prepare.return_value["state"]="READY"
            with self.assertRaisesRegex(Exception,"AUTO_REPLAY_RESPONSE_INVALID"):
                gate.continue_replay_once()
            execute.assert_not_called()

    def test_auto_resource_pause_only_resumes_exact_stopped_run(self):
        from unittest.mock import patch
        status={"state":"STOPPED","kernel_lock":"SHARED_AVAILABLE","dispatch":None,
                "record":{"epoch":4,"model":"qwen35","run_id":"decision-test"}}
        request={"expected_generation":4,"run_id":"decision-test"}
        prepare=Mock(return_value={"state":"DECISION_RECOVERY_READY","model":"qwen35","request":request})
        gate=tc.TrainingControl(".",lambda *_:None,lambda *_:None,prepare_next_replay=prepare)
        with patch.object(tc,"writer_status",return_value=status),patch.object(gate,"execute") as execute:
            gate.continue_replay_once()
            execute.assert_called_once_with("recovery","qwen35",request)
            execute.reset_mock()
            request["run_id"]="decision-wrong"
            with self.assertRaisesRegex(Exception,"AUTO_REPLAY_RESPONSE_INVALID"):gate.continue_replay_once()
            execute.assert_not_called()
            prepare.return_value={"state":"WAIT"}
            gate.continue_replay_once();execute.assert_not_called()
