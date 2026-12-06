"""Existing owner socket + private KB session transport regression."""
import os
import subprocess
import sys
from pathlib import Path
import tempfile
import threading
import unittest
from runtime import training_owner as owner, training_kb_transport as kb
from runtime.model_gate import AdmissionError


class KBTransportTests(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory(); self.addCleanup(temp.cleanup)
        self.root=Path(temp.name); self.uid=os.geteuid()
        self.session=kb.KBSession()
        self.server=owner.owner_server(self.root,self.uid,lambda *_:None,lambda *_:None,
                                       kb_session=self.session)
        self.thread=threading.Thread(target=self.server.serve_forever,daemon=True)
        self.thread.start()
        self.addCleanup(self.stop)

    def stop(self):
        self.server.shutdown(); self.server.server_close(); self.thread.join(2)

    def connect(self):
        sock=kb._socket(self.root,self.uid)
        stream=sock.makefile("rwb")
        owner.write_message(stream,{"op":"kb_session","schema":kb.SCHEMA})
        self.assertEqual(kb.read_frame(stream),{"schema":kb.SCHEMA,"state":"READY"})
        self.addCleanup(sock.close);self.addCleanup(stream.close)
        return sock,stream

    def test_bridge_owner_restart_missing_or_stale_socket_is_reconnectable(self):
        import io
        import socket
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = owner.OwnerClient(root, self.uid).path
            for stale in (False, True):
                with self.subTest(stale=stale):
                    if stale:
                        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
                            sock.bind(str(path))
                            path.chmod(0o600)
                    sink = io.BytesIO()
                    self.assertEqual(kb.bridge_stdio(root, stdin=io.BytesIO(), stdout=sink), 1)
                    sink.seek(0)
                    self.assertEqual(kb.read_frame(sink), {"schema": kb.SCHEMA,
                        "state": "REJECTED", "error": "TRAINING_KB_SESSION_UNAVAILABLE"})
                    self.assertEqual(sink.read(), b"")
            path.unlink()
            path.write_text("not a socket")
            path.chmod(0o600)
            sink = io.BytesIO()
            with self.assertRaisesRegex(AdmissionError, "TRAINING_OWNER_SOCKET_INVALID"):
                kb.bridge_stdio(root, stdin=io.BytesIO(), stdout=sink)
            self.assertEqual(sink.getvalue(), b"")

    def test_bridge_reports_duplicate_peer_without_displacing_it(self):
        import io
        sock, stream = self.connect()
        sink = io.BytesIO()
        self.assertEqual(kb.bridge_stdio(self.root, stdin=io.BytesIO(), stdout=sink), 1)
        sink.seek(0)
        self.assertEqual(kb.read_frame(sink), {"schema":kb.SCHEMA,"state":"REJECTED",
            "error":"TRAINING_KB_SESSION_ALREADY_CONNECTED"})
        def respond():
            req=kb.read_frame(stream)
            kb.write_frame(stream,{"schema":kb.SCHEMA,"id":req["id"],"ok":True,"result":{"state":"READY"}})
        thread=threading.Thread(target=respond,daemon=True);thread.start()
        self.assertEqual(kb.call(self.root,self.uid,"probe"),{"state":"READY"})
        thread.join(2)

    def test_idle_bridge_releases_peer_when_ssh_input_closes(self):
        import time
        read_fd,write_fd=os.pipe()
        out_read,out_write=os.pipe()
        with os.fdopen(read_fd,"rb") as source, os.fdopen(write_fd,"wb") as remote, \
             os.fdopen(out_read,"rb") as replies, os.fdopen(out_write,"wb") as sink:
            result=[]
            thread=threading.Thread(target=lambda:result.append(
                kb.bridge_stdio(self.root,stdin=source,stdout=sink)),daemon=True)
            thread.start()
            self.assertEqual(kb.read_frame(replies),{"schema":kb.SCHEMA,"state":"READY"})
            remote.close()
            thread.join(2)
            self.assertFalse(thread.is_alive(),"idle SSH EOF must release the bridge")
            self.assertEqual(result,[1])
            deadline=time.monotonic()+2
            while self.session.peer is not None and time.monotonic()<deadline:
                time.sleep(.02)
            self.assertIsNone(self.session.peer)
            # A replacement must be able to attach without any dummy RPC
            # or forcefully taking ownership from a still-live peer.
            self.connect()

    def test_actual_socket_roundtrip_and_denial(self):
        sock,stream=self.connect()
        def respond():
            request=kb.read_frame(stream)
            self.assertEqual(request["op"],"read_authorized_verified_batch")
            self.assertEqual(request["args"],[{"packet_digest":"a"*64}])
            kb.write_frame(stream,{"schema":kb.SCHEMA,"id":request["id"],"ok":True,
                                   "result":{"rows":["x"*40000]}})
            request=kb.read_frame(stream)
            kb.write_frame(stream,{"schema":kb.SCHEMA,"id":request["id"],"ok":False,
                                   "error":"OWNER_DENIED"})
        thread=threading.Thread(target=respond,daemon=True);thread.start()
        result=kb.call(self.root,self.uid,"read_authorized_verified_batch",{"packet_digest":"a"*64})
        self.assertEqual(len(result["rows"][0]),40000)
        with self.assertRaisesRegex(AdmissionError,"OWNER_DENIED"):
            kb.call(self.root,self.uid,"read_auto_coverage","a"*64)
        thread.join(2)
        self.assertIsNone(owner.OwnerClient(self.root,self.uid).read("start","qwen35",{}))

    def test_read_capacity_rejection_is_not_rights_denial_or_disconnect(self):
        sock, stream = self.connect()
        def respond():
            for expected_op in ("read_authorized_verified_batch", "read_dev_holdout", "probe", "record_kb_consumption"):
                req = kb.read_frame(stream)
                self.assertEqual(req["op"], expected_op)
                reply = {"schema": kb.SCHEMA, "id": req["id"]}
                if expected_op == "probe":
                    reply.update(ok=True, result={"state": "READY"})
                else:
                    reply.update(ok=False, error="FRAME_TOO_LARGE")
                kb.write_frame(stream, reply)
        thread = threading.Thread(target=respond, daemon=True); thread.start()
        for op, args in (("read_authorized_verified_batch", [{}]), ("read_dev_holdout", ["v","d"])):
            with self.assertRaisesRegex(AdmissionError, "^TRAINING_KB_FRAME_TOO_LARGE$"):
                self.session.invoke(op, args)
        self.assertEqual(self.session.invoke("probe", []), {"state": "READY"})
        with self.assertRaisesRegex(AdmissionError, "^TRAINING_KB_OUTCOME_UNKNOWN$"):
            self.session.invoke("record_kb_consumption", [{}, {}])
        thread.join(2)
        self.assertFalse(thread.is_alive())
        self.assertIsNone(self.session.peer)

    def test_batch_calls_installed_normalizer_and_rejects_invalid_rows(self):
        from runtime import qwen_distillation as d
        sock,stream=self.connect()
        # A real format-v2 row, validated by the production normalizer.
        messages=[{"role":"system","content":"system"},{"role":"user","content":"question"},
                  {"role":"assistant","content":"answer"}]
        row={"schema":d.FORMAT_SCHEMA,"record_kind":"NATURAL_DIALOGUE",
             "student_model":d.MODEL,"teacher_model":None,"dataset_split":"sft",
             "provenance":d.LOCAL_VERIFIED_PROVENANCE,"base_revision":"a"*40,
             "purpose":"G1","messages":messages,"assistant_targets":[2]}
        row.update({key:"x" for key in ("case_id","scenario_group","source_asset_id",
                                      "dataset_version","rights_decision_ref")})
        row.update({key:"b"*64 for key in ("source_sha256","tokenizer_sha256","template_sha256",
                     "attempt_digest","candidate_digest","test_digest","evidence_digest","verifier_digest")})
        row.update(prompt_digest=d.digest(messages[:2]),output_digest=d.digest(messages[2:]))
        row["example_digest"]=d.digest(row)
        replies=[]
        def respond():
            for rows in ([row],[{}]):
                req=kb.read_frame(stream)
                kb.write_frame(stream,{"schema":kb.SCHEMA,"id":req["id"],"kind":"normalize_rows",
                                       "args":[rows,d.MODEL]})
                normalized=kb.read_frame(stream);replies.append(normalized)
                kb.write_frame(stream,{"schema":kb.SCHEMA,"id":req["id"],"ok":True,
                                       "result":normalized})
        thread=threading.Thread(target=respond,daemon=True);thread.start()
        self.assertTrue(kb.call(self.root,self.uid,"prepare_formal_batch","v",d.MODEL,"a"*64)["ok"])
        self.assertFalse(kb.call(self.root,self.uid,"prepare_formal_batch","v",d.MODEL,"a"*64)["ok"])
        thread.join(2)
        self.assertEqual(replies[0]["result"],[list(x) for x in d.validate_examples([row],d.MODEL)])
        self.assertEqual(replies[1]["error"],"NORMALIZATION_DENIED")

    def test_direct_script_owner_normalization(self):
        # The deployed owner uses a direct script, not python -m runtime.
        # Exercise the same real socket regression with the actual top-level
        # imports; a package-only test missed this production failure.
        root=Path(__file__).resolve().parents[1]
        code="""import importlib.util,sys,unittest
from pathlib import Path
root=Path(sys.argv[1])
sys.path.insert(0,str(root/'runtime'))
import training_owner,training_kb_transport
spec=importlib.util.spec_from_file_location('direct_owner_regression',root/'tests'/'test_training_kb_transport.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
m.owner=training_owner;m.kb=training_kb_transport;m.AdmissionError=training_owner.AdmissionError
suite=unittest.TestSuite([m.KBTransportTests('test_batch_calls_installed_normalizer_and_rejects_invalid_rows')])
assert unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful()
"""
        completed=subprocess.run([sys.executable,"-B","-c",code,str(root)],
                                 cwd=root,capture_output=True,text=True,timeout=25)
        self.assertEqual(completed.returncode,0,completed.stderr)

    def test_teacher_candidate_return_uses_existing_socket(self):
        sock,stream=self.connect()
        def respond():
            req=kb.read_frame(stream)
            self.assertEqual(req["op"],"register_teacher_candidate")
            self.assertEqual(req["args"],[{"schema":"gace.dq.teacher-candidate-return/v1"}])
            kb.write_frame(stream,{"schema":kb.SCHEMA,"id":req["id"],"ok":True,
                "result":{"status":"REGISTERED","training_execution_authorized":False}})
        thread=threading.Thread(target=respond,daemon=True);thread.start()
        result=kb.call(self.root,self.uid,"register_teacher_candidate",{"schema":"gace.dq.teacher-candidate-return/v1"})
        self.assertFalse(result["training_execution_authorized"])
        thread.join(2)
        with self.assertRaisesRegex(AdmissionError,"OPERATION_INVALID"):
            kb.call(self.root,self.uid,"register_teacher_candidate",{},{})

    def test_teacher_case_input_uses_existing_private_socket(self):
        sock,stream=self.connect()
        args=["Qwen/Qwen3.5-4B","fixture-case","a"*64]
        def respond():
            req=kb.read_frame(stream)
            self.assertEqual(req["op"],"read_teacher_case_input")
            self.assertEqual(req["args"],args)
            kb.write_frame(stream,{"schema":kb.SCHEMA,"id":req["id"],"ok":True,
                "result":{"paid_execution_authorized":False,"training_execution_authorized":False}})
        thread=threading.Thread(target=respond,daemon=True);thread.start()
        result=kb.call(self.root,self.uid,"read_teacher_case_input",*args)
        self.assertFalse(result["paid_execution_authorized"])
        thread.join(2)
        with self.assertRaisesRegex(AdmissionError,"OPERATION_INVALID"):
            kb.call(self.root,self.uid,"read_teacher_case_input",*args,{"decision":"allowed"})

    def test_evaluation_busy_is_case_local_and_other_denials_stay_closed(self):
        sock,stream=self.connect()
        def respond():
            for error in ("CASE_EVAL_USER_WORK_ACTIVE","OWNER_DENIED"):
                req=kb.read_frame(stream)
                self.assertEqual(req["op"],"evaluate_case_teacher_candidate")
                kb.write_frame(stream,{"schema":kb.SCHEMA,"id":req["id"],"ok":False,"error":error})
            req=kb.read_frame(stream)
            self.assertEqual(req["op"],"probe")
            kb.write_frame(stream,{"schema":kb.SCHEMA,"id":req["id"],"ok":True,"result":{"state":"READY"}})
            req=kb.read_frame(stream)
            self.assertEqual(req["op"],"read_teacher_case_input")
            kb.write_frame(stream,{"schema":kb.SCHEMA,"id":req["id"],"ok":False,"error":"CASE_EVAL_USER_WORK_ACTIVE"})
        thread=threading.Thread(target=respond,daemon=True);thread.start()
        for status,code in ((409,"CASE_EVAL_USER_WORK_ACTIVE"),(403,"TRAINING_KB_OWNER_DENIED")):
            with self.assertRaisesRegex(AdmissionError,code) as cm:
                kb.call(self.root,self.uid,"evaluate_case_teacher_candidate",{})
            self.assertEqual(cm.exception.status,status)
        self.assertEqual(kb.call(self.root,self.uid,"probe"),{"state":"READY"})
        with self.assertRaisesRegex(AdmissionError,"OUTCOME_UNKNOWN"):
            kb.call(self.root,self.uid,"read_teacher_case_input","model","asset","digest")
        thread.join(2)

    def test_evaluation_reviewer_unavailable_is_case_local_and_other_denials_stay_closed(self):
        sock,stream=self.connect()
        def respond():
            for error in ("CASE_EVAL_INDEPENDENT_REVIEWER_UNAVAILABLE","OWNER_DENIED"):
                req=kb.read_frame(stream)
                self.assertEqual(req["op"],"evaluate_case_teacher_candidate")
                kb.write_frame(stream,{"schema":kb.SCHEMA,"id":req["id"],"ok":False,"error":error})
            req=kb.read_frame(stream)
            self.assertEqual(req["op"],"probe")
            kb.write_frame(stream,{"schema":kb.SCHEMA,"id":req["id"],"ok":True,"result":{"state":"READY"}})
            req=kb.read_frame(stream)
            self.assertEqual(req["op"],"read_teacher_case_input")
            kb.write_frame(stream,{"schema":kb.SCHEMA,"id":req["id"],"ok":False,"error":"CASE_EVAL_INDEPENDENT_REVIEWER_UNAVAILABLE"})
        thread=threading.Thread(target=respond,daemon=True);thread.start()
        for status,code in ((409,"CASE_EVAL_INDEPENDENT_REVIEWER_UNAVAILABLE"),(403,"TRAINING_KB_OWNER_DENIED")):
            with self.assertRaisesRegex(AdmissionError,code) as cm:
                kb.call(self.root,self.uid,"evaluate_case_teacher_candidate",{})
            self.assertEqual(cm.exception.status,status)
        self.assertEqual(kb.call(self.root,self.uid,"probe"),{"state":"READY"})
        with self.assertRaisesRegex(AdmissionError,"OUTCOME_UNKNOWN"):
            kb.call(self.root,self.uid,"read_teacher_case_input","model","asset","digest")
        thread.join(2)

    def test_explicit_missing_case_rubric_preserves_private_session(self):
        sock,stream=self.connect()
        def respond():
            for op,error in (("read_case_teacher_rubric","CASE_EVAL_RUBRIC_NOT_AVAILABLE"),
                             ("evaluate_case_teacher_candidate","CASE_EVAL_RUBRIC_NOT_AVAILABLE"),
                             ("read_case_teacher_rubric","OWNER_DENIED"),
                             ("register_teacher_candidate","CASE_EVAL_RUBRIC_NOT_AVAILABLE")):
                req=kb.read_frame(stream)
                self.assertEqual(req["op"],op)
                kb.write_frame(stream,{"schema":kb.SCHEMA,"id":req["id"],"ok":False,"error":error})
        thread=threading.Thread(target=respond,daemon=True);thread.start()
        for op,status,code in (("read_case_teacher_rubric",409,"CASE_EVAL_RUBRIC_NOT_AVAILABLE"),
                               ("evaluate_case_teacher_candidate",409,"CASE_EVAL_RUBRIC_NOT_AVAILABLE"),
                               ("read_case_teacher_rubric",403,"TRAINING_KB_OWNER_DENIED"),
                               ("register_teacher_candidate",503,"TRAINING_KB_OUTCOME_UNKNOWN")):
            with self.assertRaisesRegex(AdmissionError,code) as cm:
                kb.call(self.root,self.uid,op,{})
            self.assertEqual(cm.exception.status,status)
        thread.join(2)

    def test_caller_cannot_supply_training_receipt(self):
        with self.assertRaisesRegex(AdmissionError,"OPERATION_INVALID"):
            kb.call(self.root,self.uid,"record_kb_consumption",{},{"stage":"TRAINED"})
        with self.assertRaisesRegex(AdmissionError,"CONSUMPTION_OWNER_NOT_CONNECTED"):
            kb.call(self.root,self.uid,"record_kb_consumption",{})
    
    def test_no_peer_or_unknown_operation_fails_closed(self):
        with self.assertRaisesRegex(AdmissionError,"SESSION_UNAVAILABLE"):
            kb.call(self.root,self.uid,"probe")
        with self.assertRaisesRegex(AdmissionError,"OPERATION_INVALID"):
            kb.call(self.root,self.uid,"execute","not an operation")

    def test_wrong_response_does_not_replay(self):
        sock,stream=self.connect()
        def respond():
            request=kb.read_frame(stream)
            kb.write_frame(stream,{"schema":kb.SCHEMA,"id":"wrong","ok":True,"result":{}})
        thread=threading.Thread(target=respond,daemon=True);thread.start()
        with self.assertRaisesRegex(AdmissionError,"OUTCOME_UNKNOWN"):
            kb.call(self.root,self.uid,"read_kb_consumption",{})
        with self.assertRaisesRegex(AdmissionError,"SESSION_UNAVAILABLE"):
            kb.call(self.root,self.uid,"probe")
        thread.join(2)


if __name__=="__main__":unittest.main()
