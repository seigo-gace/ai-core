"""Fixed worker entrypoint tests: no actual owner grant or model execution."""
import hashlib
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch
from runtime import training_owner_worker as worker,training_control as tc
from runtime.model_gate import AdmissionError

class FixedWorkerTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(prefix="ai-core-fixed-worker-")
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.authority=self.root/"authority.py"
        self.raw=b"def read_job(x): return x\ndef read_authorized_verified_batch(x): return x\ndef read_dev_holdout(x,y): return (x,y)\n"
        self.authority.write_bytes(self.raw)
        self.authority.chmod(0o600)
        self.hash=hashlib.sha256(self.raw).hexdigest()

    def test_private_source_pin_and_callbacks(self):
        r=worker.configured_authority(self.authority,self.hash)
        self.assertEqual(set(r),set(worker.CALLBACKS))
        self.assertEqual(r["read_dev_holdout"]("a","b"),("a","b"))
        self.authority.write_bytes(self.raw+b"# changed\n")
        with self.assertRaisesRegex(AdmissionError,"HASH_MISMATCH"):
            worker.configured_authority(self.authority,self.hash)

    def test_running_worker_rejects_changed_authority_before_next_read(self):
        readers=worker.configured_authority(self.authority,self.hash)
        self.assertEqual(readers["read_job"]("packet"),"packet")
        self.authority.write_bytes(self.raw+b"# changed")
        for key,args in (("read_job",("packet",)),
                         ("read_authorized_verified_batch",("job",)),
                         ("read_dev_holdout",("version","digest"))):
            with self.assertRaisesRegex(AdmissionError,"HASH_MISMATCH"):
                readers[key](*args)

    def test_authority_changed_during_readback_is_not_accepted(self):
        original=worker.authority_source
        calls=[]
        def change_after_callback(path,expected):
            calls.append(1)
            if len(calls)==3:self.authority.write_bytes(self.raw+b"# changed")
            return original(path,expected)
        with patch.object(worker,"authority_source",side_effect=change_after_callback):
            readers=worker.configured_authority(self.authority,self.hash)
            with self.assertRaisesRegex(AdmissionError,"HASH_MISMATCH"):
                readers["read_job"]("packet")
        self.assertEqual(len(calls),3)

    def test_public_and_symlink_source_refused(self):
        self.authority.chmod(0o644)
        with self.assertRaisesRegex(AdmissionError,"SOURCE_INVALID"):
            worker.configured_authority(self.authority,self.hash)
        self.authority.chmod(0o600)
        link=self.root/"link.py";link.symlink_to(self.authority)
        with self.assertRaisesRegex(AdmissionError,"SOURCE_UNAVAILABLE"):
            worker.configured_authority(link,self.hash)

    def test_no_dispatch_does_not_load_authority(self):
        with patch.object(worker,"configured_authority") as load:
            with self.assertRaisesRegex(AdmissionError,"APPROVED_DISPATCH_REQUIRED"):
                worker.run_generation(self.root,0,self.authority,self.hash)
            load.assert_not_called()

    def test_exact_dispatch_composes_real_entrypoint(self):
        a={"schema":"gace.ai-core.training-dispatch/v1","request_id":"test-start",
           "run_id":"test-run","expected_generation":0,"packet_digest":"a"*64,
           "approval_digest":"b"*64,"action":"start","model":"qwen35",
           "binding_sha256":"c"*64,"expires_at":int(time.time())+30,"state":"RESERVED"}
        tc.reserve_intent(tc.dispatch_path(self.root,0),a)
        with patch.object(worker,"execute_formal_worker",return_value=0) as actual:
            self.assertEqual(worker.run_generation(self.root,0,self.authority,self.hash),0)
            args,kw=actual.call_args
            self.assertEqual(args,(self.root,0))
            self.assertEqual(set(kw),set(worker.CALLBACKS)|{"teacher_only"})
            self.assertIs(kw["teacher_only"],True)
            self.assertEqual(kw["read_job"]("packet"),"packet")
        with self.assertRaisesRegex(AdmissionError,"HASH_MISMATCH"):
            worker.run_generation(self.root,0,self.authority,"0"*64)

    def test_missing_callbacks_refused(self):
        raw=b"def read_job(x): return x\n"
        self.authority.write_bytes(raw)
        with self.assertRaisesRegex(AdmissionError,"FORMAL_OWNER_NOT_CONNECTED"):
            worker.configured_authority(self.authority,hashlib.sha256(raw).hexdigest())


    def test_completed_reconciliation_resumes_from_writer_history_without_training(self):
        from runtime import training_writer
        clock=[0]
        rec=worker.CompletedBatchReconciler(self.root,self.authority,self.hash,clock=lambda:clock[0])
        first={"generation":1,"binding_sha256":"a"*64,"model":"qwen35"}
        second={"generation":2,"binding_sha256":"b"*64,"model":"coder"}
        journal={"run_id":"run-two","model":"coder","epoch":2,"binding_sha256":"b"*64,
                 "state":"ACTIVE","completed_runs":{"run-one":first}}
        with patch.object(training_writer,"read_record",return_value=journal), \
             patch.object(worker,"reconcile_completed_batch",side_effect=[AdmissionError(503,"KB_LOST"),{},{}]) as reconcile:
            self.assertFalse(rec.run_once())
            reconcile.assert_not_called()
            journal["state"]="RELEASED"
            self.assertFalse(rec.run_once())
            clock[0]+=30
            self.assertTrue(rec.run_once())
            clock[0]+=30
            self.assertTrue(rec.run_once())
            self.assertFalse(rec.run_once())
            self.assertEqual([c.args[:2] for c in reconcile.call_args_list],
                             [("run-one","qwen35"),("run-two","coder"),("run-one","qwen35")])
            self.assertEqual([c.kwargs["expected_owner"] for c in reconcile.call_args_list],
                             [first,second,first])
        # A restarted owner does not assume earlier in-memory confirmation.
        fresh=worker.CompletedBatchReconciler(self.root,self.authority,self.hash)
        with patch.object(training_writer,"read_record",return_value=journal), \
             patch.object(worker,"reconcile_completed_batch",return_value={}) as reconcile:
            self.assertTrue(fresh.run_once())
            self.assertEqual(reconcile.call_args.args[:2],("run-one","qwen35"))

    def test_reconcile_rejects_other_model_receipt_before_owner_read(self):
        import json
        from dataclasses import asdict
        from runtime.adapter_receipts import CandidateBinding
        from runtime.qwen_distillation import CODER_MODEL
        binding=CandidateBinding("test-run",CODER_MODEL,"base","dataset","a"*64,"b"*64)
        (self.root/"trained-receipt.json").write_text(json.dumps({"binding":asdict(binding)}))
        with patch("runtime.run_teacher_sft_v1.run_paths",return_value=(self.root,None)), \
             patch.object(worker,"read_completed_batch") as read, \
             patch("runtime.adapter_receipts.read_published_trained") as trained:
            with self.assertRaisesRegex(AdmissionError,"CONSUMPTION_BINDING_REQUIRED"):
                worker.reconcile_completed_batch("test-run","qwen35",self.authority,self.hash)
            read.assert_not_called()
            trained.assert_not_called()


    def test_prepare_next_replay_uses_verified_parent_and_existing_job_path(self):
        from runtime import training_job,training_control
        from runtime.qwen_distillation import MODEL
        from unittest.mock import Mock
        state={"state":"RELEASED","kernel_lock":"SHARED_AVAILABLE","dispatch":None,
               "record":{"run_id":"run-v4","epoch":4,"binding_sha256":"a"*64,"model":"qwen35"}}
        ack={"binding":{"run_id":"run-v4","model":MODEL,"checkpoint_revision":"rev",
                        "dataset_version":"v4","manifest_sha256":"b"*64,"artifact_sha256":"c"*64},
             "consumption_digest":"d"*64}
        receipt={"consumption_digest":"d"*64,"owner_binding":{"generation":4,"binding_sha256":"a"*64,
                    "dispatch_packet_digest":"e"*64}}
        successor={"dataset_version":"v5","target_model":MODEL,"dev_holdout_digest":"f"*64,
                   "parent_version":"v4","parent_consumption_digest":"d"*64}
        kb=Mock()
        def invoke(op,args):
            if op=="probe":return {"operations":["read_next_formal_replay"]}
            self.assertEqual(op,"read_next_formal_replay")
            self.assertEqual(args,[MODEL,"v4","d"*64])
            return successor
        kb.invoke.side_effect=invoke
        readers={"read_job":lambda _:{"dataset_version":"v4","dev_holdout_digest":"f"*64,
                   "binding_sha256":"a"*64,"memory_reservation_bytes":123},
                 "read_authorized_verified_batch":lambda _:None,"read_dev_holdout":lambda *_:None}
        def prep(folder,**kw):
            self.assertEqual(kw["reservation"],123)
            self.assertEqual(kw["version"],"v5")
            self.assertEqual(kw["run_id"],"v5")
            self.assertEqual(kw["expires_at"],7200)
            self.assertIs(kw["teacher_only"],True)
            return {"expected_generation":4,"run_id":"v5","request_id":kw["request_id"],
                    "packet_digest":"1"*64,"approval_digest":"2"*64}
        with patch.object(training_control,"writer_status",return_value=state), \
             patch.object(worker,"reconcile_completed_batch",return_value=ack) as reconcile, \
             patch.object(worker,"read_completed_batch",return_value=receipt), \
             patch.object(worker,"configured_authority",return_value=readers), \
             patch.object(training_job,"prepare",side_effect=prep) as prepared:
            first=worker.prepare_next_replay(self.root,self.authority,self.hash,kb,clock=lambda:3700)
            second=worker.prepare_next_replay(self.root,self.authority,self.hash,kb,clock=lambda:3800)
            self.assertEqual(first,second)
            self.assertEqual(first["state"],"READY")
            self.assertEqual(prepared.call_count,2)
            self.assertEqual(reconcile.call_args.kwargs["expected_owner"],
                             {"generation":4,"binding_sha256":"a"*64,"model":"qwen35"})
            state["dispatch"]={"state":"OUTCOME_UNKNOWN"}
            self.assertEqual(worker.prepare_next_replay(self.root,self.authority,self.hash,kb),{"state":"WAIT"})
            self.assertEqual(prepared.call_count,2)

    def test_native_teacher_education_uses_original_reference(self):
        import json
        from runtime.qwen_distillation import digest
        locator={"repo":"fixture/repo","revision":"a"*40,"file":"train.jsonl",
                 "file_sha256":"b"*64,"row_index":0,"source_row_sha256":"c"*64,"split":"train"}
        source={"case_id":"native-"+digest(locator),"review_input":{"instruction":"exact q","context":""}}
        baseline={"answer":"student attempt","result_digest":"d"*64}
        reference={"source":locator,"teacher_model":"deepseek","answer":"  exact answer\n"}
        reference["reference_sha256"]=digest(reference)
        body,effect=worker._case_teacher_body(source,baseline,reference)
        payload=json.loads(body["messages"][1]["content"])
        self.assertEqual(payload["original_teacher_reference"],reference)
        self.assertEqual(payload["initial_student_answer"],baseline["answer"])
        self.assertEqual(effect,"case-teacher-"+digest(["case-guidance-v1",baseline["result_digest"]]))
        with self.assertRaisesRegex(AdmissionError,"REFERENCE_REQUIRED"):
            worker._case_teacher_body(source,baseline)
        with self.assertRaisesRegex(AdmissionError,"REFERENCE_INVALID"):
            worker._case_teacher_body(source,baseline,{**reference,"answer":"modified"})

    def test_native_dispatch_never_falls_back_to_legacy_sft_first_reader(self):
        from unittest.mock import Mock
        from runtime import training_control,training_job
        state={"state":"NO_RECORD","kernel_lock":"SHARED_AVAILABLE","dispatch":None,"record":None}
        for operations in (["read_next_native_training"],
                           ["read_next_native_training","read_next_native_training_interleaved"]):
            kb=Mock()
            kb.invoke.return_value={"operations":operations}
            with patch.object(training_control,"writer_status",return_value=state), \
                 patch.object(training_job,"prepare") as prepare:
                self.assertEqual(worker.prepare_next_native_training(self.root,self.authority,self.hash,kb),{"state":"DISABLED"})
                kb.invoke.assert_called_once_with("probe",[])
                prepare.assert_not_called()

    def test_native_initial_preparation_uses_exact_owner_batch(self):
        from unittest.mock import Mock
        from runtime import training_job,training_control,training_writer
        from runtime.qwen_distillation import MODEL
        state={"state":"NO_RECORD","kernel_lock":"SHARED_AVAILABLE","dispatch":None,"record":None}
        selected={"dataset_version":"direct-native-first","target_model":MODEL,
                  "dev_holdout_digest":"a"*64,"memory_reservation_bytes":24*1024**3}
        original={"schema":"gace.direct-native-teacher-pair/v1"}
        prepared={"batch":{"rows":[original]},"dev_rows":[]}
        kb=Mock()
        def invoke(op,args):
            if op=="probe":return {"operations":["read_next_native_training",
                "read_next_native_training_interleaved","read_next_native_training_alternate"]}
            if op=="read_next_native_training_interleaved":
                self.assertEqual(args,[[]]);return selected
            self.assertEqual(op,"prepare_formal_batch")
            self.assertEqual(args,["direct-native-first",MODEL,"a"*64])
            return prepared
        kb.invoke.side_effect=invoke
        def prep(folder,**kw):
            self.assertEqual(kw["read_prepared"]("direct-native-first",MODEL,"a"*64),prepared)
            self.assertTrue(kw["teacher_only"])
            return {"expected_generation":0,"run_id":"direct-native-first","request_id":kw["request_id"]}
        with patch.object(training_control,"writer_status",return_value=state), \
             patch.object(training_writer,"read_record",return_value=None), \
             patch.object(training_job,"prepare",side_effect=prep), \
             patch.object(training_job,"require_teacher_derived_rows"), \
             patch.object(worker,"reconcile_completed_batch") as reconcile:
            result=worker.prepare_next_native_training(self.root,self.authority,self.hash,kb,clock=lambda:3700)
            self.assertEqual(result["state"],"NATIVE_READY")
            self.assertEqual(result["model"],"qwen35")
            reconcile.assert_not_called()
            original["schema"]="REWRITTEN"
            with self.assertRaisesRegex(AdmissionError,"NATIVE_ORIGINAL_REQUIRED"):
                worker.prepare_next_native_training(self.root,self.authority,self.hash,kb,clock=lambda:3700)

    def test_native_row_over_budget_advances_only_other_objective_without_completion(self):
        from unittest.mock import Mock
        from runtime import training_job,training_control,training_writer
        from runtime.qwen_distillation import MODEL,DistillationError
        state={"state":"NO_RECORD","kernel_lock":"SHARED_AVAILABLE","dispatch":None,"record":None}
        sft={"dataset_version":"direct-native-long","target_model":MODEL,
             "dev_holdout_digest":"a"*64,"memory_reservation_bytes":24*1024**3}
        decision={**sft,"dataset_version":"direct-native-decision-short","run_id":"decision-short",
                  "objective":"decision-v1","previous_version":None}
        kb=Mock()
        def invoke(op,args):
            if op=="probe":return {"operations":["read_next_native_training",
                "read_next_native_training_interleaved","read_next_native_training_alternate"]}
            if op=="read_next_native_training_interleaved":
                self.assertEqual(args,[[]]);return sft
            if op=="read_next_native_training_alternate":
                self.assertEqual(args,[[],sft["dataset_version"]]);return decision
            self.fail("unexpected operation "+op)
        kb.invoke.side_effect=invoke
        def prep(folder,**kw):
            if kw["version"]==sft["dataset_version"]:
                raise training_job.NativeSequenceBudgetExceeded()
            self.assertEqual(kw["version"],decision["dataset_version"])
            self.assertTrue(kw["decision"])
            self.assertIsNone(kw["reservation"])
            return {"expected_generation":0,"run_id":decision["run_id"],"request_id":kw["request_id"]}
        with patch.object(training_control,"writer_status",return_value=state), \
             patch.object(training_writer,"read_record",return_value=None), \
             patch.object(training_job,"prepare",side_effect=prep) as prepare, \
             patch.object(worker,"reconcile_completed_batch") as reconcile:
            result=worker.prepare_next_native_training(self.root,self.authority,self.hash,kb,clock=lambda:3700)
            self.assertEqual(result["state"],"NATIVE_READY")
            self.assertEqual(result["request"]["run_id"],decision["run_id"])
            self.assertEqual(prepare.call_count,2)
            reconcile.assert_not_called()
            self.assertEqual(list(self.root.iterdir()),[self.authority])
            prepare.reset_mock();kb.reset_mock()
            prepare.side_effect=DistillationError("DISTILLATION_SEQUENCE_BUDGET_EXCEEDED")
            with self.assertRaises(DistillationError):
                worker.prepare_next_native_training(self.root,self.authority,self.hash,kb,clock=lambda:3700)
            self.assertEqual(prepare.call_count,1)
            self.assertNotIn("read_next_native_training_alternate",[c.args[0] for c in kb.invoke.call_args_list])

    def test_native_predecessor_must_be_completed(self):
        from runtime import training_job
        from unittest.mock import patch
        with patch.object(training_job,"read_record",return_value={"completed_runs":{}}):
            with self.assertRaisesRegex(AdmissionError,"PREDECESSOR_NOT_COMPLETED"):
                training_job.native_prior_params(self.root,"qwen35","native-first")

    def test_auto_replay_without_owner_queue_is_disabled(self):
        from runtime import training_control
        from unittest.mock import Mock
        kb=Mock();kb.invoke.return_value={"operations":[]}
        state={"state":"RELEASED","kernel_lock":"SHARED_AVAILABLE","dispatch":None,"record":{}}
        with patch.object(training_control,"writer_status",return_value=state), \
             patch.object(worker,"reconcile_completed_batch") as reconcile:
            self.assertEqual(worker.prepare_next_replay(self.root,self.authority,self.hash,kb),{"state":"DISABLED"})
            reconcile.assert_not_called()


if __name__=="__main__":
    unittest.main()


class StudentPracticeTests(unittest.TestCase):
    def test_selected_teaching_cases_advance_without_extra_queue(self):
        request={"run_id":None,"dataset_version":"selected","dev_digest":"a"*64,"model_key":"qwen35"}
        practice={"exercises":[{"case_id":x} for x in ("a","b","c","d")]}
        observed=[]
        states={"a":"TEACHER_CASE_REGISTERED","b":"INDEPENDENT_REVIEW_LIMIT_REACHED",
                "c":"REVISION_WAIT_LOCAL_RESOURCE","d":"TEACHER_CASE_REGISTERED"}
        def cycle(folder,*,request,read_practice):
            self.assertEqual(read_practice(),practice)
            case=request["case_id"];observed.append(case)
            return {"case_id":case,"status":states[case],"training_execution_authorized":False}
        value=worker.run_selected_teaching_cases(Path("."),request=request,read_practice=lambda:practice,run_cycle=cycle)
        self.assertEqual(observed,["a","b","c","d"])
        self.assertEqual(value["status"],"TEACHING_CASES_PENDING")
        self.assertEqual(value["registered"],2)
        self.assertFalse(value["training_execution_authorized"])
        observed.clear();states["c"]="TEACHER_CASE_REGISTERED"
        value=worker.run_selected_teaching_cases(Path("."),request=request,read_practice=lambda:practice,run_cycle=cycle)
        self.assertEqual(observed,["a","b","c","d"])
        self.assertEqual(value["status"],"TEACHING_CASES_PROCESSED")
        self.assertEqual(value["registered"],3)
        def uncertain(folder,*,request,read_practice):
            if request["case_id"]=="c":
                raise AdmissionError(409,"TRAINING_CASE_TEACHER_RECONCILIATION_REQUIRED")
            return cycle(folder,request=request,read_practice=read_practice)
        value=worker.run_selected_teaching_cases(Path("."),request=request,read_practice=lambda:practice,run_cycle=uncertain)
        self.assertEqual(value["results"][2]["status"],"CASE_EFFECT_PENDING")
        self.assertEqual(value["results"][3]["status"],"TEACHER_CASE_REGISTERED")
        self.assertEqual(value["registered"],2)
        # A real exception is not falsely classified as a completed lesson.
        def failure(*args,**kwargs):
            raise AdmissionError(503,"TRAINING_OWNER_UNAVAILABLE")
        with self.assertRaisesRegex(AdmissionError,"TRAINING_OWNER_UNAVAILABLE"):
            worker.run_selected_teaching_cases(Path("."),request=request,read_practice=lambda:practice,run_cycle=failure)

    def test_unavailable_independent_reviewer_does_not_block_other_cases(self):
        request={"run_id":None,"dataset_version":"selected","dev_digest":"a"*64,"model_key":"qwen35"}
        practice={"exercises":[{"case_id":x} for x in ("a","b")]}
        calls=[]
        def cycle(folder,*,request,read_practice):
            case=request["case_id"];calls.append(case)
            if case=="a":raise AdmissionError(409,"CASE_EVAL_INDEPENDENT_REVIEWER_UNAVAILABLE")
            return {"case_id":case,"status":"TEACHER_CASE_REGISTERED","training_execution_authorized":False}
        result=worker.run_selected_teaching_cases(Path("."),request=request,read_practice=lambda:practice,run_cycle=cycle)
        self.assertEqual(calls,["a","b"])
        self.assertEqual(result["status"],"TEACHING_CASES_PENDING")
        self.assertEqual(result["registered"],1)
        self.assertEqual(result["results"][0]["error"],"CASE_EVAL_INDEPENDENT_REVIEWER_UNAVAILABLE")
        self.assertFalse(result["results"][0]["training_execution_authorized"])
        def denied(*args,**kwargs):
            raise AdmissionError(403,"CASE_EVAL_INDEPENDENT_REVIEWER_UNAVAILABLE")
        with self.assertRaises(AdmissionError):
            worker.run_selected_teaching_cases(Path("."),request=request,read_practice=lambda:practice,run_cycle=denied)

    def test_missing_independent_rubric_does_not_block_registered_case(self):
        request={"run_id":None,"dataset_version":"selected","dev_digest":"a"*64,"model_key":"qwen35"}
        practice={"exercises":[{"case_id":x} for x in ("a","b")]}
        calls=[]
        def cycle(folder,*,request,read_practice):
            case=request["case_id"];calls.append(case)
            if case=="a":raise AdmissionError(409,"CASE_EVAL_RUBRIC_NOT_AVAILABLE")
            return {"case_id":case,"status":"TEACHER_CASE_REGISTERED","training_execution_authorized":False}
        result=worker.run_selected_teaching_cases(Path("."),request=request,read_practice=lambda:practice,run_cycle=cycle)
        self.assertEqual(calls,["a","b"])
        self.assertEqual(result["status"],"TEACHING_CASES_PENDING")
        self.assertEqual(result["registered"],1)
        self.assertEqual(result["results"][0]["error"],"CASE_EVAL_RUBRIC_NOT_AVAILABLE")
        for status,code in ((403,"CASE_EVAL_RUBRIC_NOT_AVAILABLE"),(409,"TRAINING_PRACTICE_KB_CHANGED")):
            def denied(*args,**kwargs):raise AdmissionError(status,code)
            with self.assertRaisesRegex(AdmissionError,code):
                worker.run_selected_teaching_cases(Path("."),request=request,read_practice=lambda:practice,run_cycle=denied)

    def test_oversized_teacher_case_does_not_block_independent_cases(self):
        request={"run_id":None,"dataset_version":"selected","dev_digest":"a"*64,"model_key":"qwen35"}
        practice={"exercises":[{"case_id":x} for x in ("a","b","c")]}
        observed=[]
        def cycle(folder,*,request,read_practice):
            self.assertEqual(read_practice(),practice)
            case=request["case_id"];observed.append(case)
            if case=="b":
                raise AdmissionError(422,"TRAINING_CASE_TEACHER_REQUEST_TOO_LARGE")
            return {"case_id":case,"status":"TEACHER_CASE_REGISTERED","training_execution_authorized":False}
        result=worker.run_selected_teaching_cases(Path("."),request=request,read_practice=lambda:practice,run_cycle=cycle)
        self.assertEqual(observed,["a","b","c"])
        self.assertEqual(result["status"],"TEACHING_CASES_PENDING")
        self.assertEqual(result["registered"],2)
        self.assertEqual(result["results"][1],{"case_id":"b","status":"CASE_TEACHER_INPUT_TOO_LARGE",
            "error":"TRAINING_CASE_TEACHER_REQUEST_TOO_LARGE","training_execution_authorized":False})
        self.assertFalse(result["training_execution_authorized"])
        # Unexpected or authority failures remain fatal; never turn them into a grant.
        for status,code in ((403,"TRAINING_KB_OWNER_DENIED"),(409,"TRAINING_PRACTICE_KB_CHANGED"),
                            (503,"TRAINING_CASE_TEACHER_REQUEST_TOO_LARGE")):
            def fatal(*args,**kwargs):
                raise AdmissionError(status,code)
            with self.assertRaisesRegex(AdmissionError,code):
                worker.run_selected_teaching_cases(Path("."),request=request,read_practice=lambda:practice,run_cycle=fatal)

    def test_unavailable_teacher_output_is_case_local(self):
        from runtime.teacher_accounting import AccountingError
        request={"run_id":None,"dataset_version":"selected","dev_digest":"a"*64,"model_key":"qwen35"}
        practice={"exercises":[{"case_id":x} for x in ("a","b","c","d","e","f","g")]}
        failures={"a":AccountingError("TEACHER_COMPLETION_NOT_RECORDED"),
                  "b":AccountingError("TEACHER_DIRECT_ANSWER_INVALID"),
                  "c":AdmissionError(502,"TEACHER_COMPLETION_NOT_RECORDED"),
                  "d":AdmissionError(409,"TEACHER_DIRECT_ANSWER_INVALID"),
                  "e":AccountingError("TEACHER_COMPLETION_PROJECTION_FAILED"),
                  "f":AdmissionError(409,"TEACHER_COMPLETION_PROJECTION_FAILED")}
        observed=[]
        def cycle(folder,*,request,read_practice):
            case=request["case_id"];observed.append(case)
            self.assertEqual(read_practice(),practice)
            if case in failures:raise failures[case]
            return {"case_id":case,"status":"TEACHER_CASE_REGISTERED","training_execution_authorized":False}
        result=worker.run_selected_teaching_cases(Path("."),request=request,read_practice=lambda:practice,run_cycle=cycle)
        self.assertEqual(observed,["a","b","c","d","e","f","g"])
        self.assertEqual(result["registered"],1)
        self.assertEqual(result["status"],"TEACHING_CASES_PENDING")
        self.assertTrue(all(x["status"]=="CASE_TEACHER_OUTPUT_UNAVAILABLE" for x in result["results"][:6]))
        self.assertTrue(all(x["training_execution_authorized"] is False for x in result["results"]))
        for code in ("TRAINING_CASE_TEACHER_RESPONSE_INCOMPLETE","TRAINING_CASE_TEACHER_OUTPUT_INVALID"):
            failures["a"]=AdmissionError(409,code)
            result=worker.run_selected_teaching_cases(Path("."),request=request,read_practice=lambda:practice,run_cycle=cycle)
            self.assertEqual(result["results"][0]["status"],"CASE_TEACHER_OUTPUT_UNAVAILABLE")
            self.assertEqual(result["registered"],1)
        for failure in (AdmissionError(409,"TRAINING_CASE_TEACHER_RESPONSE_INVALID"),
                        AccountingError("TEACHER_COMPLETION_BINDING_INVALID"),
                        AccountingError("TEACHER_COMPLETION_REQUEST_MISMATCH"),
                        AdmissionError(403,"TEACHER_DIRECT_ANSWER_INVALID")):
            failures["a"]=failure
            with self.assertRaises(type(failure)):
                worker.run_selected_teaching_cases(Path("."),request=request,read_practice=lambda:practice,run_cycle=cycle)

    def test_native_direct_teacher_answer_is_admitted_only_with_existing_teacher_provenance(self):
        from runtime.qwen_distillation import MODEL
        row={"schema":"debugai.teacher-training-candidate/v2","provenance":"case_teacher_direct_verified",
             "teacher_model":"deepseek/deepseek-v4.1-flash-1017","student_model":MODEL,"candidate_digest":"a"*64}
        worker.require_native_education_rows([row],[],MODEL)
        for bad in ({**row,"teacher_model":"other"},{**row,"provenance":"public_teacher_original_verified"},
                    {**row,"candidate_digest":None},{**row,"student_model":"Qwen/Qwen2.5-Coder-7B-Instruct"}):
            with self.assertRaisesRegex(AdmissionError,"TRAINING_NATIVE_EDUCATION_REQUIRED"):
                worker.require_native_education_rows([bad],[],MODEL)
        with self.assertRaisesRegex(AdmissionError,"TRAINING_NATIVE_EDUCATION_REQUIRED"):
            worker.require_native_education_rows([row],["old-replay"],MODEL)

    def test_native_completed_first_pass_uses_teacher_answer_not_guided_student(self):
        req={"run_id":"direct-native-fixture","dataset_version":None,"dev_digest":None,"model_key":"qwen35"}
        practice={"dataset_version":req["run_id"],"exercises":[{"case_id":"a"},{"case_id":"b"}]}
        def teacher(folder,*,request,read_practice,submit):
            self.assertEqual(read_practice(),practice)
            return {"case_id":request["case_id"],"status":"TEACHER_CASE_REGISTERED","training_execution_authorized":False}
        with patch.object(worker,"run_direct_teacher_case",side_effect=teacher) as direct, \
             patch.object(worker,"run_case_teaching_cycle",side_effect=AssertionError("guided student not required")):
            out=worker.run_selected_teaching_cases(Path("."),request=req,read_practice=lambda:practice)
        self.assertEqual(out["registered"],2)
        self.assertEqual(direct.call_count,2)

    def test_provider_credit_exhaustion_keeps_settled_cases_and_stops_new_dispatch(self):
        request={"run_id":None,"dataset_version":"selected","dev_digest":"a"*64,"model_key":"qwen35"}
        practice={"exercises":[{"case_id":x} for x in ("a","b","c","d")]}
        observed=[]
        def cycle(folder,*,request,read_practice,submit):
            case=request["case_id"];observed.append(case)
            self.assertEqual(read_practice(),practice)
            if case in ("a","c"):
                submit({"case":case})
            return {"case_id":case,"status":"TEACHER_CASE_REGISTERED",
                    "training_execution_authorized":False}
        with patch.object(worker,"run_direct_teacher_case",side_effect=cycle), \
             patch.object(worker,"submit_case_teacher_packet",
                          side_effect=AdmissionError(402,"REMOTE_PROVIDER_CREDIT_EXHAUSTED")) as submit:
            value=worker.run_selected_teaching_cases(Path("."),request=request,read_practice=lambda:practice)
            submit.assert_called_once_with({"case":"a"})
        self.assertEqual(observed,["a","b","c","d"])
        self.assertEqual([r["status"] for r in value["results"]],
                         ["CASE_TEACHER_PROVIDER_CREDIT_EXHAUSTED","TEACHER_CASE_REGISTERED",
                          "CASE_TEACHER_PROVIDER_CREDIT_EXHAUSTED","TEACHER_CASE_REGISTERED"])
        self.assertEqual(value["registered"],2)
        self.assertEqual(value["status"],"TEACHING_CASES_PENDING")
        self.assertFalse(value["training_execution_authorized"])
        # Other gate failures and authorization denials remain authoritative.
        with patch.object(worker,"run_direct_teacher_case",side_effect=cycle), \
             patch.object(worker,"submit_case_teacher_packet",
                          side_effect=AdmissionError(502,"REMOTE_PROVIDER_AUTHORIZATION_DENIED")):
            with self.assertRaisesRegex(AdmissionError,"REMOTE_PROVIDER_AUTHORIZATION_DENIED"):
                worker.run_selected_teaching_cases(Path("."),request=request,read_practice=lambda:practice)

    def test_direct_teacher_answer_uses_exact_settled_result_without_student(self):
        from runtime.qwen_distillation import digest,MODEL,TEACHER
        from runtime.remote_model_gate import validate_completion,validate_case_teacher_packet
        from runtime.teacher_accounting import AccountingError
        from unittest.mock import Mock
        import json
        source={"schema":"gace.kb.original-candidate-review-input.v1","asset_id":"original:case",
            "case_id":"case","dataset_version":"original-v1","source_sha256":"a"*64,"archive_sha256":"b"*64,
            "example_group_id":"prompt:"+"c"*64,"kind":"sft","review_input":{"instruction":"Fix cause","context":"fixture"},
            "authority":"CANDIDATE_REVIEW_ONLY","execution_authorized":False}
        source["review_sha256"]=digest(source)
        practice={"schema":"gace.kb.student-practice/v2","scope":"PRE_TRAINING_SELECTED","dataset_version":"formal-v5",
            "target_model":MODEL,"selection_digest":"d"*64,"rights_receipt_sha256":"f"*64,"data_class":"LOCAL_ONLY",
            "training_execution_authorized":False,"external_transmission_authorized":False,"exercises":[source]}
        practice["practice_digest"]=digest(practice)
        grant={"schema":"gace.rights-confirmation.v1","decision":"allowed","revocation_state":"not_revoked",
            "expires_at":int(time.time())+3600,"binding":{"asset_id":source["asset_id"],"purpose":"external_teacher_transmission",
            "provider":TEACHER,"target_model":MODEL}}
        packet={"schema":"gace.kb.teacher-case-input/v1","source":source,"source_rights_receipt":grant,
            "provider":TEACHER,"target_model":MODEL,"paid_execution_authorized":False,"training_execution_authorized":False}
        packet["input_digest"]=digest(packet)
        answer="Exact independently assessed teacher solution"
        ledger=Mock()
        saved={}
        def read(effect):
            if not saved:raise AccountingError("TEACHER_EFFECT_STATE_INVALID")
            self.assertEqual(effect,saved["effect_id"])
            return saved
        ledger.receipt_readback.side_effect=read
        ledger.read_completion.return_value={"model":TEACHER,"choices":[{"finish_reason":"stop",
            "message":{"content":json.dumps({"answer":answer})}}]}
        def submit(p):
            self.assertEqual(p["schema"],"gace.ai-core.case-teacher-request/v3")
            self.assertNotIn("baseline_result_digest",p)
            self.assertEqual(json.loads(p["request"]["messages"][1]["content"]),{"exercise":source["review_input"]})
            self.assertEqual(p["request_digest"],digest(validate_case_teacher_packet(p)))
            saved.update({"schema":"gace.ai-core.teacher-receipt/v1","effect_id":p["effect_id"],"state":"SETTLED",
                "generation":"fixture-generation","execution_id":"fixture-execution","receipt_digest":"a"*64,
                "request_digest":p["request_digest"],"answer_digest":digest(answer)})
        rubric={"schema":"gace.kb.case-evaluation-rubric/v1","source_review_sha256":source["review_sha256"],
            "method":"INDEPENDENT_EVALUATION","scope":"TEXT_ONLY","owner_id":"independent-fixture",
            "criteria":[{"id":"correct","requirement":"Correct the cause"}]}
        rubric["rubric_digest"]=digest(rubric)
        def evaluate(p):
            self.assertEqual(p["teacher_answer"]["answer"],answer)
            self.assertNotIn("initial",p)
            self.assertNotIn("revision",p)
            proof={"schema":"gace.kb.case-teacher-verification/v1","candidate_digest":p["candidate_digest"],
                "source_review_sha256":source["review_sha256"],"revision_result_digest":p["teacher_answer"]["result_digest"],
                "owner_id":rubric["owner_id"],"method":rubric["method"],"test_digest":rubric["rubric_digest"],
                "evidence_sha256":"b"*64,"decision":"PASS"}
            return {**proof,"receipt_sha256":digest(proof)}
        def register(p):
            return {"schema":"gace.kb.teacher-candidate-return/v2","status":"REGISTERED","asset_id":"derived",
                "candidate_digest":p["candidate_digest"],"source_asset_id":source["asset_id"],"archive_sha256":"c"*64,
                "verification_receipt_sha256":evaluate(p)["receipt_sha256"],"training_execution_authorized":False,
                "external_transmission_authorized":False}
        request={"run_id":None,"dataset_version":"formal-v5","dev_digest":"d"*64,"model_key":"qwen35","case_id":"case"}
        with tempfile.TemporaryDirectory() as tmp, patch("runtime.teacher_accounting.TeacherLedger",return_value=ledger), \
             patch.object(tc,"writer_status",return_value={"state":"RELEASED","kernel_lock":"SHARED_AVAILABLE","dispatch":None}), \
             patch.object(worker,"record_student_practice",side_effect=AssertionError("no student inference")):
            kwargs={"request":request,"read_practice":lambda:practice,"read_teacher_input":lambda *_:packet,
                "read_rubric":lambda _:rubric,"evaluate":evaluate,"register":register}
            def denied(*_):
                raise AdmissionError(403,"TRAINING_KB_OWNER_DENIED")
            def unavailable(*_):
                raise AdmissionError(503,"TRAINING_KB_OUTCOME_UNKNOWN")
            refused=worker.run_direct_teacher_case(Path(tmp),
                submit=lambda _:self.fail("denied source dispatched"),
                **{**kwargs,"read_teacher_input":denied})
            self.assertEqual(refused["status"],"CASE_TEACHER_INPUT_NOT_ADMITTED")
            self.assertFalse(refused["training_execution_authorized"])
            self.assertFalse(saved)
            with self.assertRaisesRegex(AdmissionError,"TRAINING_KB_OUTCOME_UNKNOWN"):
                worker.run_direct_teacher_case(Path(tmp),
                    submit=lambda _:self.fail("unknown source dispatched"),
                    **{**kwargs,"read_teacher_input":unavailable})
            missing=Mock(side_effect=AdmissionError(409,"CASE_EVAL_RUBRIC_NOT_AVAILABLE"))
            with self.assertRaisesRegex(AdmissionError,"CASE_EVAL_RUBRIC_NOT_AVAILABLE"):
                worker.run_direct_teacher_case(Path(tmp),submit=lambda _:self.fail("unverifiable source dispatched"),
                    **{**kwargs,"read_rubric":missing})
            missing.assert_called_once_with({"schema":"gace.kb.case-rubric-source/v1",
                "asset_id":source["asset_id"],"target_model":MODEL,"source_review_sha256":source["review_sha256"]})
            self.assertFalse(saved)
            rubric_read=Mock(return_value=rubric)
            first=worker.run_direct_teacher_case(Path(tmp),submit=submit,**{**kwargs,"read_rubric":rubric_read})
            self.assertEqual(rubric_read.call_count,2)
            self.assertEqual(rubric_read.call_args_list[0].args[0]["schema"],"gace.kb.case-rubric-source/v1")
            self.assertEqual(rubric_read.call_args_list[1].args[0]["schema"],"gace.dq.teacher-candidate-return/v3")
            self.assertEqual(first["status"],"TEACHER_CASE_REGISTERED")
            second=worker.run_direct_teacher_case(Path(tmp),submit=lambda _:self.fail("paid replay"),**kwargs)
            self.assertEqual(first,second)
            settled=ledger.read_completion.return_value
            for bad,code in (
                ({"model":TEACHER,"choices":[{"finish_reason":"length"}]},"TEACHER_RESPONSE_INCOMPLETE"),
                ({"model":TEACHER,"choices":[{"finish_reason":"stop","message":{"content":"invalid json"}}]},"TEACHER_OUTPUT_INVALID"),
                ({"model":"wrong-model","choices":[]},"TEACHER_RESPONSE_INVALID"),
            ):
                ledger.read_completion.return_value=bad
                with self.assertRaisesRegex(AdmissionError,code):
                    worker.run_direct_teacher_case(Path(tmp),submit=lambda _:self.fail("paid replay"),**kwargs)
            ledger.read_completion.return_value=settled
            saved["answer_digest"]="0"*64
            with self.assertRaisesRegex(AdmissionError,"TEACHER_RESPONSE_INVALID"):
                worker.run_direct_teacher_case(Path(tmp),submit=lambda _:self.fail("paid replay"),**kwargs)

    def test_case_training_resume_recovers_exact_dispatch_without_teacher_or_start(self):
        from runtime import training_job
        from runtime.qwen_distillation import digest
        import json
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            directory=folder/"training-owner"
            directory.mkdir(mode=0o700)
            approvals=directory/"approvals"
            approvals.mkdir(mode=0o700)
            jobs=directory/"jobs"
            jobs.mkdir(mode=0o700)
            job={"binding_sha256":"a"*64,"dataset_version":"teacher-v1","dataset_digest":"b"*64,
                 "dev_holdout_digest":"c"*64,"checkpoint_manifest_sha256":"d"*64,
                 "memory_reservation_bytes":123,"params":{},"rights_receipt_sha256":"e"*64}
            job["packet_digest"]=training_job.job_digest(job)
            tc.reserve_intent(jobs/(job["packet_digest"]+".json"),job)
            approval={"request_id":"teacher-start","run_id":"teacher-v1","expected_generation":4,
                      "packet_digest":job["packet_digest"],"action":"start","model":"qwen35",
                      "binding_sha256":"a"*64,"expires_at":1}
            approval["approval_digest"]=digest(approval)
            tc.reserve_intent(approvals/"teacher-start.json",approval)
            args=dict(model_key="qwen35",version="teacher-v1",dev_digest="c"*64,
                      reservation=123,request_id="teacher-start",expires_at=1)
            self.assertIsNone(worker.read_case_training_dispatch(folder,**args))
            intent={"schema":"gace.ai-core.training-dispatch/v1",**approval,"state":"RESERVED"}
            path=tc.dispatch_path(folder,4)
            tc.reserve_intent(path,intent)
            self.assertEqual(worker.read_case_training_dispatch(folder,**args)["status"],
                             "TRAINING_DISPATCH_OUTCOME_UNKNOWN")
            ack={"request_id":"teacher-start","worker_id":"worker-1","evidence_sha256":"f"*64}
            tc.write_record(path,{**intent,"state":"ACKNOWLEDGED","worker_receipt":ack})
            argv=["--case-teacher-selected","source-v1","--practice-case","source-case",
                  "--model-key","qwen35","--run-case-teaching-cycle","--dataset-version","teacher-v1",
                  "--dev-digest","c"*64,"--reservation-bytes","123","--request-id","teacher-start",
                  "--expires-at","1"]
            with patch.dict(os.environ,{"AI_CORE_TRAINING_STATE_DIR":tmp}), \
                 patch.object(worker,"run_case_teaching_cycle") as cycle, \
                 patch.object(worker,"start_registered_case_training") as start, \
                 patch("builtins.print") as output:
                self.assertEqual(worker.main(argv),0)
                value=json.loads(output.call_args.args[0])
                self.assertEqual(value["status"],"DISPATCH_ACKNOWLEDGED")
                self.assertEqual(value["training_dispatch"]["worker_id"],"worker-1")
                cycle.assert_not_called()
                start.assert_not_called()
                with self.assertRaisesRegex(AdmissionError,"EXISTING_REQUEST_CONFLICT"):
                    worker.read_case_training_dispatch(folder,**{**args,"reservation":124})
                with self.assertRaisesRegex(AdmissionError,"ACTION_EXPIRED"):
                    worker.main([*argv[:argv.index("teacher-start")],"new-request","--expires-at","1"])
                cycle.assert_not_called()

    def test_registered_case_continues_only_through_exact_teacher_batch_and_existing_start(self):
        from runtime import training_job
        from unittest.mock import Mock
        candidate="a"*64;proof="b"*64;asset="original-v3.1:dq-case-"+candidate
        cycle={"status":"TEACHER_CASE_REGISTERED","candidate_digest":candidate,
               "verification_receipt_sha256":proof,"registration":{
                   "schema":"gace.kb.teacher-candidate-return/v2","status":"REGISTERED",
                   "asset_id":asset,"candidate_digest":candidate,"verification_receipt_sha256":proof,
                   "training_execution_authorized":False}}
        row={"source_asset_id":asset,"candidate_digest":candidate,"teacher_model":"deepseek/deepseek-v4.1-flash-1017"}
        prepared={"batch":{"rows":[row]},"dev_rows":[{}]}
        req={"request_id":"fixture-start","expected_generation":4}
        ack={"state":"DISPATCH_ACKNOWLEDGED","request_id":"fixture-start","previous_generation":4,
             "worker_id":"fixture-worker","evidence_sha256":"c"*64}
        reader=Mock(return_value=prepared);start=Mock(return_value=ack)
        def existing_prepare(folder,**kw):
            self.assertTrue(kw["teacher_only"])
            self.assertEqual(kw["run_id"],"teacher-v1")
            value=kw["read_prepared"]("teacher-v1","Qwen/Qwen3.5-4B","d"*64)
            training_job.require_teacher_derived_rows(value["batch"]["rows"])
            return req
        with tempfile.TemporaryDirectory() as tmp,patch.object(training_job,"prepare",side_effect=existing_prepare) as prep:
            args=dict(folder=Path(tmp),cycle=cycle,model_key="qwen35",version="teacher-v1",
                dev_digest="d"*64,reservation=123,request_id="fixture-start",expires_at=9999999999,
                read_prepared=reader,read_bound_batch=lambda _:None,read_dev=lambda *_:None,start=start)
            with self.assertRaisesRegex(AdmissionError,"REGISTRATION_REQUIRED"):
                worker.start_registered_case_training(**{**args,"cycle":{**cycle,"status":"REVISION_INCOMPLETE"}})
            prep.assert_not_called()
            reader.return_value={"batch":{"rows":[{**row,"candidate_digest":"0"*64}]},"dev_rows":[{}]}
            with self.assertRaisesRegex(AdmissionError,"BATCH_MISSING_CANDIDATE"):
                worker.start_registered_case_training(**args)
            start.assert_not_called()
            reader.return_value={"batch":{"rows":[{**row,"teacher_model":None}]},"dev_rows":[{}]}
            with self.assertRaisesRegex(AdmissionError,"TEACHER_ONLY_REQUIRED"):
                worker.start_registered_case_training(**args)
            start.assert_not_called()
            reader.return_value=prepared
            result=worker.start_registered_case_training(**args)
            self.assertEqual(result["status"],"TEACHER_CASE_TRAINING_DISPATCHED")
            self.assertEqual(result["training_dispatch"],ack)
            start.assert_called_once_with("qwen35",req)
            other={**cycle,"candidate_digest":"5"*64,"registration":{**cycle["registration"],
                    "asset_id":"other-case","candidate_digest":"5"*64}}
            aggregate={"status":"TEACHING_CASES_PENDING","registered":2,
                "results":[cycle,{"status":"REVISION_WAIT_LOCAL_RESOURCE"},other]}
            with self.assertRaisesRegex(AdmissionError,"BATCH_MISSING_CANDIDATE"):
                worker.start_registered_case_training(**{**args,"cycle":aggregate})
            start.assert_called_once_with("qwen35",req)
            reader.return_value={"batch":{"rows":[row,{**row,"source_asset_id":"other-case",
                                  "candidate_digest":"5"*64}]},"dev_rows":[{}]}
            result=worker.start_registered_case_training(**{**args,"cycle":aggregate})
            self.assertEqual(result["status"],"TEACHER_CASE_TRAINING_DISPATCHED")
            self.assertEqual(result["training_dispatch"],ack)
            self.assertEqual(start.call_count,2)
            with self.assertRaisesRegex(AdmissionError,"REGISTRATION_REQUIRED"):
                worker.start_registered_case_training(**{**args,"cycle":{**aggregate,"results":[cycle,cycle]}})

    def test_pretraining_selection_is_local_and_distinct_from_consumed_practice(self):
        from runtime.qwen_distillation import digest,MODEL
        from runtime import training_kb_transport as transport
        item={"schema":"gace.kb.original-candidate-review-input.v1","asset_id":"original:sft-new",
              "case_id":"sft-new","dataset_version":"original-v1","source_sha256":"a"*64,"archive_sha256":"b"*64,
              "example_group_id":"prompt:"+"c"*64,"kind":"sft","review_input":{"instruction":"Find root cause","context":"Fixture"},
              "authority":"CANDIDATE_REVIEW_ONLY","execution_authorized":False}
        body={"schema":"gace.kb.student-practice/v2","scope":"PRE_TRAINING_SELECTED","dataset_version":"formal-v5",
              "target_model":MODEL,"selection_digest":"d"*64,"rights_receipt_sha256":"f"*64,"data_class":"LOCAL_ONLY",
              "training_execution_authorized":False,"external_transmission_authorized":False,
              "exercises":[{**item,"review_sha256":digest(item)}]}
        practice={**body,"practice_digest":digest(body)}
        with patch.object(worker,"authority_source"),patch.object(transport,"call",return_value=practice) as rpc:
            self.assertEqual(worker.read_selected_practice("/tmp","formal-v5","qwen35","e"*64,"owner","f"*64),practice)
            self.assertEqual(rpc.call_args.args[2:],("read_selected_student_practice",MODEL,"formal-v5","e"*64))
        transport.validate_call("read_selected_student_practice",[MODEL,"formal-v5","e"*64])
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/"training-owner").mkdir(mode=0o700)
            calls=[]
            def infer(model,messages):
                calls.append(messages)
                return {"answer":"Fixture solution","finish_reason":"stop",
                        "weight_identity":{"gate_model":model,"status":"NOT_VERIFIED"}}
            args={"run_id":None,"case_id":"sft-new","model_key":"qwen35","read_practice":lambda:practice,"infer":infer}
            with patch.object(tc,"writer_status",return_value={"state":"RELEASED","kernel_lock":"SHARED_AVAILABLE","dispatch":None}):
                first=worker.record_student_practice(root,**args)
                self.assertEqual(first["practice_scope"],"PRE_TRAINING_SELECTED")
                self.assertEqual(first["quality_status"],"NOT_INDEPENDENTLY_VERIFIED")
                self.assertFalse(first["teacher_called"])
                self.assertFalse(first["training_execution_authorized"])
                self.assertFalse(worker.record_student_practice(root,**args)["new_inference"])
                with self.assertRaisesRegex(AdmissionError,"SCOPE_MISMATCH"):
                    worker.record_student_practice(root,**{**args,"run_id":"run-existing"})
                bad={**body,"external_transmission_authorized":True}
                with self.assertRaisesRegex(AdmissionError,"KB_BINDING_MISMATCH"):
                    worker.record_student_practice(root,**{**args,"read_practice":lambda:{**bad,"practice_digest":digest(bad)}})
                self.assertEqual(len(calls),1)
                self.assertIn("Find root cause",calls[0][1]["content"])


    def test_label_free_kb_practice_runs_only_local_student_and_reuses_receipt(self):
        from runtime.qwen_distillation import digest,MODEL
        body={"schema":"gace.kb.original-candidate-review-input.v1","asset_id":"original:sft-1",
              "case_id":"sft-1","dataset_version":"original-v1","source_sha256":"a"*64,"archive_sha256":"b"*64,
              "example_group_id":"prompt:"+"c"*64,"kind":"sft","review_input":{"instruction":"Identify root cause","context":"Example fixture"},
              "authority":"CANDIDATE_REVIEW_ONLY","execution_authorized":False}
        exercise={**body,"review_sha256":digest(body)}
        body={"schema":"gace.kb.student-practice/v1","dataset_version":"formal-v1","target_model":MODEL,
              "consumption_digest":"d"*64,"dataset_digest":"e"*64,"rights_receipt_sha256":"f"*64,"data_class":"LOCAL_ONLY",
              "training_execution_authorized":False,"external_transmission_authorized":False,"exercises":[exercise]}
        practice={**body,"practice_digest":digest(body)}
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/"training-owner").mkdir(mode=0o700)
            calls=[]
            def infer(model,messages):
                calls.append((model,messages))
                self.assertEqual(model,"qwen35")
                self.assertEqual(len(messages),2)
                self.assertIn("Identify root cause",messages[1]["content"])
                self.assertNotIn("assistant",messages[1]["content"])
                return {"answer":"Actual fixture student answer","finish_reason":"stop",
                        "weight_identity":{"gate_model":model,"status":"NOT_VERIFIED"}}
            with patch.object(tc,"writer_status",return_value={"state":"RELEASED","kernel_lock":"SHARED_AVAILABLE","dispatch":None}):
                args={"run_id":"run-fixture","case_id":"sft-1","model_key":"qwen35","read_practice":lambda:practice,"infer":infer}
                result=worker.record_student_practice(root,**args)
                self.assertTrue(result["new_inference"]);self.assertFalse(result["teacher_called"])
                self.assertEqual(result["quality_status"],"NOT_INDEPENDENTLY_VERIFIED")
                self.assertFalse(result["training_execution_authorized"])
                self.assertEqual(worker.record_student_practice(root,**args)["result_digest"],result["result_digest"])
                self.assertEqual(len(calls),1)
                bad={**practice,"external_transmission_authorized":True}
                with self.assertRaisesRegex(AdmissionError,"KB_BINDING_MISMATCH"):
                    worker.record_student_practice(root,**{**args,"read_practice":lambda:bad})
                self.assertEqual(len(calls),1)
                self.assertEqual(len(list((root/"training-owner").glob("student-practice-*.json"))),1)
            with patch.object(tc,"writer_status",return_value={"state":"ACTIVE","kernel_lock":"EXCLUSIVE","dispatch":{}}):
                with self.assertRaisesRegex(AdmissionError,"RESOURCE_BUSY"):
                    worker.record_student_practice(root,**args)
                self.assertEqual(len(calls),1)

    def test_case_teacher_request_binds_exact_original_and_baseline_without_granting_disclosure(self):
        from runtime.qwen_distillation import digest,MODEL,TEACHER
        from runtime.remote_model_gate import validate_completion
        source={"schema":"gace.kb.original-candidate-review-input.v1","asset_id":"original:case",
                "case_id":"case","dataset_version":"original-v1","source_sha256":"a"*64,"archive_sha256":"b"*64,
                "example_group_id":"prompt:"+"c"*64,"kind":"sft","review_input":{"instruction":"Fix the cause","context":"fixture"},
                "authority":"CANDIDATE_REVIEW_ONLY","execution_authorized":False}
        source={**source,"review_sha256":digest(source)}
        practice={"schema":"gace.kb.student-practice/v1","dataset_version":"formal-v1","target_model":MODEL,
                  "consumption_digest":"d"*64,"dataset_digest":"e"*64,"rights_receipt_sha256":"f"*64,"data_class":"LOCAL_ONLY",
                  "training_execution_authorized":False,"external_transmission_authorized":False,"exercises":[source]}
        practice={**practice,"practice_digest":digest(practice)}
        grant={"schema":"gace.rights-confirmation.v1","decision":"allowed","revocation_state":"not_revoked",
               "expires_at":int(time.time())+3600,"binding":{"asset_id":source["asset_id"],"purpose":"external_teacher_transmission",
               "provider":TEACHER,"target_model":MODEL}}
        packet={"schema":"gace.kb.teacher-case-input/v1","source":source,"source_rights_receipt":grant,"provider":TEACHER,
                "target_model":MODEL,"paid_execution_authorized":False,"training_execution_authorized":False}
        packet={**packet,"input_digest":digest(packet)}
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/"training-owner").mkdir(mode=0o700)
            calls=[]
            def read_input(*args):
                calls.append(args)
                return packet
            args={"run_id":"run-fixture","case_id":"case","model_key":"qwen35","read_practice":lambda:practice}
            with self.assertRaisesRegex(AdmissionError,"BASELINE_REQUIRED"):
                worker.prepare_case_teacher_request(root,**args,read_teacher_input=read_input)
            self.assertEqual(calls,[])
            idle={"state":"RELEASED","kernel_lock":"SHARED_AVAILABLE","dispatch":None}
            with patch.object(tc,"writer_status",return_value=idle):
                cut=worker.record_student_practice(root,**args,infer=lambda *_:{"answer":"Incomplete student answer","finish_reason":"length",
                    "weight_identity":{"gate_model":"qwen35","status":"NOT_VERIFIED"}})
                base_request={"run_id":"run-fixture","dataset_version":None,"dev_digest":None,"model_key":"qwen35","case_id":"case"}
                retry_request={**base_request,"baseline_retry_of":cut["result_digest"]}
                def concise(model,messages):
                    self.assertIn("prior attempt reached the output limit",messages[1]["content"])
                    return {"answer":"Actual student answer","finish_reason":"stop",
                            "weight_identity":{"gate_model":model,"status":"NOT_VERIFIED"}}
                with patch.object(worker,"read_completed_practice",return_value=practice):
                    execution=worker.StudentPracticeExecution(root,"authority","a"*64,infer=concise)
                    class Client:
                        def practice_status(self,r):return execution.status(r)
                        def start_practice(self,r):
                            if r!=retry_request:raise AssertionError("unexpected baseline retry")
                            return execution.start(r)
                    with self.assertRaisesRegex(AdmissionError,"TEACHER_LEDGER_NOT_INITIALIZED"):
                        worker.run_case_teaching_cycle(root,request=base_request,read_practice=lambda:practice,
                                                       practice_client=Client(),read_teacher_input=read_input)
                    execution.thread.join(5)
                    self.assertEqual(execution.status(retry_request)["result"]["status"],"LOCAL_STUDENT_COMPLETE")
                    self.assertEqual(worker._read_case_teacher_baseline(root,"run-fixture","case","qwen35",practice)[3]["answer"],"Actual student answer")
            first=worker.prepare_case_teacher_request(root,**args,read_teacher_input=read_input)
            self.assertEqual(calls,[(MODEL,source["asset_id"],source["review_sha256"])]*2)
            self.assertIn("Fix the cause",first["request"]["messages"][1]["content"])
            self.assertIn("Actual student answer",first["request"]["messages"][1]["content"])
            self.assertEqual(first["request_digest"],digest(validate_completion(first["request"])))
            self.assertFalse(first["paid_execution_authorized"])
            self.assertFalse(first["student_disclosure_authorized"])
            self.assertFalse(first["training_execution_authorized"])
            self.assertEqual(first["data_class"],"LOCAL_ONLY")
            # A case-specific revision cannot be manufactured from a local
            # baseline or an asserted historical lesson; the exact settled
            # accounting record is required. All data below is test fixture.
            from decimal import Decimal
            from runtime.teacher_accounting import TeacherLedger,TeacherPaidOwner,PaidAdmission
            from runtime.remote_model_gate import project_complete_answer
            req={"run_id":"run-fixture","dataset_version":None,"dev_digest":None,"case_id":"case",
                 "model_key":"qwen35","case_teacher_effect_id":first["effect_id"]}
            with self.assertRaisesRegex(AdmissionError,"TEACHER_LEDGER_NOT_INITIALIZED"):
                worker._guided_practice_binding(root,req,practice)
            ledger=TeacherLedger(root)
            ledger.initialize(lifetime_usage="0",key_limit="10",limit_reset=None,
                migration_evidence_digest="a"*64,prior_unsettled=[])
            body=validate_completion(first["request"])
            admission=PaidAdmission(effect_id=first["effect_id"],request_digest=digest(body),
                route_digest="b"*64,rights_digest="c"*64,model=TEACHER,provider="fixture-provider",
                max_charge="0.01",expires_at=int(time.time())+3600,execution_id="fixture-exec",origin="teacher")
            disclosure={"schema":"gace.ai-core.teacher-case-disclosure/v1","effect_id":first["effect_id"],
                        "packet_digest":digest(first),"request_digest":first["request_digest"],
                        "data_class":"SYNTHETIC_QUALIFICATION","rights_digest":admission.rights_digest,
                        "expires_at":admission.expires_at}
            owner=TeacherPaidOwner(ledger,lambda *_:admission,read_case_disclosure=lambda _:disclosure)
            feedback={"feedback":"Missing boundary case","correction":"Cover the boundary","verification_criteria":"Check the boundary independently"}
            import json
            sends=[]
            def submit(p):
                sends.append(p["effect_id"])
                owner.execute(p["effect_id"],body,lambda:{"id":"fixture-generation","model":TEACHER,
                    "provider":"fixture-provider","usage":{"cost":Decimal("0.001")},
                    "choices":[{"finish_reason":"stop","message":{"content":json.dumps(feedback)}}]},
                    project_completion=project_complete_answer,case_packet=p)
            # The first paid guidance must not depend on a future
            # independent-evaluation rubric. The real evaluation below still
            # rejects an invalid rubric before accepting the revised answer.
            with patch("runtime.training_kb_transport.call",side_effect=AssertionError("unexpected pre-teaching KB call")):
                actual=worker.execute_case_teacher_request(root,**args,read_teacher_input=read_input,submit=submit)
            self.assertEqual(actual["status"],"CASE_TEACHER_GUIDANCE_RECORDED")
            self.assertFalse(actual["recovered"])
            def no_new_grant(*_):
                self.fail("settled guidance must not re-read external grant")
            restored=worker.execute_case_teacher_request(root,**args,read_teacher_input=no_new_grant,submit=submit)
            self.assertTrue(restored["recovered"])
            self.assertEqual(actual["teacher_receipt_digest"],restored["teacher_receipt_digest"])
            self.assertEqual(sends,[first["effect_id"]])
            path,binding,messages=worker._guided_practice_binding(root,req,practice)
            self.assertIn("Missing boundary case",messages[1]["content"])
            self.assertEqual(binding["baseline_result_digest"],first["baseline_result_digest"])
            self.assertEqual(binding["case_teacher_guidance_digest"],digest(feedback))
            calls_revision=[]
            def revision(model,messages):
                calls_revision.append(messages)
                return {"answer":"Revised boundary answer","finish_reason":"stop",
                        "weight_identity":{"gate_model":model,"status":"NOT_VERIFIED"}}
            with patch.object(tc,"writer_status",return_value=idle):
                revised=worker._record_guided_practice(root,req,lambda:practice,revision)
                again=worker._record_guided_practice(root,req,lambda:practice,revision)
            self.assertTrue(revised["case_specific_teacher_review"])
            self.assertFalse(revised["teacher_called"])
            self.assertFalse(revised["training_execution_authorized"])
            self.assertEqual(revised["quality_status"],"NOT_INDEPENDENTLY_VERIFIED")
            self.assertEqual(revised["result_digest"],again["result_digest"])
            self.assertEqual(len(calls_revision),1)
            packet_v2=worker.read_case_teacher_verification_input(root,req,lambda:practice)
            self.assertEqual(packet_v2["source"],source)
            self.assertEqual(packet_v2["initial"]["answer"],"Actual student answer")
            self.assertEqual(packet_v2["teacher_guidance"],feedback)
            self.assertEqual(packet_v2["revision"]["answer"],"Revised boundary answer")
            self.assertEqual(packet_v2["revision"]["result_digest"],revised["result_digest"])
            self.assertFalse(packet_v2["training_execution_authorized"])
            self.assertEqual(packet_v2["candidate_digest"],digest({k:v for k,v in packet_v2.items() if k!="candidate_digest"}))
            rubric={"schema":"gace.kb.case-evaluation-rubric/v1","source_review_sha256":source["review_sha256"],
                    "owner_id":"independent-owner","method":"INDEPENDENT_EVALUATION","scope":"TEXT_ONLY",
                    "criteria":[{"id":"exact","requirement":"Preserve the exact boundary."}]}
            rubric["rubric_digest"]=digest(rubric)
            calls_rubric=[]
            def read_rubric(value):
                calls_rubric.append(value)
                return rubric
            evaluation_input=worker.prepare_case_teacher_evaluation_input(root,request=req,
                read_practice=lambda:practice,read_rubric=read_rubric)
            self.assertEqual(evaluation_input,{"packet":packet_v2,"rubric":rubric})
            self.assertEqual(calls_rubric,[packet_v2])
            fail_proof={"schema":"gace.kb.case-teacher-verification/v1",
                        "candidate_digest":packet_v2["candidate_digest"],
                        "source_review_sha256":source["review_sha256"],
                        "revision_result_digest":revised["result_digest"],"owner_id":rubric["owner_id"],
                        "method":rubric["method"],"test_digest":rubric["rubric_digest"],
                        "evidence_sha256":"a"*64,"decision":"FAIL"}
            fail_proof["receipt_sha256"]=digest(fail_proof)
            rejected={"schema":"gace.dq.case-revision-feedback/v1","proof":fail_proof,
                      "reviewer_verdict":"REJECT","reviewer_decision":"REVISE",
                      "criteria":[{**rubric["criteria"][0],"status":"FAIL"}],
                      "data_class":"LOCAL_ONLY","paid_execution_authorized":False,
                      "training_execution_authorized":False,"external_transmission_authorized":False}
            rejected["feedback_digest"]=digest(rejected)
            failures=[]
            def read_feedback(value):
                failures.append(value)
                return rejected
            result=worker.prepare_case_teacher_feedback_input(root,request=req,read_practice=lambda:practice,
                    read_rubric=lambda _:rubric,read_feedback=read_feedback)
            self.assertEqual(result,{"packet":packet_v2,"rubric":rubric,"feedback":rejected})
            self.assertEqual(failures,[packet_v2])
            for changes in ({"paid_execution_authorized":True},{"criteria":[{"id":"other","requirement":"Different","status":"FAIL"}]},
                            {"proof":{**fail_proof,"decision":"PASS"}},{"proof":{**fail_proof,"candidate_digest":"0"*64}}):
                wrong={**{k:v for k,v in rejected.items() if k!="feedback_digest"},**changes}
                if "proof" in changes:
                    wrong["proof"]={k:v for k,v in wrong["proof"].items() if k!="receipt_sha256"}
                    wrong["proof"]["receipt_sha256"]=digest(wrong["proof"])
                wrong["feedback_digest"]=digest(wrong)
                with self.assertRaisesRegex(AdmissionError,"FEEDBACK_"):
                    worker.prepare_case_teacher_feedback_input(root,request=req,read_practice=lambda:practice,
                        read_rubric=lambda _:rubric,read_feedback=lambda _:wrong)
            self.assertEqual(len(calls_revision),1)
            self.assertEqual(sends,[first["effect_id"]])
            with self.assertRaisesRegex(AdmissionError,"RUBRIC_INVALID"):
                worker.prepare_case_teacher_evaluation_input(root,request=req,read_practice=lambda:practice,
                    read_rubric=lambda _:{"decision":"PASS"})
            returns=[]
            def register(value):
                returns.append(value)
                return {"schema":"gace.kb.teacher-candidate-return/v2","status":"REGISTERED",
                        "candidate_digest":value["candidate_digest"],"source_asset_id":source["asset_id"],
                        "verification_receipt_sha256":"a"*64,"archive_sha256":"b"*64,
                        "training_execution_authorized":False,"external_transmission_authorized":False}
            result=worker.return_case_teacher_candidate(root,request=req,read_practice=lambda:practice,register=register)
            self.assertEqual(result["candidate_digest"],packet_v2["candidate_digest"])
            self.assertEqual(returns,[packet_v2])
            with self.assertRaisesRegex(AdmissionError,"RETURN_INVALID"):
                worker.return_case_teacher_candidate(root,request=req,read_practice=lambda:practice,register=lambda _:{"status":"PASS"})
            self.assertEqual(len(calls_revision),1)
            self.assertEqual(sends,[first["effect_id"]])
            with self.assertRaisesRegex(AdmissionError,"EFFECT_MISMATCH"):
                worker._guided_practice_binding(root,{**req,"case_teacher_effect_id":"case-teacher-"+"0"*64},practice)

            renewed={**packet,"source_rights_receipt":{**grant,"expires_at":grant["expires_at"]+3600}}
            renewed["input_digest"]=digest({k:v for k,v in renewed.items() if k!="input_digest"})
            second=worker.prepare_case_teacher_request(root,**args,read_teacher_input=lambda *_:renewed)
            self.assertEqual(first["effect_id"],second["effect_id"])
            self.assertEqual(first["request_digest"],second["request_digest"])
            # Renewing the local grant changes the full practice digest. It
            # must not burn a new teacher effect or repeat a completed answer.
            current={**practice,"rights_receipt_sha256":"1"*64}
            current["practice_digest"]=digest({k:v for k,v in current.items() if k!="practice_digest"})
            renewed_args={**args,"read_practice":lambda:current}
            third=worker.prepare_case_teacher_request(root,**renewed_args,read_teacher_input=lambda *_:renewed)
            self.assertEqual(third["effect_id"],first["effect_id"])
            self.assertEqual(third["binding"],first["binding"])
            self.assertEqual(third["baseline_result_digest"],first["baseline_result_digest"])
            restored=worker.execute_case_teacher_request(root,**renewed_args,read_teacher_input=no_new_grant,submit=submit)
            self.assertTrue(restored["recovered"])
            self.assertEqual(sends,[first["effect_id"]])
            with patch.object(tc,"writer_status",return_value=idle):
                after_renewal=worker._record_guided_practice(root,req,lambda:current,revision)
            self.assertEqual(after_renewal["result_digest"],revised["result_digest"])
            self.assertEqual(worker.read_case_teacher_verification_input(root,req,lambda:current),packet_v2)
            self.assertEqual(len(calls_revision),1)
            other_source={**source,"review_input":{"instruction":"Different exercise","context":"fixture"}}
            other_source["review_sha256"]=digest({k:v for k,v in other_source.items() if k!="review_sha256"})
            other={**current,"exercises":[other_source]}
            other["practice_digest"]=digest({k:v for k,v in other.items() if k!="practice_digest"})
            with self.assertRaisesRegex(AdmissionError,"BASELINE_REQUIRED"):
                worker.prepare_case_teacher_request(root,**{**args,"read_practice":lambda:other},read_teacher_input=no_new_grant)
            with self.assertRaisesRegex(AdmissionError,"INPUT_CHANGED"):
                with patch.object(worker,"time") as clock:
                    clock.time.return_value=grant["expires_at"]-100
                    answers=iter((packet,renewed))
                    worker.prepare_case_teacher_request(root,**args,read_teacher_input=lambda *_:next(answers))
            bad={**packet,"source":{**source,"case_id":"other"}}
            bad["input_digest"]=digest({k:v for k,v in bad.items() if k!="input_digest"})
            with self.assertRaisesRegex(AdmissionError,"SOURCE_MISMATCH"):
                worker.prepare_case_teacher_request(root,**args,read_teacher_input=lambda *_:bad)
            denied={**packet,"source_rights_receipt":{**grant,"binding":{**grant["binding"],"purpose":"local_learning"}}}
            denied["input_digest"]=digest({k:v for k,v in denied.items() if k!="input_digest"})
            with self.assertRaisesRegex(AdmissionError,"SOURCE_RIGHT_INVALID"):
                worker.prepare_case_teacher_request(root,**args,read_teacher_input=lambda *_:denied)

            # Actual round two uses the existing paid Owner/Gate contract with
            # fixture evidence only. A rejection does not itself authorize send.
            from runtime.remote_model_gate import validate_case_teacher_packet,RemoteGateError
            reargs={"request":req,"read_practice":lambda:practice,"read_rubric":lambda _:rubric,
                    "read_feedback":lambda _:rejected}
            round_two=[]
            def second_submit(p):
                normalized=validate_case_teacher_packet(p)
                self.assertEqual(p["schema"],"gace.ai-core.case-teacher-request/v2")
                self.assertNotEqual(p["effect_id"],first["effect_id"])
                self.assertIn("Revised boundary answer",p["request"]["messages"][1]["content"])
                self.assertIn("Preserve the exact boundary",p["request"]["messages"][1]["content"])
                with self.assertRaises(RemoteGateError):
                    validate_case_teacher_packet({**p,"recoach":{**p["recoach"],"feedback_digest":"0"*64}})
                a2=PaidAdmission(effect_id=p["effect_id"],request_digest=digest(normalized),
                    route_digest="b"*64,rights_digest="c"*64,model=TEACHER,provider="fixture-provider",
                    max_charge="0.01",expires_at=int(time.time())+3600,execution_id="fixture-exec-2",origin="teacher")
                proof2={"schema":"gace.ai-core.teacher-case-disclosure/v1","effect_id":p["effect_id"],
                        "packet_digest":digest(p),"request_digest":p["request_digest"],"data_class":"SYNTHETIC_QUALIFICATION",
                        "rights_digest":a2.rights_digest,"expires_at":a2.expires_at}
                o2=TeacherPaidOwner(ledger,lambda *_:a2,read_case_disclosure=lambda _:proof2)
                o2.execute(p["effect_id"],normalized,lambda:{"id":"fixture-generation-2","model":TEACHER,
                    "provider":"fixture-provider","usage":{"cost":Decimal("0.001")},
                    "choices":[{"finish_reason":"stop","message":{"content":json.dumps({"feedback":"The prior revision still misses exactness.",
                        "correction":"Explain the exact boundary.","verification_criteria":"Check the boundary."})}}]},
                    project_completion=project_complete_answer,case_packet=p)
                round_two.append(p["effect_id"])
            with self.assertRaisesRegex(AdmissionError,"SOURCE_RIGHT_INVALID"):
                worker.execute_case_teacher_recoach(root,**reargs,read_teacher_input=lambda *_:denied,submit=second_submit)
            self.assertEqual(round_two,[])
            two=worker.execute_case_teacher_recoach(root,**reargs,read_teacher_input=read_input,submit=second_submit)
            self.assertEqual(round_two,[two["case_teacher_effect_id"]])
            self.assertEqual(two["recoach"]["parent_revision_result_digest"],revised["result_digest"])
            self.assertEqual(two["recoach"]["feedback_digest"],rejected["feedback_digest"])
            self.assertFalse(two["training_execution_authorized"])
            recovered=worker.execute_case_teacher_recoach(root,**reargs,read_teacher_input=no_new_grant,submit=second_submit)
            self.assertTrue(recovered["recovered"])
            self.assertEqual(round_two,[two["case_teacher_effect_id"]])
            next_req={**req,"case_teacher_effect_id":two["case_teacher_effect_id"]}
            def next_revision(model,messages):
                self.assertIn("Revised boundary answer",messages[1]["content"])
                self.assertIn("The prior revision still misses exactness",messages[1]["content"])
                return {"answer":"Second independently checkable revision","finish_reason":"stop",
                        "weight_identity":{"gate_model":model,"status":"NOT_VERIFIED"}}
            with patch.object(tc,"writer_status",return_value=idle):
                nxt=worker._record_guided_practice(root,next_req,lambda:practice,next_revision)
            next_packet=worker.read_case_teacher_verification_input(root,next_req,lambda:practice)
            self.assertEqual(next_packet["initial"],packet_v2["initial"])
            self.assertEqual(next_packet["revision"]["binding"]["recoach"],two["recoach"])
            self.assertEqual(next_packet["revision"]["result_digest"],nxt["result_digest"])
            self.assertNotEqual(next_packet["candidate_digest"],packet_v2["candidate_digest"])
            # One case cycle reuses the two real fixture receipts and revisions,
            # consumes the saved independent FAIL, and registers only the PASS.
            cycle_request={k:v for k,v in req.items() if k!="case_teacher_effect_id"}
            pass_body={**{k:v for k,v in fail_proof.items() if k!="receipt_sha256"},
                       "candidate_digest":next_packet["candidate_digest"],
                       "revision_result_digest":next_packet["revision"]["result_digest"],"decision":"PASS"}
            pass_proof={**pass_body,"receipt_sha256":digest(pass_body)}
            evaluations=[]
            def evaluate(p):
                evaluations.append(p["candidate_digest"])
                return fail_proof if p==packet_v2 else pass_proof
            def register_final(p):
                self.assertEqual(p,next_packet)
                return {**register(p),"verification_receipt_sha256":pass_proof["receipt_sha256"]}
            class NoInference:
                def start_practice(self,*_):raise AssertionError("unexpected new inference")
                def practice_status(self,*_):raise AssertionError("unexpected new inference")
            with patch.object(tc,"writer_status",return_value=idle):
                cycle=worker.run_case_teaching_cycle(root,request=cycle_request,read_practice=lambda:practice,
                    practice_client=NoInference(),read_teacher_input=no_new_grant,submit=second_submit,
                    read_rubric=lambda _:rubric,evaluate=evaluate,read_feedback=lambda _:rejected,register=register_final)
            self.assertEqual(cycle["status"],"TEACHER_CASE_REGISTERED")
            self.assertEqual(cycle["round"],2)
            self.assertEqual(cycle["candidate_digest"],next_packet["candidate_digest"])
            self.assertEqual(evaluations,[packet_v2["candidate_digest"],next_packet["candidate_digest"]])
            self.assertEqual(round_two,[two["case_teacher_effect_id"]])
            self.assertFalse(cycle["training_execution_authorized"])

            # Test the automatic length-limited retry on the same settled
            # second round without mutating the original saved fixture.
            from shutil import copytree
            with tempfile.TemporaryDirectory() as tmp_retry:
                retry_root=Path(tmp_retry)
                copytree(root,retry_root,dirs_exist_ok=True)
                path,binding,_=worker._guided_practice_binding(retry_root,next_req,practice)
                saved=tc.read_intent(path)
                truncated_body={**{k:v for k,v in saved.items() if k!="result_digest"},
                                "finish_reason":"length","answer":"Incomplete second revision"}
                # Separate fixture only; production receipts are immutable.
                path.unlink()
                truncated={**truncated_body,"result_digest":digest(truncated_body)}
                tc.reserve_intent(path,truncated)
                retry_req={**next_req,"retry_of":truncated["result_digest"]}
                starts=[]
                class LocalRetry:
                    def practice_status(self,r):
                        self.assert_req(r)
                        return {"state":"NOT_REQUESTED","request_digest":digest(r)}
                    def assert_req(self,r):
                        if r!=retry_req:raise AssertionError("unexpected request")
                    def start_practice(self,r):
                        self.assert_req(r)
                        starts.append(r)
                        def concise(model,messages):
                            if "previous attempt reached the output limit" not in messages[1]["content"]:
                                raise AssertionError("missing compact retry instruction")
                            return {"answer":"Complete concise second revision","finish_reason":"stop",
                                    "weight_identity":{"gate_model":model,"status":"NOT_VERIFIED"}}
                        result=worker._record_guided_practice(retry_root,r,lambda:practice,concise)
                        return {"state":"RECORDED","request_digest":digest(r),"result":result}
                def retry_evaluate(p):
                    if p==packet_v2:return fail_proof
                    self.assertEqual(p["revision"]["binding"]["retry_of"],truncated["result_digest"])
                    self.assertEqual(p["revision"]["finish_reason"],"stop")
                    body={**pass_body,"candidate_digest":p["candidate_digest"],
                          "revision_result_digest":p["revision"]["result_digest"]}
                    return {**body,"receipt_sha256":digest(body)}
                def retry_register(p):
                    return {**register(p),"verification_receipt_sha256":retry_evaluate(p)["receipt_sha256"]}
                with patch.object(tc,"writer_status",return_value=idle):
                    for client in (LocalRetry(),NoInference()):
                        result=worker.run_case_teaching_cycle(retry_root,request=cycle_request,
                            read_practice=lambda:practice,practice_client=client,
                            read_teacher_input=no_new_grant,submit=second_submit,
                            read_rubric=lambda _:rubric,evaluate=retry_evaluate,
                            read_feedback=lambda _:rejected,register=retry_register)
                        self.assertEqual(result["status"],"TEACHER_CASE_REGISTERED")
                        self.assertEqual(result["round"],2)
                self.assertEqual(starts,[retry_req])
                self.assertEqual(round_two,[two["case_teacher_effect_id"]])
                self.assertEqual(tc.read_intent(path),truncated)

    def test_case_teacher_progress_is_independent_of_local_writer(self):
        from runtime.qwen_distillation import digest
        request={"run_id":"fixture-run","dataset_version":None,"dev_digest":None,
                 "model_key":"qwen35","case_id":"case"}
        effect="case-teacher-"+"a"*64
        active={"state":"ACTIVE","dispatch":{},"kernel_lock":"EXCLUSIVE"}
        class Client:
            def practice_status(self,r):
                return {"state":"NOT_REQUESTED","request_digest":digest(r)}
            def start_practice(self,*_):
                raise AssertionError("local inference must wait")
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            with patch.object(tc,"writer_status",return_value=active), \
                 patch.object(worker,"_read_case_teacher_baseline",return_value=({},None,{},{})), \
                 patch.object(worker,"execute_case_teacher_request",return_value={"case_teacher_effect_id":effect}) as teacher, \
                 patch.object(worker,"_guided_practice_binding",return_value=(root/"unrecorded.json",{},[])), \
                 patch.object(worker,"prepare_case_teacher_evaluation_input") as evaluate:
                result=worker.run_case_teaching_cycle(root,request=request,read_practice=lambda:{},
                                                      practice_client=Client())
                self.assertEqual(result["status"],"REVISION_WAIT_LOCAL_RESOURCE")
                self.assertEqual(result["case_teacher_effect_id"],effect)
                teacher.assert_called_once()
                evaluate.assert_not_called()

    def test_case_teacher_practice_start_race_waits_without_repeating_effect(self):
        from runtime.qwen_distillation import digest
        request={"run_id":"fixture-run","dataset_version":None,"dev_digest":None,
                 "model_key":"qwen35","case_id":"case"}
        effect="case-teacher-"+"a"*64
        idle={"state":"RELEASED","dispatch":None,"kernel_lock":"SHARED_AVAILABLE"}
        class Client:
            def __init__(self,code):
                self.code=code
                self.starts=0
                self.reads=0
            def practice_status(self,r):
                self.reads+=1
                return {"state":"NOT_REQUESTED","request_digest":digest(r)}
            def start_practice(self,r):
                self.starts+=1
                raise AdmissionError(409,self.code)
        for code in ("TRAINING_PRACTICE_ALREADY_RUNNING","TRAINING_PRACTICE_RESOURCE_BUSY",
                     "TRAINING_OWNER_UNAVAILABLE"):
            with self.subTest(code=code), tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp)
                client=Client(code)
                with patch.object(tc,"writer_status",return_value=idle), \
                     patch.object(worker,"_read_case_teacher_baseline",return_value=({},None,{},{})), \
                     patch.object(worker,"execute_case_teacher_request",return_value={"case_teacher_effect_id":effect}) as teacher, \
                     patch.object(worker,"_guided_practice_binding",return_value=(root/"unrecorded.json",{},[])), \
                     patch.object(worker,"prepare_case_teacher_evaluation_input") as evaluate:
                    if code=="TRAINING_OWNER_UNAVAILABLE":
                        with self.assertRaisesRegex(AdmissionError,code):
                            worker.run_case_teaching_cycle(root,request=request,read_practice=lambda:{},
                                                          practice_client=client)
                        self.assertEqual(client.reads,1)
                    else:
                        result=worker.run_case_teaching_cycle(root,request=request,read_practice=lambda:{},
                                                              practice_client=client)
                        self.assertEqual(result["status"],"REVISION_WAIT_LOCAL_RESOURCE")
                        self.assertEqual(result["case_teacher_effect_id"],effect)
                        self.assertEqual(result["practice_request_digest"],digest({**request,"case_teacher_effect_id":effect}))
                        self.assertEqual(client.reads,2)
                    self.assertEqual(client.starts,1)
                    teacher.assert_called_once()
                    evaluate.assert_not_called()

    def test_next_practice_resumes_actual_snapshot_and_prevents_duplicate_inflight(self):
        from runtime.qwen_distillation import digest,MODEL
        exercises=[]
        for case in ("sft-1","sft-2"):
            body={"schema":"gace.kb.original-candidate-review-input.v1","asset_id":"original:"+case,
                  "case_id":case,"dataset_version":"original-v1","source_sha256":"a"*64,"archive_sha256":"b"*64,
                  "example_group_id":"prompt:"+"c"*64,"kind":"sft","review_input":{"instruction":case,"context":"Example fixture"},
                  "authority":"CANDIDATE_REVIEW_ONLY","execution_authorized":False}
            exercises.append({**body,"review_sha256":digest(body)})
        body={"schema":"gace.kb.student-practice/v1","dataset_version":"formal-v1","target_model":MODEL,
              "consumption_digest":"d"*64,"dataset_digest":"e"*64,"rights_receipt_sha256":"f"*64,"data_class":"LOCAL_ONLY",
              "training_execution_authorized":False,"external_transmission_authorized":False,"exercises":exercises}
        practice={**body,"practice_digest":digest(body)}
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/"training-owner").mkdir(mode=0o700)
            calls=[]
            def infer(model,messages):
                calls.append(messages)
                with self.assertRaisesRegex(AdmissionError,"PRACTICE_ALREADY_RUNNING"):
                    worker.record_next_student_practice(root,**args)
                return {"answer":"Student answer","finish_reason":"length" if len(calls)==1 else "stop",
                        "weight_identity":{"gate_model":model,"status":"NOT_VERIFIED"}}
            args={"run_id":"run-fixture","model_key":"qwen35","read_practice":lambda:practice,"infer":infer}
            with patch.object(tc,"writer_status",return_value={"state":"RELEASED","kernel_lock":"SHARED_AVAILABLE","dispatch":None}):
                first=worker.record_next_student_practice(root,**args)
                self.assertEqual(first["case_id"],"sft-1")
                self.assertEqual(first["counts"],{"total":2,"complete":0,"incomplete":1,"pending":1})
                second=worker.record_next_student_practice(root,**args)
                self.assertEqual(second["case_id"],"sft-2")
                self.assertEqual(second["counts"],{"total":2,"complete":1,"incomplete":1,"pending":0})
                done=worker.record_next_student_practice(root,**args)
                self.assertEqual(done["status"],"LOCAL_PRACTICE_SNAPSHOT_RECORDED")
                self.assertEqual(done["counts"],second["counts"])
                self.assertEqual(len(calls),2)
                self.assertEqual(done["quality_status"],"NOT_INDEPENDENTLY_VERIFIED")
                self.assertFalse(done["teacher_called"])
                self.assertFalse(done["training_execution_authorized"])

    def test_local_inference_uses_actual_compose_gate_identity(self):
        import json
        import urllib.request
        from runtime.model_gate import load_policy,DEFAULT_POLICY,model_specs_from_compose
        spec=model_specs_from_compose(Path(worker.__file__).resolve().parents[1]/"compose.runtime.yml",load_policy(DEFAULT_POLICY))["qwen35"]
        class Response:
            headers={"X-AI-Core-Weight-Identity":json.dumps({"schema":"gace.ai-core.inference-weight/v1","gate_model":"qwen35","model_id":spec["model_id"],"status":"NOT_VERIFIED"})}
            def __enter__(self):return self
            def __exit__(self,*_):pass
            def read(self,_):return json.dumps({"choices":[{"message":{"content":"fixture"},"finish_reason":"stop"}]}).encode()
        with patch.dict(os.environ,{"AI_CORE_API_KEY":"fixture-only-test-key"}),patch.object(urllib.request,"build_opener") as opener:
            opener.return_value.open.return_value=Response()
            result=worker.local_student_inference("qwen35",[{"role":"user","content":"fixture"}])
            request=opener.return_value.open.call_args.args[0]
            self.assertEqual(request.full_url,"http://127.0.0.1:%d/v1/chat/completions"%spec["gate_port"])
            self.assertEqual(json.loads(request.data)["model"],spec["model_id"])
            self.assertEqual(json.loads(request.data)["max_tokens"],8192)
            self.assertEqual(result["answer"],"fixture")


class PracticeExecutionTests(unittest.TestCase):
    def test_rpc_independent_execution_duplicate_and_restart_readback(self):
        import threading
        from runtime.qwen_distillation import digest,MODEL
        from runtime import training_owner as own
        case={"schema":"gace.kb.original-candidate-review-input.v1","asset_id":"original:sft-1",
              "case_id":"sft-1","dataset_version":"original-v1","source_sha256":"a"*64,"archive_sha256":"b"*64,
              "example_group_id":"prompt:"+"c"*64,"kind":"sft","review_input":{"instruction":"Find cause","context":"Fixture"},
              "authority":"CANDIDATE_REVIEW_ONLY","execution_authorized":False}
        body={"schema":"gace.kb.student-practice/v1","dataset_version":"formal-v1","target_model":MODEL,
              "consumption_digest":"d"*64,"dataset_digest":"e"*64,"rights_receipt_sha256":"f"*64,"data_class":"LOCAL_ONLY",
              "training_execution_authorized":False,"external_transmission_authorized":False,
              "exercises":[{**case,"review_sha256":digest(case)}]}
        practice={**body,"practice_digest":digest(body)}
        request={"run_id":"run-v1","dataset_version":None,"dev_digest":None,"model_key":"qwen35","case_id":"sft-1"}
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/"training-owner").mkdir(mode=0o700)
            started=threading.Event();release=threading.Event();calls=[]
            def infer(model,messages):
                calls.append(model);started.set()
                if not release.wait(5):raise RuntimeError("test timeout")
                return {"answer":"Fixture result","finish_reason":"stop","weight_identity":{"gate_model":model,"status":"NOT_VERIFIED"}}
            p=worker.StudentPracticeExecution(root,"authority","a"*64,infer=infer)
            server=own.owner_server(root,os.geteuid(),lambda *_:None,lambda *_:None,practice_execution=p)
            thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
            client=own.OwnerClient(root,os.geteuid())
            try:
                with patch.object(worker,"read_completed_practice",return_value=practice),patch.object(tc,"writer_status",return_value={"state":"RELEASED","kernel_lock":"SHARED_AVAILABLE","dispatch":None}):
                    self.assertEqual(client.practice_status(request)["state"],"NOT_REQUESTED")
                    self.assertEqual(client.start_practice(request)["state"],"ACCEPTED")
                    self.assertTrue(started.wait(3))
                    self.assertEqual(client.start_practice(request)["state"],"RUNNING")
                    with self.assertRaisesRegex(AdmissionError,"ALREADY_RUNNING"):
                        client.start_practice({**request,"case_id":"sft-2"})
                    self.assertEqual(calls,["qwen35"])
                    release.set();p.thread.join(5)
                    self.assertFalse(p.thread.is_alive())
                    receipt=client.practice_status(request)
                    self.assertEqual(receipt["state"],"RECORDED")
                    self.assertEqual(receipt["result"]["status"],"LOCAL_STUDENT_COMPLETE")
                    self.assertFalse(receipt["result"]["teacher_called"])
                    self.assertNotIn("answer",receipt["result"])
                    restored=worker.StudentPracticeExecution(root,"authority","a"*64,infer=infer)
                    self.assertEqual(restored.start(request),receipt)
                    self.assertEqual(calls,["qwen35"])
            finally:
                release.set()
                if p.thread is not None:p.thread.join(5)
                server.shutdown();server.server_close();thread.join(5)

    def test_unknown_reserved_request_never_redispatches(self):
        from runtime.qwen_distillation import digest
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);directory=root/"training-owner";directory.mkdir(mode=0o700)
            req={"run_id":"run-v1","dataset_version":None,"dev_digest":None,"model_key":"qwen35","case_id":"sft-1"}
            key=digest(req)
            tc.reserve_intent(directory/("practice-execution-"+key+".json"),
                              {"schema":"gace.ai-core.practice-execution/v1","request":req,"request_digest":key})
            p=worker.StudentPracticeExecution(root,"authority","a"*64)
            self.assertEqual(p.start(req)["state"],"OUTCOME_UNKNOWN")
            self.assertIsNone(p.thread)


class HistoricalGuidanceTests(unittest.TestCase):
    def test_actual_baseline_and_bound_historical_lesson_are_local_only(self):
        from runtime.qwen_distillation import digest,MODEL
        from runtime.remote_model_gate import MODEL_ID
        case={"schema":"gace.kb.original-candidate-review-input.v1","asset_id":"original:sft-1",
              "case_id":"sft-1","dataset_version":"original-v1","source_sha256":"a"*64,"archive_sha256":"b"*64,
              "example_group_id":"prompt:"+"c"*64,"kind":"sft","review_input":{"instruction":"Find cause","context":"Fixture"},
              "authority":"CANDIDATE_REVIEW_ONLY","execution_authorized":False}
        body={"schema":"gace.kb.student-practice/v1","dataset_version":"formal-v1","target_model":MODEL,
              "consumption_digest":"d"*64,"dataset_digest":"e"*64,"rights_receipt_sha256":"f"*64,"data_class":"LOCAL_ONLY",
              "training_execution_authorized":False,"external_transmission_authorized":False,
              "exercises":[{**case,"review_sha256":digest(case)}]}
        practice={**body,"practice_digest":digest(body)}
        base={"run_id":"run-v1","dataset_version":None,"dev_digest":None,"model_key":"qwen35","case_id":"sft-1"}
        guide={"schema":"gace.ai-core.historical-teacher-guidance/v1","batch_id":"teaching-batch-fixture",
               "turn_id":"12345678-1234-1234-1234-123456789abc","turn_sha256":"a"*64,"status_sha256":"b"*64,
               "topic":"debugging","stage_index":0,"stage":{"state":"complete","phase":"teacher_lesson","model":"deepseek",
                 "model_id":MODEL_ID,"cost":0.001,"output":{"lesson":"Reproduce first","exercise":"Find cause","criteria":"Evidence"}}}
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);directory=root/"training-owner";directory.mkdir(mode=0o700)
            gd=digest(guide);tc.reserve_intent(directory/("teacher-guidance-"+gd+".json"),guide)
            req={**base,"guidance_digest":gd};calls=[]
            def infer(model,messages):
                calls.append(messages)
                return {"answer":"Initial answer" if len(calls)==1 else "Revised answer","finish_reason":"length" if len(calls)==2 else "stop",
                        "weight_identity":{"gate_model":model,"status":"NOT_VERIFIED"}}
            idle={"state":"RELEASED","kernel_lock":"SHARED_AVAILABLE","dispatch":None}
            with patch.object(tc,"writer_status",return_value=idle),patch.object(worker,"read_completed_practice",return_value=practice):
                with self.assertRaisesRegex(AdmissionError,"GUIDANCE_BASELINE_REQUIRED"):
                    worker._guided_practice_binding(root,req,practice)
                worker.record_student_practice(root,run_id=base["run_id"],case_id=base["case_id"],model_key="qwen35",read_practice=lambda:practice,infer=infer)
                p=worker.StudentPracticeExecution(root,"authority","a"*64,infer=infer)
                self.assertEqual(p.start(req)["state"],"ACCEPTED");p.thread.join(5)
                first=p.status(req);self.assertEqual(first["state"],"RECORDED")
                self.assertEqual(first["result"]["status"],"LOCAL_GUIDED_INCOMPLETE")
                self.assertEqual(p.start(req),first)
                with self.assertRaisesRegex(AdmissionError,"GUIDANCE_RETRY_INCOMPLETE_REQUIRED"):
                    worker._guided_practice_binding(root,{**req,"retry_of":"0"*64},practice)
                retry={**req,"retry_of":first["result"]["result_digest"]}
                self.assertEqual(p.start(retry)["state"],"ACCEPTED");p.thread.join(5)
                receipt=p.status(retry);self.assertEqual(receipt["state"],"RECORDED")
                self.assertEqual(receipt["result"]["status"],"LOCAL_GUIDED_COMPLETE")
                self.assertEqual(p.status(req),first)
                self.assertNotEqual(receipt["result"]["result_digest"],first["result"]["result_digest"])
                self.assertFalse(receipt["result"]["case_specific_teacher_review"])
                self.assertFalse(receipt["result"]["training_execution_authorized"])
                self.assertEqual(receipt["result"]["quality_status"],"NOT_INDEPENDENTLY_VERIFIED")
                self.assertIn("Reproduce first",calls[1][1]["content"])
                self.assertIn("Initial answer",calls[1][1]["content"])
                self.assertEqual(p.start(retry),receipt);self.assertEqual(len(calls),3)
                self.assertEqual(calls[1],calls[2])
                with self.assertRaisesRegex(AdmissionError,"GUIDANCE_SOURCE_INVALID"):
                    worker.read_historical_teacher_guidance(root,"0"*64)
