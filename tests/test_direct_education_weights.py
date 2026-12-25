import unittest
from unittest.mock import patch
from runtime.training_owner_worker import latest_direct_trained_run,native_sft_first_pass_complete
from runtime.model_gate import AdmissionError
from runtime.training_owner_worker import validate_native_education_weight
class DirectEducationWeightsTests(unittest.TestCase):
    def test_latest_same_model_not_old_live_or_other_model(self):
        j={"state":"RELEASED","completed_runs":{"legacy":{"generation":1,"model":"qwen35"},
             "direct-native-first":{"generation":2,"model":"qwen35"},
             "direct-native-last":{"generation":3,"model":"qwen35"},
             "direct-native-coder":{"generation":4,"model":"coder"}}}
        with patch("runtime.training_writer.read_record",return_value=j):
            self.assertEqual(latest_direct_trained_run("/unused","qwen35","direct-native-first"),"direct-native-last")
            with self.assertRaises(AdmissionError):
                latest_direct_trained_run("/unused","qwen35","legacy")
            with self.assertRaises(AdmissionError):
                latest_direct_trained_run("/unused","coder","direct-native-first")

    def test_decision_lane_does_not_block_second_stage(self):
        decision={"dataset_version":"direct-native-decision-fixture","target_model":"Qwen/Qwen3.5-4B",
                  "dev_holdout_digest":"a"*64,"memory_reservation_bytes":24*1024**3,
                  "previous_version":None,"objective":"decision-v1","run_id":"decision-fixture"}
        self.assertTrue(native_sft_first_pass_complete(None))
        self.assertTrue(native_sft_first_pass_complete(decision))
        for bad in ({"dataset_version":"direct-native-fixture"},{**decision,"run_id":"direct-native-fixture"},
                    {**decision,"objective":"sft"},{**decision,"dev_holdout_digest":"invalid"}):
            self.assertFalse(native_sft_first_pass_complete(bad))

    def test_direct_education_requires_trained_not_live_or_decision_weights(self):
        source={"schema":"gace.direct-native-review/v1","dataset_version":"direct-native-first","review_sha256":"a"*64}
        model="Qwen/Qwen3.5-4B"
        binding={"run_id":source["dataset_version"],"dataset_version":source["dataset_version"],
                 "target_model":model,"review_sha256":source["review_sha256"]}
        weight={"schema":"gace.ai-core.inference-weight/v1","gate_model":"qwen35","model_id":model,
                "status":"NOT_VERIFIED","training_run_id":"direct-native-last",
                "trained_binding_digest":"b"*64,"artifact_sha256":"c"*64}
        record={"binding":binding,"weight_identity":weight}
        validate_native_education_weight(source,record,"qwen35")
        for bad in ({**weight,"training_run_id":"legacy"},{**weight,"training_run_id":"direct-native-decision-fixture"},
                    {**weight,"artifact_sha256":"invalid"},{**weight,"model_id":"Qwen/Qwen2.5-Coder-7B-Instruct"}):
            with self.assertRaises(AdmissionError):
                validate_native_education_weight(source,{**record,"weight_identity":bad},"qwen35")
        with self.assertRaises(AdmissionError):
            validate_native_education_weight(source,{**record,"binding":{**binding,"run_id":"direct-native-other"}},"qwen35")

    def test_owner_continues_completed_originals_without_new_queue_or_paid_grant(self):
        from runtime.training_owner_worker import NativeEducationContinuation
        from unittest.mock import Mock
        first={"dataset_version":"direct-native-first","target_model":"Qwen/Qwen3.5-4B",
               "dev_holdout_digest":"a"*64,"memory_reservation_bytes":24*1024**3}
        second={"dataset_version":"direct-native-second","target_model":"Qwen/Qwen2.5-Coder-7B-Instruct",
                "dev_holdout_digest":"a"*64,"memory_reservation_bytes":32*1024**3}
        history={first["dataset_version"]:{"generation":1,"model":"qwen35"},second["dataset_version"]:{"generation":2,"model":"coder"}}
        journal={"state":"RELEASED","completed_runs":history}
        status={"state":"RELEASED","kernel_lock":"SHARED_AVAILABLE","dispatch":None}
        session=Mock()
        def invoke(op,args):
            if op=="probe":return {"operations":["read_next_native_training","read_direct_teacher_case_input",
                "read_case_teacher_rubric","evaluate_case_teacher_candidate","register_teacher_candidate"]}
            if not args[0]:return first
            return None
        session.invoke.side_effect=invoke
        runner=NativeEducationContinuation("/unused","/authority","b"*64,session,clock=lambda:100)
        result={"status":"TEACHING_CASES_PENDING","registered":0,
                "results":[{"status":"CASE_TEACHER_PROVIDER_CREDIT_EXHAUSTED"}],"training_execution_authorized":False}
        with patch("runtime.training_control.writer_status",return_value=status),patch("runtime.training_writer.read_record",return_value=journal),patch(
                "runtime.training_owner_worker.run_selected_teaching_cases",return_value=result) as cycle:
            self.assertTrue(runner.run_once())
            self.assertEqual(cycle.call_args.kwargs["request"]["run_id"],first["dataset_version"])
            self.assertTrue(cycle.call_args.kwargs["allow_new_paid"])
            self.assertTrue(runner.run_once())
            self.assertEqual(cycle.call_args.kwargs["request"]["run_id"],second["dataset_version"])
            self.assertFalse(cycle.call_args.kwargs["allow_new_paid"])
            session.invoke.side_effect=lambda op,args:invoke(op,args) if op=="probe" or not args[0] else second
            self.assertFalse(runner.run_once())
            self.assertEqual(cycle.call_count,2)

    def test_education_requires_real_prior_and_verified_rows(self):
        from runtime.training_owner_worker import native_sft_first_pass_complete,require_native_education_rows
        model="Qwen/Qwen3.5-4B"
        job={"dataset_version":"native-education-first","target_model":model,"dev_holdout_digest":"a"*64,"memory_reservation_bytes":24*1024**3,"previous_version":"direct-native-last"}
        self.assertTrue(native_sft_first_pass_complete(job))
        self.assertFalse(native_sft_first_pass_complete({**job,"previous_version":None}))
        self.assertFalse(native_sft_first_pass_complete({**job,"previous_version":"direct-native-decision-last"}))
        row={"schema":"debugai.teacher-training-candidate/v2","provenance":"case_teacher_verified","teacher_model":"deepseek/deepseek-v4.1-flash-1017","student_model":model,"candidate_digest":"b"*64}
        require_native_education_rows([row],[],model)
        for bad,replay in (([row],["legacy"]),([{**row,"provenance":"public_teacher_original_verified"}],[]),([{**row,"student_model":"Qwen/Qwen2.5-Coder-7B-Instruct"}],[])):
            with self.assertRaises(AdmissionError):require_native_education_rows(bad,replay,model)

    def test_education_reuses_latest_updated_weights_and_pins_revision(self):
        j={"state":"RELEASED","completed_runs":{"direct-native-first":{"generation":1,"model":"qwen35"},
            "direct-native-last":{"generation":2,"model":"qwen35"},"native-education-first":{"generation":3,"model":"qwen35"},
            "decision-last":{"generation":4,"model":"qwen35"},"native-education-coder":{"generation":5,"model":"coder"}}}
        with patch("runtime.training_writer.read_record",return_value=j):
            self.assertEqual(latest_direct_trained_run("/unused","qwen35","direct-native-first"),"native-education-first")
            self.assertEqual(latest_direct_trained_run("/unused","qwen35","direct-native-first",pinned_run="direct-native-last"),"direct-native-last")
            with self.assertRaises(AdmissionError):latest_direct_trained_run("/unused","qwen35","direct-native-first",pinned_run="native-education-coder")
            with self.assertRaises(AdmissionError):latest_direct_trained_run("/unused","qwen35","direct-native-last",pinned_run="direct-native-first")

    def test_first_native_pass_does_not_depend_on_unrelated_legacy_receipt(self):
        from runtime.training_owner_worker import prepare_next_native_training
        from unittest.mock import Mock
        record={"state":"RELEASED","run_id":"legacy-qualified","epoch":3,"model":"qwen35","binding_sha256":"a"*64,"completed_runs":{}}
        state={"state":"RELEASED","kernel_lock":"SHARED_AVAILABLE","dispatch":None,"record":record}
        selected={"dataset_version":"direct-native-first","target_model":"Qwen/Qwen3.5-4B","dev_holdout_digest":"b"*64,"memory_reservation_bytes":24*1024**3}
        kb=Mock()
        kb.invoke.side_effect=lambda op,args:{"operations":["read_next_native_training","read_next_native_training_interleaved","read_next_native_training_alternate"]} if op=="probe" else selected
        def prep(folder,**kw):
            self.assertNotIn("prior_run_id",kw)
            return {"expected_generation":3,"run_id":selected["dataset_version"],"request_id":kw["request_id"]}
        with patch("runtime.training_control.writer_status",return_value=state),patch("runtime.training_writer.read_record",return_value=record),patch("runtime.training_owner_worker.configured_authority",return_value={"read_authorized_verified_batch":None,"read_dev_holdout":None}),patch("runtime.training_job.prepare",side_effect=prep),patch("runtime.training_owner_worker.reconcile_completed_batch",side_effect=AdmissionError(503,"LEGACY_RECEIPT_UNAVAILABLE")) as reconcile:
            self.assertEqual(prepare_next_native_training("/unused","/authority","c"*64,kb,clock=lambda:3700)["state"],"NATIVE_READY")
            reconcile.assert_not_called()
            record["run_id"]="direct-native-previous"
            with self.assertRaisesRegex(AdmissionError,"LEGACY_RECEIPT_UNAVAILABLE"):
                prepare_next_native_training("/unused","/authority","c"*64,kb,clock=lambda:3700)
            reconcile.assert_called_once()
            record["run_id"]="decision-previous"
            with self.assertRaisesRegex(AdmissionError,"LEGACY_RECEIPT_UNAVAILABLE"):
                prepare_next_native_training("/unused","/authority","c"*64,kb,clock=lambda:3700)
            self.assertEqual(reconcile.call_count,2)

    def test_native_dispatch_negotiates_new_queue_without_changing_legacy_observers(self):
        from runtime.training_owner_worker import prepare_next_native_training
        from unittest.mock import Mock
        state={"state":"NO_RECORD","kernel_lock":"SHARED_AVAILABLE","dispatch":None}
        selected={"dataset_version":"direct-native-first","target_model":"Qwen/Qwen3.5-4B",
                  "dev_holdout_digest":"b"*64,"memory_reservation_bytes":24*1024**3}
        legacy="read_next_native_training"
        interleaved="read_next_native_training_interleaved"
        alternate="read_next_native_training_alternate"
        for ops,enabled in (([legacy],False),([legacy,interleaved],False),
                            ([legacy,alternate],False),([legacy,interleaved,alternate],True)):
            with self.subTest(ops=ops):
                kb=Mock()
                def invoke(op,args):
                    if op=="probe":return {"operations":ops}
                    self.assertEqual(op,interleaved)  # legacy remains observation only
                    return selected
                kb.invoke.side_effect=invoke
                def prep(folder,**kw):
                    return {"expected_generation":0,"run_id":selected["dataset_version"],"request_id":kw["request_id"]}
                with patch("runtime.training_control.writer_status",return_value=state),patch("runtime.training_writer.read_record",return_value=None),patch("runtime.training_owner_worker.configured_authority",return_value={"read_authorized_verified_batch":None,"read_dev_holdout":None}),patch("runtime.training_job.prepare",side_effect=prep) as preparation:
                    actual=prepare_next_native_training("/unused","/authority","c"*64,kb,clock=lambda:3700)
                    if enabled:
                        self.assertEqual(actual["state"],"NATIVE_READY")
                        preparation.assert_called_once()
                    else:
                        self.assertEqual(actual,{"state":"DISABLED"})
                        preparation.assert_not_called()
                self.assertEqual([c.args[0] for c in kb.invoke.call_args_list],["probe",interleaved,interleaved] if enabled else ["probe"])

    def test_explicit_first_preparation_denial_isolated_but_unknown_is_not(self):
        from runtime.training_owner_worker import prepare_next_native_training
        from unittest.mock import Mock
        state={"state":"NO_RECORD","kernel_lock":"SHARED_AVAILABLE","dispatch":None}
        sft={"dataset_version":"direct-native-first","target_model":"Qwen/Qwen3.5-4B",
             "dev_holdout_digest":"b"*64,"memory_reservation_bytes":24*1024**3}
        decision={**sft,"dataset_version":"direct-native-decision-first",
                  "previous_version":None,"objective":"decision-v1","run_id":"decision-first"}
        ops=["read_next_native_training","read_next_native_training_interleaved","read_next_native_training_alternate"]
        for first,other in ((sft,decision),(decision,sft)):
            for known in (True,False):
                with self.subTest(first=first["dataset_version"],known=known):
                    kb=Mock()
                    def invoke(op,args):
                        if op=="probe":return {"operations":ops}
                        if op==ops[1]:return first
                        if op==ops[2]:
                            self.assertEqual(args,[[],first["dataset_version"]])
                            return other
                        if op=="prepare_formal_batch" and args[0]==first["dataset_version"]:
                            raise AdmissionError(403,"TRAINING_KB_OWNER_DENIED") if known else AdmissionError(503,"TRAINING_KB_OUTCOME_UNKNOWN")
                        return {"batch":{"rows":[{"schema":"gace.direct-public-decision/v1" if other is decision else "gace.direct-native-teacher-pair/v1"}],"retained_replay_asset_ids":[]}}
                    kb.invoke.side_effect=invoke
                    def prep(folder,**kw):
                        kw["read_prepared"](kw["version"],"Qwen/Qwen3.5-4B","b"*64)
                        return {"expected_generation":0,"run_id":kw["run_id"],"request_id":kw["request_id"]}
                    with patch("runtime.training_control.writer_status",return_value=state),patch("runtime.training_writer.read_record",return_value=None),patch("runtime.training_owner_worker.configured_authority",return_value={"read_authorized_verified_batch":None,"read_dev_holdout":None}),patch("runtime.training_job.require_teacher_derived_rows"),patch("runtime.training_job.prepare",side_effect=prep):
                        if known:
                            result=prepare_next_native_training("/unused","/authority","c"*64,kb,clock=lambda:3700)
                            self.assertEqual(result["request"]["run_id"],other.get("run_id",other["dataset_version"]))
                        else:
                            with self.assertRaisesRegex(AdmissionError,"TRAINING_KB_OUTCOME_UNKNOWN"):
                                prepare_next_native_training("/unused","/authority","c"*64,kb,clock=lambda:3700)
                            self.assertNotIn(ops[2],[c.args[0] for c in kb.invoke.call_args_list])
