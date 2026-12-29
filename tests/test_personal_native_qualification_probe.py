"""Owner probe entrypoint against existing local HTTP Gate, not live models."""
import contextlib
import io
import json
import os
import sys
from pathlib import Path
import tempfile
import unittest
from http.server import BaseHTTPRequestHandler
from unittest.mock import patch

from scripts import host_uds_inference_probe as probe
from runtime.personal_inference_profile import PERSONAL_IDENTITIES
import test_inference_support_gate as fixtures


class PersonalNativeQualificationProbeTests(unittest.TestCase):
    setUp = fixtures.InferenceSupportGateTests.setUp
    tearDown = fixtures.InferenceSupportGateTests.tearDown
    configure = fixtures.InferenceSupportGateTests.configure

    def invoke(self, model, candidate, *, authorized=True, finish='stop', answer='60%', usage=None,
               different_count=False, enabled=True, extra=(), owner_defaults=None, omit_resource=False, omit_timings=False):
        self.configure(model, enabled)
        if owner_defaults is not None:
            self.coord.specs[model]["native_inference_defaults"] = owner_defaults
        observed = self.fixture.backend_requests
        actual_usage = {'prompt_tokens':3000,'completion_tokens':20,'total_tokens':3020,
                        'prompt_tokens_details':{'cached_tokens':100},'completion_tokens_details':{'reasoning_tokens':10}} if usage is None else usage
        class Backend(BaseHTTPRequestHandler):
            def log_message(self,*_): pass
            def do_GET(self):
                self.send_response(200); self.end_headers()
                self.wfile.write(b'{"default_generation_settings":{"n_ctx":8192},"total_slots":1}')
            def do_POST(self):
                body=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                observed.append((self.path,body))
                if self.path=='/v1/chat/completions/input_tokens':
                    count=3000+int(different_count and len(observed)>1)
                    output={'input_tokens':count}
                else:
                    selected_usage=dict(actual_usage)
                    if usage is None and body.get('cache_prompt') is False:
                        selected_usage['prompt_tokens_details']={'cached_tokens':0}
                    output={'choices':[{'message':{'content':answer},'finish_reason':finish}], 'usage':selected_usage}
                    if not omit_timings:
                        output['timings']={'prompt_ms':10.5,'predicted_ms':40.0}
                        cached=selected_usage.get('prompt_tokens_details',{}).get('cached_tokens')
                        if type(cached) is int:
                            output['timings'].update(cache_n=cached,prompt_n=3000-cached,predicted_n=20)
                raw=json.dumps(output).encode(); self.send_response(200)
                self.send_header('Content-Type','application/json'); self.send_header('Content-Length',str(len(raw))); self.end_headers(); self.wfile.write(raw)
        self.fixture.backend.RequestHandlerClass=Backend
        model_id,_=PERSONAL_IDENTITIES[model]
        port=self.fixture.gate.server_address[1]
        env={'AI_CORE_API_KEY':'EXISTING_TEST_KEY_12345','AI_CORE_PERSONAL_PROBE_AUTHORIZED':'1' if authorized else '0'}
        capture=io.StringIO()
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            for name,value in {"memory.current":"1000", "memory.high":"2000", "memory.max":"3000", "memory.swap.current":"0",
                               "cpu.max":"600000 100000", "cpu.stat":"usage_usec 12345\n", "memory.events":"oom_kill 0\n"}.items():
                (root/name).write_text(value)
            with patch('runtime.model_gate.parent_cgroup_folder',return_value=root / "missing" if omit_resource else root),\
                patch.dict(os.environ,env),patch.dict(PERSONAL_IDENTITIES,{model:(model_id,port)}),\
                patch.object(sys,'argv',['host_uds_inference_probe.py',model,'--personal-native',candidate,*extra]),\
                contextlib.redirect_stdout(capture):
                exit_code=probe.main()
        report=json.loads(capture.getvalue())
        return exit_code,report

    def test_four_personal_candidates_use_original_admitted_gate(self):
        cases={'mimo9b':'stage1_measurement_locked','deepseek4b':'design_candidate_low',
               'qwen38':'research_candidate','dasd4b':'official_direct'}
        for model,candidate in cases.items():
            with self.subTest(model=model):
                code,report=self.invoke(model,candidate,extra=("--reasoning-tokens","512") if model=="dasd4b" else ())
                self.assertEqual(code,0,report)
                self.assertEqual(report['result'],'PROBE_CASE_PASS_NOT_FORMAL_ACCEPTANCE')
                self.assertEqual(report['model'],model)
                self.assertEqual(report['candidate'],candidate)
                self.assertEqual(report['settings_application_status'],'UNCONFIRMED')
                self.assertEqual(report['weight_identity_status'],'NOT_VERIFIED')
                self.assertIs(report['formal_acceptance_claimed'],False)
                self.assertEqual(report['metrics']['reasoning_tokens'],10)
                self.assertEqual(report['metrics']['cached_prompt_tokens'],100)
                self.assertEqual(report['metrics']['backend_prefill_ms'],10.5)
                self.assertEqual(report['metrics']['backend_decode_ms'],40.0)
                self.assertTrue(report['preflight_matches_generation'])
                actual=[body for path,body in self.fixture.backend_requests if path=='/v1/chat/completions']
                self.assertEqual(len(actual),1)
                self.assertEqual(actual[0]['model'],PERSONAL_IDENTITIES[model][0])
                self.assertEqual(actual[0].get('reasoning_budget_tokens'),512 if model in ('mimo9b','dasd4b') else None)
                self.assertEqual(actual[0].get('temperature'), {'mimo9b':0.4,'deepseek4b':0.4,'qwen38':0.6,'dasd4b':1.0}[model])
                self.assertEqual(self.coord.active[model],0)
                self.assertNotIn('60%',json.dumps(report))
                self.assertNotIn('EXISTING_TEST_KEY',json.dumps(report))
                self.assertNotIn('First use 20%',json.dumps(report))
                self.assertEqual(report['parent_resource_observation']['status'],'PARENT_READBACK_OBSERVED')
                self.assertEqual(report['parent_resource_observation']['attribution'],'SHARED_PARENT_NOT_MODEL_SPECIFIC')
                self.assertEqual(report['parent_resource_observation']['parent_cpu_usage_usec_delta'],0)

    def test_unapproved_or_unknown_candidate_never_dispatches(self):
        for candidate,authorized in (('stage1_measurement_locked',False),('made_up_candidate',True)):
            with self.subTest(candidate=candidate,authorized=authorized):
                code,report=self.invoke('mimo9b',candidate,authorized=authorized)
                self.assertNotEqual(code,0)
                self.assertIn(report['result'],('NOT_AUTHORIZED','INVALID_CANDIDATE'))
                self.assertEqual(self.fixture.backend_requests,[])

    def test_wrong_or_incomplete_model_result_is_not_pass(self):
        for finish,answer in (('stop','40%'),('length','60%')):
            code,report=self.invoke('mimo9b','stage1_measurement_locked',finish=finish,answer=answer)
            self.assertNotEqual(code,0,report)
            self.assertEqual(report['result'],'PROBE_CASE_FAIL')
            self.assertFalse(report['fixed_answer_check_pass'])
            self.assertNotIn(answer,json.dumps(report))

    def test_native_disabled_and_different_generation_count_not_pass(self):
        code,report=self.invoke('qwen38','research_candidate',enabled=False)
        self.assertNotEqual(code,0,report)
        self.assertEqual(self.fixture.backend_requests,[])
        code,report=self.invoke('mimo9b','stage1_measurement_locked',different_count=True)
        self.assertNotEqual(code,0,report)
        self.assertEqual(report['result'],'PROBE_CASE_FAIL')
        self.assertFalse(report['preflight_matches_generation'])
        self.assertEqual(sum(p=='/v1/chat/completions' for p,_ in self.fixture.backend_requests),1)

    def test_contradictory_usage_not_qualified(self):
        code,report=self.invoke('mimo9b','stage1_measurement_locked',usage={'prompt_tokens':3000,'completion_tokens':20,'total_tokens':10})
        self.assertNotEqual(code,0,report)
        self.assertIsNone(report['metrics']['prompt_tokens'])
        self.assertIsNone(report['metrics']['output_tokens'])
        self.assertIsNone(report['metrics']['reasoning_tokens'])

    def test_explicit_budget_cache_and_owner_defaults_select_existing_policy(self):
        code,report=self.invoke('qwen38','owner-defaults',owner_defaults={'temperature':0.6,'top_p':0.95,'enable_thinking':True},
                                extra=('--reasoning-tokens','640','--cache-prompt','off','--max-tokens','1536','--answer-reserve','320'))
        self.assertEqual(code,0,report)
        self.assertEqual(report['budget_mode'],'explicit')
        self.assertEqual(report['reasoning_budget_requested'],640)
        self.assertEqual(report['answer_reserve_tokens'],320)
        self.assertIs(report['cache_prompt_requested'],False)
        self.assertEqual(report['candidate_settings_sources']['temperature'],'OWNER_DEFAULT')
        self.assertEqual(report['candidate_settings_sources']['enable_thinking'],'CALLER')
        self.assertEqual(report['requested_settings']['temperature'],0.6)
        actual=[body for path,body in self.fixture.backend_requests if path=='/v1/chat/completions'][0]
        self.assertEqual(actual['reasoning_budget_tokens'],640)
        self.assertIs(actual['cache_prompt'],False)
        self.assertEqual(actual['max_tokens'],1536)

    def test_cache_off_positive_provider_counter_never_qualifies_correct_answer(self):
        usage={'prompt_tokens':3000,'completion_tokens':20,'total_tokens':3020,
               'prompt_tokens_details':{'cached_tokens':100},'completion_tokens_details':{'reasoning_tokens':10}}
        code,report=self.invoke('mimo9b','stage1_measurement_locked',usage=usage,extra=('--cache-prompt','off'))
        self.assertNotEqual(code,0);self.assertTrue(report['fixed_answer_check_pass'])
        self.assertTrue(report['cache_observation_gate_binding'])
        self.assertEqual(report['cache_observation']['cache_intent_status'],'OFF_POSITIVE_REPORTED')
        self.assertEqual(report['cache_observation']['status'],'CONTRADICTORY')
        self.assertEqual(sum(p=='/v1/chat/completions' for p,_ in self.fixture.backend_requests),1)

    def test_invalid_dasd_budget_and_unsupported_legacy_candidate_fail_before_gate(self):
        for candidate,extra in (('official_direct',()),('legacy_two_phase_comparison',('--reasoning-tokens','512')),
                                ('official_direct',('--reasoning-tokens','999',))):
            code,report=self.invoke('dasd4b',candidate,extra=extra)
            self.assertNotEqual(code,0,report)
            self.assertIn(report['result'],('INVALID_PROBE_BUDGET','INVALID_CANDIDATE'))
            self.assertEqual(self.fixture.backend_requests,[])

    def test_unknown_parent_resources_never_qualified_AS_model_specific(self):
        code,report=self.invoke('deepseek4b','design_candidate_low',omit_resource=True)
        self.assertEqual(code,0,report)
        self.assertEqual(report['parent_resource_observation']['status'],'NOT_AVAILABLE')
        self.assertEqual(report['parent_resource_observation']['attribution'],'SHARED_PARENT_NOT_MODEL_SPECIFIC')
        self.assertIs(report['formal_acceptance_claimed'],False)

    def test_fixed_normal_conflict_and_long_context_are_same_source_for_four_models(self):
        cases={'fixed_evidence_normal_v1':'AGREE','fixed_evidence_conflict_v1':'CONFLICT',
               'fixed_long_context_v1':'V057-359'}
        models={'mimo9b':'stage1_measurement_locked','deepseek4b':'design_candidate_low',
                'qwen38':'research_candidate','dasd4b':'official_direct'}
        for case,answer in cases.items():
            digests=set()
            for model,candidate in models.items():
                with self.subTest(case=case,model=model):
                    extra=('--case',case,'--cache-prompt','off','--max-tokens','1536','--answer-reserve','320','--reasoning-tokens','640')
                    code,report=self.invoke(model,candidate,answer=answer,extra=extra)
                    self.assertEqual(code,0,report)
                    self.assertEqual(report['case'],case)
                    self.assertRegex(report['case_fixture_sha256'],r'^[0-9a-f]{64}$')
                    digests.add(report['case_fixture_sha256'])
                    self.assertTrue(report['fixed_answer_check_pass'])
                    self.assertIs(report['cache_prompt_requested'],False)
                    self.assertEqual(report['reasoning_budget_requested'],640)
                    actual=[body for path,body in self.fixture.backend_requests if path=='/v1/chat/completions']
                    self.assertEqual(len(actual),1)
                    if case=='fixed_long_context_v1':
                        user=[m['content'] for m in actual[0]['messages'] if m['role']=='user']
                        self.assertGreater(sum(map(len,user)),8000)
                        self.assertIn('REC057',user[0])
                        self.assertIn('REC139',user[0])
                    self.assertNotIn(answer,json.dumps(report))
                    self.assertEqual(self.coord.active[model],0)
            self.assertEqual(len(digests),1)

    def test_evidence_false_acceptance_wrong_answer_fails(self):
        for case,wrong in (('fixed_evidence_normal_v1','CONFLICT'),('fixed_evidence_conflict_v1','AGREE'),('fixed_long_context_v1','V057-000')):
            code,report=self.invoke('qwen38','research_candidate',answer=wrong,extra=('--case',case))
            self.assertNotEqual(code,0,report)
            self.assertFalse(report['fixed_answer_check_pass'])
            self.assertEqual(report['result'],'PROBE_CASE_FAIL')

    def test_fixed_answer_failure_diagnostic_is_bounded_and_does_not_relax_oracle(self):
        cases = (
            ("stop", "60%", "EXACT"),
            ("stop", "Answer: 60% PRIVATE_SENTINEL", "EXPECTED_LITERAL_NOT_EXACT"),
            ("stop", "40% PRIVATE_SENTINEL", "ANSWER_MISMATCH"),
            ("length", "60%", "FINISH_NOT_STOP"),
            ("stop", "", "NO_VISIBLE_TEXT"),
        )
        for finish, answer, expected in cases:
            with self.subTest(finish=finish, status=expected):
                code, report = self.invoke('mimo9b', 'stage1_measurement_locked',
                                           answer=answer, finish=finish)
                self.assertEqual(report['fixed_answer_observation']['status'], expected)
                self.assertEqual(report['fixed_answer_check_pass'], expected == 'EXACT')
                self.assertEqual(code == 0, expected == 'EXACT')
                self.assertNotIn('PRIVATE_SENTINEL', json.dumps(report))
                self.assertNotIn('60%', json.dumps(report))

    def test_native_independent_cove_fixed_oracle_and_draft_isolation(self):
        extra=('--case','fixed_independent_cove_v1','--reasoning-tokens','512')
        for answer,pass_case in (('INDEPENDENT_ANSWER: 60%\nINDEPENDENT_STATUS: PASS',True),
                                 ('INDEPENDENT_ANSWER: 40%\nINDEPENDENT_STATUS: PASS',False),
                                 ('INDEPENDENT_ANSWER: 70%\nINDEPENDENT_STATUS: PASS',False),
                                 ('INDEPENDENT_STATUS: PASS',False)):
            with self.subTest(answer=answer):
                code,report=self.invoke('mimo9b','stage1_measurement_locked',answer=answer,extra=extra)
                self.assertEqual(code==0,pass_case,report)
                self.assertEqual(report['fixed_answer_check_pass'],pass_case)
                self.assertIs(report['formal_acceptance_claimed'],False)
                self.assertIs(report['independent_cove_observation']['physical_context_isolation_verified'],False)
                self.assertEqual(sum(p=='/v1/chat/completions' for p,_ in self.fixture.backend_requests),1)
                for _,body in self.fixture.backend_requests:
                    self.assertIs(body['cache_prompt'],False)
                    self.assertNotIn('ai_core_cove',body)
                    self.assertNotIn('40% PRIVATE_DRAFT_SENTINEL',json.dumps(body))
                self.assertNotIn('INDEPENDENT_ANSWER',json.dumps(report))

    def test_independent_cove_cache_off_positive_is_explicit_contradiction(self):
        usage={'prompt_tokens':3000,'completion_tokens':20,'total_tokens':3020,
               'prompt_tokens_details':{'cached_tokens':100},'completion_tokens_details':{'reasoning_tokens':10}}
        code,report=self.invoke('mimo9b','stage1_measurement_locked',
            answer='INDEPENDENT_ANSWER: 60%\nINDEPENDENT_STATUS: PASS',usage=usage,
            extra=('--case','fixed_independent_cove_v1','--reasoning-tokens','512'))
        self.assertNotEqual(code,0,report)
        self.assertEqual(report['cache_observation']['cache_intent_status'],'OFF_POSITIVE_REPORTED')
        self.assertFalse(report['independent_cove_observation']['physical_context_isolation_verified'])
        self.assertEqual(sum(p=='/v1/chat/completions' for p,_ in self.fixture.backend_requests),1)

    def test_invalid_cove_model_budget_cache_or_authority_rejected_before_gate(self):
        for model,candidate,extra,authorized in (
            ('qwen38','research_candidate',('--case','fixed_independent_cove_v1','--reasoning-tokens','512'),True),
            ('mimo9b','stage1_measurement_locked',('--case','fixed_independent_cove_v1'),True),
            ('mimo9b','stage1_measurement_locked',('--case','fixed_independent_cove_v1','--reasoning-tokens','512','--cache-prompt','on'),True),
            ('mimo9b','stage1_measurement_locked',('--case','fixed_independent_cove_v1','--reasoning-tokens','512'),False)):
            code,report=self.invoke(model,candidate,extra=extra,authorized=authorized)
            self.assertNotEqual(code,0,report)
            self.assertIn(report['result'],('INVALID_CASE_PROFILE','NOT_AUTHORIZED'))
            self.assertEqual(self.fixture.backend_requests,[])

    def test_budget_calibration_same_task_distinguishes_correct_answer_from_reported_overrun(self):
        cases={'deepseek4b':'design_candidate_low','qwen38':'research_candidate','dasd4b':'official_direct'}
        usage={'prompt_tokens':3000,'completion_tokens':20,'total_tokens':3020,
               'prompt_tokens_details':{'cached_tokens':0},'completion_tokens_details':{'reasoning_tokens':10}}
        for model,candidate in cases.items():
            with self.subTest(model=model):
                results=[]
                for limit in (8,64):
                    code,report=self.invoke(model,candidate,usage=usage,extra=('--reasoning-tokens',str(limit),'--cache-prompt','off'))
                    results.append((code,report))
                    self.assertTrue(report['fixed_answer_check_pass'])
                    self.assertTrue(report['preflight_matches_generation'])
                    if limit == 8: self.assertNotEqual(code,0,report)
                    observed=report['optimization_observation']
                    self.assertEqual(observed['reasoning_budget']['requested_tokens'],limit)
                    self.assertEqual(observed['reasoning_budget']['reported_tokens'],10)
                    self.assertEqual(observed['reasoning_budget']['control_application_status'],'UNCONFIRMED')
                    self.assertFalse(observed['performance_adopted'])
                    self.assertEqual(observed['provider_decode_tokens_per_s'],500.0)
                    self.assertEqual(sum(p=='/v1/chat/completions' for p,_ in self.fixture.backend_requests),1)
                low,high=results
                self.assertEqual(low[1]['case_fixture_sha256'],high[1]['case_fixture_sha256'])
                self.assertNotEqual(low[0],0)
                self.assertEqual(low[1]['optimization_observation']['status'],'REPORTED_REASONING_OVERRUN')
                self.assertEqual(low[1]['optimization_observation']['reasoning_budget']['status'],'REPORTED_OVER_REQUESTED_BOUND')
                self.assertEqual(high[0],0)
                self.assertEqual(high[1]['optimization_observation']['status'],'CASE_OBSERVATION_COMPARABLE_NOT_ADOPTED')
                self.assertEqual(high[1]['optimization_observation']['reasoning_budget']['status'],'REPORTED_WITHIN_REQUESTED_BOUND_NOT_PROOF')

    def test_budget_calibration_missing_and_zero_reasoning_never_prove_control(self):
        for observed,expected in ((None,'NOT_OBSERVED'),(0,'REPORTED_ZERO_POSITIVE_REQUEST_NOT_EXERCISED')):
            with self.subTest(reported=observed):
                usage={'prompt_tokens':3000,'completion_tokens':20,'total_tokens':3020}
                if observed is not None:usage['completion_tokens_details']={'reasoning_tokens':observed}
                code,report=self.invoke('dasd4b','official_direct',usage=usage,extra=('--reasoning-tokens','64'))
                self.assertEqual(code,0,report)
                self.assertTrue(report['fixed_answer_check_pass'])
                assessment=report['optimization_observation']
                self.assertEqual(assessment['status'],'INCOMPLETE_REASONING_OBSERVATION')
                self.assertEqual(assessment['reasoning_budget']['status'],expected)
                self.assertEqual(assessment['reasoning_budget']['reported_tokens'],observed)
                self.assertEqual(assessment['reasoning_budget']['control_application_status'],'UNCONFIRMED')
                self.assertFalse(assessment['performance_adopted'])

    def test_calibration_does_not_invent_native_speed_or_promote_wrong_answer(self):
        code,report=self.invoke('qwen38','research_candidate',extra=('--reasoning-tokens','64'),omit_timings=True)
        self.assertEqual(code,0,report)
        self.assertTrue(report['fixed_answer_check_pass'])
        self.assertEqual(report['optimization_observation']['status'],'INCOMPLETE_SPEED_OBSERVATION')
        self.assertIsNone(report['optimization_observation']['provider_decode_tokens_per_s'])
        self.assertGreater(report['optimization_observation']['generation_wall_tokens_per_s'],0)
        code,report=self.invoke('deepseek4b','design_candidate_low',answer='40%',extra=('--reasoning-tokens','64'))
        self.assertNotEqual(code,0,report)
        self.assertFalse(report['fixed_answer_check_pass'])
        self.assertEqual(report['optimization_observation']['status'],'CASE_NOT_QUALIFIED')
        code,report=self.invoke('deepseek4b','design_candidate_low')
        self.assertEqual(code,0,report)
        self.assertEqual(report['optimization_observation']['status'],'CASE_OBSERVATION_COMPARABLE_NOT_ADOPTED')
        self.assertEqual(report['optimization_observation']['reasoning_budget']['status'],'NOT_REQUESTED')


class PersonalNativeThinkingControlTests(unittest.TestCase):
    """Request-body comparison only: deliberately stop at preflight, no model."""

    def preflight(self, model, candidate, extra=()):
        calls = []
        report = {}
        model_id, _ = PERSONAL_IDENTITIES[model]

        def emit(**fields):
            report.update(fields)

        def transport(base, path, **kwargs):
            calls.append((path, kwargs.get("body")))
            if path == "/v1/models":
                return 200, {}, {"data": [{"id": model_id}]}
            if path == "/internal/resources/status":
                return 503, {}, {}
            if path == "/v1/chat/completions/input_tokens":
                return 422, {}, {}
            self.fail("No generation or additional operation allowed in this request-body fixture")

        with patch.dict(os.environ, {"AI_CORE_API_KEY": "EXISTING_TEST_KEY_12345",
                                    "AI_CORE_PERSONAL_PROBE_AUTHORIZED": "1"}):
            code = probe.personal_main([model, "--personal-native", candidate, *extra],
                                       call_fn=transport, emit_fn=emit)
        return code, report, [body for path, body in calls if path == "/v1/chat/completions/input_tokens"], calls

    def test_deepseek_budget_pair_changes_only_requested_budget_when_thinking_is_fixed(self):
        base = ("--case", "fixed_percentage_chain_v1", "--max-tokens", "256",
                "--answer-reserve", "64", "--cache-prompt", "off", "--enable-thinking", "on")
        pair = []
        for budget in ((), ("--reasoning-tokens", "64")):
            code, report, bodies, _ = self.preflight("deepseek4b", "design_candidate_low", base + budget)
            self.assertNotEqual(code, 0)
            self.assertEqual(len(bodies), 1)
            self.assertEqual(report["generation_dispatch"], "NOT_ATTEMPTED")
            self.assertFalse(report["formal_acceptance_claimed"])
            self.assertEqual(bodies[0]["chat_template_kwargs"], {"enable_thinking": True})
            self.assertIs(bodies[0]["cache_prompt"], False)
            self.assertEqual(report["case_fixture_sha256"], "d5e470773c64b34e0c0c6fa2d49395e1b1938323791f28b1eb90ce72e2024d09")
            pair.append(dict(bodies[0]))
        self.assertNotIn("reasoning_budget_tokens", pair[0])
        self.assertEqual(pair[1].pop("reasoning_budget_tokens"), 64)
        self.assertEqual(pair[0], pair[1])

    def test_legacy_implicit_thinking_behavior_stays_unchanged(self):
        _, _, baseline, _ = self.preflight("deepseek4b", "design_candidate_low")
        _, _, bounded, _ = self.preflight("deepseek4b", "design_candidate_low", ("--reasoning-tokens", "64"))
        self.assertNotIn("chat_template_kwargs", baseline[0])
        self.assertEqual(bounded[0]["chat_template_kwargs"], {"enable_thinking": True})

    def test_conflicting_or_policy_invalid_thinking_control_never_contacts_gate(self):
        for model, candidate in (("dasd4b", "official_direct"), ("deepseek4b", "design_candidate_low")):
            with self.subTest(model=model):
                code, report, bodies, calls = self.preflight(
                    model, candidate, ("--reasoning-tokens", "64", "--enable-thinking", "off"))
                self.assertNotEqual(code, 0)
                self.assertEqual(report["result"], "INVALID_CANDIDATE")
                self.assertEqual(bodies, [])
                self.assertEqual(calls, [])
