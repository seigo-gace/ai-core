"""Actual HTTP common endpoint support receipt and rejection (fixture, not live model)."""
import json
import unittest
import test_personal_native_gate as fixtures

class InferenceSupportGateTests(unittest.TestCase):
    setUp = fixtures.NativeDirectApiTests.setUp
    tearDown = fixtures.NativeDirectApiTests.tearDown
    def configure(self, model, enabled=True):
        from runtime.personal_inference_profile import PERSONAL_IDENTITIES
        fixtures.NativeDirectApiTests.configure(self,model,enabled)
        self.coord.specs[model]['model_id'] = PERSONAL_IDENTITIES[model][0]

    def body(self, **kwargs):
        return fixtures.NativeDirectApiTests.body(self,model=self.coord.specs[self.model]['model_id'],**kwargs)
    call = fixtures.NativeDirectApiTests.call

    def support(self, mode='explicit', reserve=256):
        return {'schema':'gace.ai-core.inference-support/v1','purpose':'advisory',
                'budget_mode':mode,'answer_reserve_tokens':reserve}

    def test_inference_support_exact_wire_for_four_models(self):
        for model in ('mimo9b','deepseek4b','qwen38','dasd4b'):
            with self.subTest(model=model):
                self.configure(model)
                if model=='dasd4b':
                    self.coord.specs[model]['native_inference_defaults']={'temperature':1.0,'top_p':1.0,'enable_thinking':True}
                mode='auto' if model=='mimo9b' else 'explicit'
                body=self.body(ai_core_inference=self.support(mode), **({} if mode=='auto' else {'reasoning_budget_tokens':128}))
                status,_,raw=self.call('/v1/chat/completions/input_tokens',body)
                self.assertEqual(status,200,raw)
                planned=json.loads(raw)['ai_core_inference']
                status,headers,raw=self.call('/v1/chat/completions',dict(body,stream=True))
                self.assertEqual(status,200,raw)
                receipt=json.loads(headers['X-AI-Core-Inference-Support'])
                self.assertEqual(receipt,planned)
                self.assertEqual(receipt['input_tokens'],2000 if model=='dasd4b' else 3000)
                self.assertEqual(receipt['effective_max_tokens'],512)
                self.assertEqual(receipt['reasoning_budget_status'],'UNCONFIRMED')
                self.assertEqual(receipt['weight_identity_status'],'NOT_VERIFIED')
                self.assertEqual(receipt['reasoning_budget_tokens'],128)
                self.assertEqual(receipt['answer_reserve_tokens'],256)
                self.assertEqual(receipt['gate_model'],model)
                self.assertIn(b'[DONE]',raw)
                paths=[p for p,_ in self.fixture.backend_requests]
                self.assertEqual(paths,(['/v1/chat/completions/input_tokens','/apply-template','/tokenize']*2+['/v1/chat/completions']) if model=='dasd4b' else ['/v1/chat/completions/input_tokens','/v1/chat/completions/input_tokens','/v1/chat/completions'])
                for path,value in self.fixture.backend_requests:
                    self.assertNotIn('ai_core_inference',value)
                    if path!='/tokenize':
                        self.assertEqual(value['reasoning_budget_tokens'],128)
                self.assertEqual(self.coord.active[model],0)

    def test_bare_mimo_harness_rejects_contradictory_reasoning_intent_before_both_routes(self):
        self.configure('mimo9b')
        bad_cases=(
            ({'reasoning_budget':128},'NATIVE_DIRECT_REASONING_BUDGET_INVALID'),
            ({'reasoning_budget_tokens':128,'thinking_budget_tokens':128},'NATIVE_DIRECT_REASONING_BUDGET_INVALID'),
            ({'reasoning_budget_tokens':512},'NATIVE_DIRECT_REASONING_BUDGET_INVALID'),
            ({'reasoning_budget_tokens':-1},'NATIVE_DIRECT_REASONING_BUDGET_INVALID'),
            ({'reasoning_budget_tokens':True},'NATIVE_DIRECT_REASONING_BUDGET_INVALID'),
            ({'reasoning_budget_tokens':'128'},'NATIVE_DIRECT_REASONING_BUDGET_INVALID'),
            ({'reasoning_budget_tokens':128,'chat_template_kwargs':{'enable_thinking':False}},'PERSONAL_PROFILE_THINKING_CONFLICT'),
        )
        for route in ('/v1/chat/completions/input_tokens','/v1/chat/completions'):
            for fields,expected in bad_cases:
                with self.subTest(route=route,fields=fields):
                    self.fixture.backend_requests.clear()
                    status,_,raw=self.call(route,self.body(**fields),**{'X-AI-Core-Client':'mimo-harness'})
                    self.assertEqual(status,422,raw)
                    self.assertEqual(json.loads(raw)['error']['code'],expected)
                    self.assertEqual(self.fixture.backend_requests,[])
                    self.assertEqual(self.coord.active['mimo9b'],0)

    def test_bare_mimo_harness_valid_owned_budget_still_needs_no_new_reserve_header(self):
        for enabled in (False,True):
            for fields in ({'reasoning_budget_tokens':128,'chat_template_kwargs':{'enable_thinking':True}},
                           {'thinking_budget_tokens':128},
                           {'reasoning_budget_tokens':0,'chat_template_kwargs':{'enable_thinking':False}},{}):
                with self.subTest(enabled=enabled,fields=fields):
                    self.configure('mimo9b',enabled)
                    body=self.body(**fields)
                    for route in ('/v1/chat/completions/input_tokens','/v1/chat/completions'):
                        status,_,raw=self.call(route,body,**{'X-AI-Core-Client':'mimo-harness'})
                        self.assertEqual(status,200,raw)
                    self.assertEqual([p for p,_ in self.fixture.backend_requests],['/v1/chat/completions/input_tokens','/v1/chat/completions/input_tokens','/v1/chat/completions'])
                    self.assertTrue(all(payload==body for _,payload in self.fixture.backend_requests))
                    self.assertEqual(self.coord.active['mimo9b'],0)

    def test_debug_ai_native_direct_retains_required_reserve_and_explicit_conflict_rejection(self):
        self.configure('deepseek4b')
        for route in ('/v1/chat/completions/input_tokens','/v1/chat/completions'):
            for fields,headers,expected in (({'reasoning_budget_tokens':128},{},'NATIVE_DIRECT_ANSWER_RESERVE_INVALID'),
                    ({'reasoning_budget_tokens':128,'chat_template_kwargs':{'enable_thinking':False}},
                     {'X-AI-Core-Answer-Reserve-Tokens':'256'},'PERSONAL_PROFILE_THINKING_CONFLICT')):
                with self.subTest(route=route,fields=fields):
                    self.fixture.backend_requests.clear()
                    status,_,raw=self.call(route,self.body(**fields),**headers)
                    self.assertEqual(status,422,raw)
                    self.assertEqual(json.loads(raw)['error']['code'],expected)
                    self.assertEqual(self.fixture.backend_requests,[])
            status,_,raw=self.call(route,self.body(reasoning_budget_tokens=128),**{'X-AI-Core-Answer-Reserve-Tokens':'256'})
            self.assertEqual(status,200,raw)

    def test_inference_support_rejects_unknown_disabled_and_untrusted(self):
        for model,enabled,headers,status in [('mimo9b',False,{},403),('qwen38',True,{'X-AI-Core-Client':'other'},403),('dasd4b',True,{'Authorization':'Bearer wrong'},401)]:
            self.configure(model,enabled)
            code,_,_=self.call('/v1/chat/completions',self.body(ai_core_inference=self.support(),reasoning_budget_tokens=128),**headers)
            self.assertEqual(code,status)
            self.assertEqual(self.fixture.backend_requests,[])
        self.configure('mimo9b')
        cases=[(self.body(ai_core_inference=dict(self.support('auto'),extra=True)),{}),
               (self.body(ai_core_inference=self.support('auto'),reasoning_budget_tokens=128),{}),
               (self.body(ai_core_inference=self.support(),reasoning_budget_tokens=400),{}),
               (self.body(ai_core_inference=self.support(),reasoning_budget_tokens=128),{'X-AI-Core-Answer-Reserve-Tokens':'255'}),
               (self.body(ai_core_inference=self.support('auto'),chat_template_kwargs={'enable_thinking':False}),{})]
        for body,headers in cases:
            code,_,raw=self.call('/v1/chat/completions',body,**headers)
            self.assertEqual(code,422,raw)
        self.assertEqual(self.fixture.backend_requests,[])

    def test_inference_support_context_shortfall_has_no_dispatch(self):
        self.configure('mimo9b')
        body=self.body(max_tokens=8192,ai_core_inference=self.support('auto'))
        code,_,raw=self.call('/v1/chat/completions',body)
        self.assertEqual(code,422,raw)
        self.assertEqual(json.loads(raw)['error']['code'],'LOCAL_CHAT_CONTEXT_INSUFFICIENT')
        self.assertEqual([p for p,_ in self.fixture.backend_requests],['/v1/chat/completions/input_tokens'])
        self.assertEqual(self.coord.active['mimo9b'],0)

    def test_inference_support_nonstream_and_budget_intent_not_applied(self):
        self.configure('deepseek4b')
        status,headers,raw=self.call('/v1/chat/completions',self.body(ai_core_inference=self.support()))
        self.assertEqual(status,200,raw)
        receipt=json.loads(headers['X-AI-Core-Inference-Support'])
        self.assertIsNone(receipt['reasoning_budget_tokens'])
        self.assertEqual(receipt['reasoning_budget_status'],'NOT_REQUESTED')
        self.assertNotIn('ai_core_inference',self.fixture.backend_requests[-1][1])
        self.assertNotIn('reasoning_budget_tokens',self.fixture.backend_requests[-1][1])
        self.configure('qwen38')
        status,headers,raw=self.call('/v1/chat/completions',self.body(ai_core_inference=self.support(),thinking_budget_tokens=128))
        self.assertEqual(status,200,raw)
        receipt=json.loads(headers['X-AI-Core-Inference-Support'])
        self.assertEqual(receipt['reasoning_budget_status'],'UNCONFIRMED')
        self.assertEqual(self.fixture.backend_requests[-1][1]['reasoning_budget_tokens'],128)
        self.assertNotIn('thinking_budget_tokens',self.fixture.backend_requests[-1][1])

    def test_auto_difficulty_and_answer_floor(self):
        self.configure('mimo9b')
        small=self.body(max_tokens=1024,ai_core_inference=self.support('auto',64))
        status,headers,raw=self.call('/v1/chat/completions',small)
        self.assertEqual(status,200,raw)
        low=json.loads(headers['X-AI-Core-Inference-Support'])
        high_body=dict(small,messages=[{'role':'user','content':'Take the last letters of each word in "a test of several words" and concatenate.'}])
        status,headers,raw=self.call('/v1/chat/completions',high_body)
        self.assertEqual(status,200,raw)
        high=json.loads(headers['X-AI-Core-Inference-Support'])
        self.assertGreater(high['answer_reserve_tokens'],64)
        self.assertGreater(high['reasoning_budget_tokens'],low['reasoning_budget_tokens'])
        self.assertLessEqual(high['answer_reserve_tokens']+high['reasoning_budget_tokens'],high['effective_max_tokens'])
        self.assertEqual(high['reasoning_budget_status'],'UNCONFIRMED')

    def test_auto_long_question_native_capacity_no_semantic_claim(self):
        self.configure('mimo9b')
        body=self.body(ai_core_inference=self.support('auto'),messages=[{'role':'user','content':'X'*32769}])
        status,headers,raw=self.call('/v1/chat/completions',body)
        self.assertEqual(status,200,raw)
        receipt=json.loads(headers['X-AI-Core-Inference-Support'])
        self.assertEqual(receipt['analysis_status'],'NOT_EVALUATED_INPUT_LIMIT')
        self.assertEqual(receipt['budget_selection_reason'],'conservative_full_caller_ceiling_input_limit')
        self.assertIsNone(receipt['difficulty_tier'])
        self.assertIs(receipt['semantic_verified'],False)
        self.assertEqual(receipt['reasoning_budget_tokens'],256)
        self.assertEqual(receipt['answer_reserve_tokens'],256)
        self.assertEqual(self.fixture.backend_requests[-1][1]['messages'],body['messages'])
        self.assertEqual(sum(p=='/v1/chat/completions' for p,_ in self.fixture.backend_requests),1)
        self.fixture.backend_requests.clear()
        status,_,raw=self.call('/v1/chat/completions',dict(body,max_tokens=8192))
        self.assertEqual(status,422,raw)
        self.assertEqual(json.loads(raw)['error']['code'],'LOCAL_CHAT_CONTEXT_INSUFFICIENT')
        self.assertEqual(sum(p=='/v1/chat/completions' for p,_ in self.fixture.backend_requests),0)

    def test_auto_exposes_bounded_analysis_metadata_not_semantic_success(self):
        self.configure('mimo9b')
        body=self.body(max_tokens=1024,ai_core_inference=self.support('auto'),messages=[{'role':'user','content':'Return exactly two lines. Do not use markdown.'}])
        status,headers,raw=self.call('/v1/chat/completions',body)
        self.assertEqual(status,200,raw)
        receipt=json.loads(headers['X-AI-Core-Inference-Support'])
        self.assertEqual(receipt['analysis_status'],'ANALYZED')
        self.assertIsInstance(receipt['constraint_count'],int)
        self.assertIs(receipt['semantic_verified'],False)
        self.assertNotIn('Return exactly',json.dumps(receipt))

    def test_profile_settings_and_dasd_thinking_conflict(self):
        self.configure('dasd4b')
        body=self.body(ai_core_inference=self.support(),reasoning_budget_tokens=128,temperature=1.0,top_p=1.0,
            chat_template_kwargs={'enable_thinking':True})
        status,headers,raw=self.call('/v1/chat/completions',body)
        self.assertEqual(status,200,raw)
        receipt=json.loads(headers['X-AI-Core-Inference-Support'])
        self.assertEqual(receipt['profile_id'],'personal/dasd4b/official-native-request/v1')
        self.assertIs(receipt['thinking_requested'],True)
        self.assertEqual(receipt['sampling_requested']['temperature'],1.0)
        self.assertEqual(receipt['settings_application_status'],'UNCONFIRMED')
        self.fixture.backend_requests.clear()
        for patch in ({'chat_template_kwargs':{'enable_thinking':False}},{'temperature':10**500}):
            status,_,raw=self.call('/v1/chat/completions',dict(body,**patch))
            self.assertEqual(status,422,raw)
        self.assertEqual(self.fixture.backend_requests,[])

    def test_inference_support_requires_formal_configured_model_id_only_for_opt_in(self):
        self.configure('mimo9b')
        self.coord.specs['mimo9b']['model_id']='/models/wrong.gguf'
        body=self.body(ai_core_inference=self.support('auto'))
        status,_,raw=self.call('/v1/chat/completions',body)
        self.assertEqual(status,422,raw)
        self.assertEqual(json.loads(raw)['error']['code'],'PERSONAL_PROFILE_ROUTE_MISMATCH')
        self.assertEqual(self.fixture.backend_requests,[])
        body.pop('ai_core_inference')
        status,_,raw=self.call('/v1/chat/completions',body)
        self.assertEqual(status,200,raw)

    def test_nonstream_actual_response_audit_and_stream_unknown_no_extra_calls(self):
        self.configure('mimo9b')
        body=self.body(ai_core_inference=self.support('auto'),messages=[{'role':'user','content':'Return exactly two lines. Do not use markdown.'}])
        status,headers,raw=self.call('/v1/chat/completions',body)
        self.assertEqual(status,200,raw)
        audit=json.loads(headers['X-AI-Core-Inference-Audit'])
        self.assertEqual(audit['analysis_status'],'ANALYZED')
        self.assertIn(audit['audit_status'],('CANDIDATE_ISSUES','NO_CANDIDATE_ISSUES_NOT_VERIFIED'))
        self.assertIs(audit['semantic_verified'],False)
        self.assertIs(audit['formal_acceptance_claimed'],False)
        self.assertIs(audit['independent_review_performed'],False)
        self.assertEqual(audit['cove_dispatch_status'],'NOT_EXECUTED')
        self.assertNotIn('Return exactly',json.dumps(audit))
        self.assertEqual([p for p,_ in self.fixture.backend_requests],['/v1/chat/completions/input_tokens','/apply-template','/tokenize','/v1/chat/completions'])
        self.fixture.backend_requests.clear()
        status,headers,raw=self.call('/v1/chat/completions',dict(body,stream=True))
        self.assertEqual(status,200,raw)
        audit=json.loads(headers['X-AI-Core-Inference-Audit'])
        self.assertEqual(audit['audit_status'],'NOT_EVALUATED_STREAM')
        self.assertIn(b'[DONE]',raw)
        self.assertEqual([p for p,_ in self.fixture.backend_requests],['/v1/chat/completions/input_tokens','/apply-template','/tokenize','/v1/chat/completions'])

    def test_incomplete_output_audit_does_not_evaluate_and_usage_margin_enforced(self):
        # Use actual HTTP fixture backend; alternate provider evidence while
        # leaving preflight count intact and preserving legacy paths.
        self.configure('mimo9b')
        from http.server import BaseHTTPRequestHandler
        observed=self.fixture.backend_requests
        class Backend(BaseHTTPRequestHandler):
            prompt_tokens=3000
            def log_message(self,*_): pass
            def do_GET(self):
                self.send_response(200); self.end_headers()
                self.wfile.write(b'{"default_generation_settings":{"n_ctx":8192},"total_slots":1}')
            def do_POST(self):
                data=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                observed.append((self.path,data))
                out={'input_tokens':3000} if self.path=='/v1/chat/completions/input_tokens' else {'choices':[{'message':{'content':'Yes.'},'finish_reason':'length'}],'usage':{'prompt_tokens':type(self).prompt_tokens,'completion_tokens':20}}
                if data.get('stream') and self.path=='/v1/chat/completions':
                    raw=('data: '+json.dumps(out)+'\n\ndata: [DONE]\n\n').encode(); content_type='text/event-stream'
                else:
                    raw=json.dumps(out).encode(); content_type='application/json'
                self.send_response(200); self.send_header('Content-Type',content_type); self.send_header('Content-Length',str(len(raw))); self.end_headers(); self.wfile.write(raw)
        self.fixture.backend.RequestHandlerClass=Backend
        body=self.body(ai_core_inference=self.support('auto'))
        status,headers,raw=self.call('/v1/chat/completions',body)
        self.assertEqual(status,200,raw)
        audit=json.loads(headers['X-AI-Core-Inference-Audit'])
        self.assertEqual(audit['audit_status'],'NOT_EVALUATED_OUTPUT_INCOMPLETE')
        self.assertIs(audit['semantic_verified'],False)
        Backend.prompt_tokens=7680
        status,_,raw=self.call('/v1/chat/completions',body)
        self.assertEqual(status,502,raw)
        self.assertEqual(json.loads(raw)['error']['code'],'LOCAL_CHAT_TOKEN_USAGE_MISMATCH')
        status,_,raw=self.call('/v1/chat/completions',dict(body,stream=True))
        self.assertEqual(status,200,raw)
        self.assertIn(b'LOCAL_CHAT_TOKEN_USAGE_MISMATCH',raw)
        self.assertNotIn(b'[DONE]',raw)

    def test_owner_native_defaults_validation_and_opt_in_wire_only(self):
        import tempfile
        from pathlib import Path
        import yaml
        from runtime.model_gate import load_policy,model_specs_from_compose
        from runtime.personal_inference_profile import PERSONAL_IDENTITIES
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder); p=root/'policy.yaml'
            model='mimo9b'; mid,port=PERSONAL_IDENTITIES[model]
            item={'warm':False,'gate_port':port,'native_direct_api':True,'native_inference_defaults':{'temperature':0.4,'top_p':0.9,'enable_thinking':False}}
            policy={'schema':'ai-core/model-policy/v1','models':{model:item},'max_active':1,'max_resident':1,'idle_seconds':120}
            p.write_text(yaml.safe_dump(policy))
            compose={'services':{model:{'command':['-m',mid,'--cache-ram','1024'],'ports':['127.0.0.1:19001:8080'],'mem_limit':'9g','cpus':3}}}
            (root/'compose.yaml').write_text(yaml.safe_dump(compose))
            spec=model_specs_from_compose(root/'compose.yaml',load_policy(p))[model]
            self.assertEqual(spec['native_inference_defaults'],item['native_inference_defaults'])
            for invalid in ({'unknown':True},{'temperature':False},{'top_p':4}):
                item['native_inference_defaults']=invalid; p.write_text(yaml.safe_dump(policy))
                with self.assertRaisesRegex(ValueError,'INVALID_NATIVE_INFERENCE_DEFAULTS'):
                    load_policy(p)
        self.configure('mimo9b')
        self.coord.specs['mimo9b']['native_inference_defaults']={'temperature':0.4,'top_p':0.9,'enable_thinking':False}
        body=self.body(ai_core_inference=self.support('auto'),temperature=0.5)
        status,headers,raw=self.call('/v1/chat/completions',body)
        self.assertEqual(status,200,raw)
        receipt=json.loads(headers['X-AI-Core-Inference-Support'])
        self.assertEqual(receipt['settings_source']['temperature'],'CALLER')
        self.assertEqual(receipt['settings_source']['top_p'],'OWNER_DEFAULT')
        self.assertEqual(receipt['settings_source']['enable_thinking'],'AUTO_PLAN')
        self.assertEqual(receipt['sampling_requested']['temperature'],0.5)
        self.assertEqual(receipt['sampling_requested']['top_p'],0.9)
        self.assertIs(receipt['thinking_requested'],True)
        self.assertEqual(receipt['settings_application_status'],'UNCONFIRMED')
        self.assertEqual(self.fixture.backend_requests[-1][1]['top_p'],0.9)
        legacy=self.body()
        status,_,raw=self.call('/v1/chat/completions',legacy)
        self.assertEqual(status,200,raw)
        self.assertNotIn('top_p',self.fixture.backend_requests[-1][1])

    def test_dasd_native_ceiling_owner_budget_matches_previous_wire(self):
        self.configure('dasd4b')
        self.coord.specs['dasd4b']['native_inference_defaults']={'temperature':1.0,'top_p':1.0,'enable_thinking':True}
        body=self.body(max_tokens=4096,ai_core_inference=self.support('native_ceiling',768))
        old=dict(body,ai_core_inference=self.support('explicit',768),reasoning_budget_tokens=3328)
        status,headers,raw=self.call('/v1/chat/completions',dict(old,stream=True))
        self.assertEqual(status,200,raw)
        original=[(p,v) for p,v in self.fixture.backend_requests]
        self.fixture.backend_requests.clear()
        status,_,raw=self.call('/v1/chat/completions/input_tokens',body)
        self.assertEqual(status,200,raw)
        planned=json.loads(raw)['ai_core_inference']
        status,headers,raw=self.call('/v1/chat/completions',dict(body,stream=True))
        self.assertEqual(status,200,raw)
        actual=json.loads(headers['X-AI-Core-Inference-Support'])
        self.assertEqual(actual,planned)
        self.assertEqual(actual['reasoning_budget_tokens'],3328)
        self.assertEqual(actual['answer_reserve_tokens'],768)
        self.assertEqual(actual['budget_mode'],'native_ceiling')
        self.assertEqual(actual['reasoning_budget_status'],'UNCONFIRMED')
        self.assertEqual(actual['settings_application_status'],'UNCONFIRMED')
        self.assertEqual(self.fixture.backend_requests[-len(original):],original)
        self.assertEqual(self.coord.active['dasd4b'],0)
        self.fixture.backend_requests.clear()
        for bad in (dict(body,reasoning_budget_tokens=3328),dict(body,thinking_budget_tokens=3328),
                    dict(body,ai_core_inference=self.support('native_ceiling',256)),
                    dict(body,max_tokens=768),dict(body,ai_core_inference=dict(self.support('native_ceiling',768),purpose='qualification')),
                    dict(body,tools=[{"type":"function","function":{"name":"not_allowed"}}]),
                    dict(body,chat_template_kwargs={"enable_thinking":False})):
            status,_,raw=self.call('/v1/chat/completions',bad)
            self.assertEqual(status,422,raw)
            self.assertEqual(self.fixture.backend_requests,[])
        self.configure('mimo9b')
        status,_,raw=self.call('/v1/chat/completions',self.body(max_tokens=4096,ai_core_inference=self.support('native_ceiling',768)))
        self.assertEqual(status,422,raw)
        self.assertEqual(self.fixture.backend_requests,[])

    def test_dasd_requires_official_native_selected_settings(self):
        self.configure('dasd4b')
        body=self.body(ai_core_inference=self.support(),reasoning_budget_tokens=128)
        status,_,raw=self.call('/v1/chat/completions',body)
        self.assertEqual(status,422,raw)
        self.assertEqual(json.loads(raw)['error']['code'],'PERSONAL_PROFILE_DASD_OFFICIAL_SETTINGS_REQUIRED')
        self.assertEqual(self.fixture.backend_requests,[])
        self.coord.specs['dasd4b']['native_inference_defaults']={'temperature':1.0,'top_p':1.0,'enable_thinking':True}
        status,headers,raw=self.call('/v1/chat/completions',body)
        self.assertEqual(status,200,raw)
        receipt=json.loads(headers['X-AI-Core-Inference-Support'])
        self.assertEqual(receipt['settings_source']['temperature'],'OWNER_DEFAULT')
        self.assertEqual(receipt['settings_source']['enable_thinking'],'OWNER_DEFAULT')
        self.assertEqual(receipt['profile_id'],'personal/dasd4b/official-native-request/v1')
        self.fixture.backend_requests.clear()
        status,_,raw=self.call('/v1/chat/completions',dict(body,temperature=0))
        self.assertEqual(status,422,raw)
        self.assertEqual(self.fixture.backend_requests,[])

    def test_dasd_native_prefix_preserves_system_and_original_message(self):
        self.configure('dasd4b')
        self.coord.specs['dasd4b']['native_inference_defaults']={'temperature':1.0,'top_p':1.0,'enable_thinking':True}
        original='  Original system requirement.\n'
        body=self.body(ai_core_inference=self.support(),reasoning_budget_tokens=128,
            messages=[{'role':'system','content':original},{'role':'user','content':'native-count'}])
        for route in ('/v1/chat/completions/input_tokens','/v1/chat/completions'):
            code,_,raw=self.call(route,body)
            self.assertEqual(code,200,raw)
        for path,value in self.fixture.backend_requests:
            if path!='/tokenize':
                self.assertEqual(value['messages'][0]['content'],'You are a helpful assistant.\n'+original)
                self.assertEqual(value['messages'][1],body['messages'][1])
        self.fixture.backend_requests.clear()
        body['messages'][0]['content']='You are a helpful assistant.\n'+original
        code,_,raw=self.call('/v1/chat/completions',body)
        self.assertEqual(code,200,raw)
        self.assertEqual(self.fixture.backend_requests[-1][1]['messages'][0]['content'],body['messages'][0]['content'])
