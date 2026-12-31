"""Actual local Gate wire fixture; no physical llama.cpp invocation."""
import json
import unittest

import test_inference_support_gate as fixture


class NativeCapacityControlTests(unittest.TestCase):
    setUp=fixture.InferenceSupportGateTests.setUp
    tearDown=fixture.InferenceSupportGateTests.tearDown
    configure=fixture.InferenceSupportGateTests.configure
    body=fixture.InferenceSupportGateTests.body
    support=fixture.InferenceSupportGateTests.support
    call=fixture.InferenceSupportGateTests.call

    def configured_support(self,model):
        self.configure(model)
        if model=='dasd4b':self.coord.specs[model]['native_inference_defaults']={'temperature':1.0,'top_p':1.0,'enable_thinking':True}
        return self.body(ai_core_inference=self.support('auto' if model=='mimo9b' else 'explicit'),
            **({} if model=='mimo9b' else {'reasoning_budget_tokens':128}))

    def assert_blocked_before_backend(self,body,code,**headers):
        for route in ('/v1/chat/completions/input_tokens','/v1/chat/completions'):
            self.fixture.backend_requests.clear()
            status,_,raw=self.call(route,body,**headers)
            self.assertEqual(status,422, (route,raw,self.fixture.backend_requests))
            self.assertEqual(json.loads(raw)['error']['code'],code)
            self.assertEqual(self.fixture.backend_requests,[])
            self.assertEqual(self.coord.active[self.model],0)

    def test_four_models_reject_unbound_output_cap_aliases_and_multiplicity(self):
        for model in ('mimo9b','deepseek4b','qwen38','dasd4b'):
            base=self.configured_support(model)
            for key,value,code in [('n_predict',-1,'NATIVE_DIRECT_OUTPUT_BUDGET_ALIAS_FORBIDDEN'),
                ('max_completion_tokens',4096,'NATIVE_DIRECT_OUTPUT_BUDGET_ALIAS_FORBIDDEN'),
                ('n_cmpl',2,'NATIVE_DIRECT_COMPLETION_COUNT_INVALID'),
                ('n',2,'NATIVE_DIRECT_COMPLETION_COUNT_INVALID'),
                ('n',True,'NATIVE_DIRECT_COMPLETION_COUNT_INVALID')]:
                with self.subTest(model=model,key=key,value=value):
                    self.assert_blocked_before_backend(dict(base,**{key:value}),code)

    def test_context_slot_weight_and_derived_reasoning_tags_remain_owner_bound(self):
        base=self.configured_support('mimo9b')
        cases=[('id_slot',0,'NATIVE_DIRECT_CONTEXT_OVERRIDE_NOT_AUTHORIZED'),
               ('slot_id',0,'NATIVE_DIRECT_CONTEXT_OVERRIDE_NOT_AUTHORIZED'),
               ('n_keep',0,'NATIVE_DIRECT_CONTEXT_OVERRIDE_NOT_AUTHORIZED'),
               ('n_discard',0,'NATIVE_DIRECT_CONTEXT_OVERRIDE_NOT_AUTHORIZED'),
               ('n_cache_reuse',32,'NATIVE_DIRECT_CONTEXT_OVERRIDE_NOT_AUTHORIZED'),
               ('lora',[],'ADAPTER_OVERRIDE_NOT_AUTHORIZED'),
               ('reasoning_budget_start_tag','unbound','NATIVE_DIRECT_REASONING_TAG_OVERRIDE_FORBIDDEN'),
               ('reasoning_budget_end_tag','unbound','NATIVE_DIRECT_REASONING_TAG_OVERRIDE_FORBIDDEN'),
               ('reasoning_budget_end_tags',['unbound'],'NATIVE_DIRECT_REASONING_TAG_OVERRIDE_FORBIDDEN')]
        for key,value,code in cases:
            with self.subTest(key=key):self.assert_blocked_before_backend(dict(base,**{key:value}),code)

    def test_forced_reasoning_message_cannot_consume_reserved_answer_budget(self):
        # Actual installed llama.cpp bd4f514db tokenizes this string and emits
        # its token sequence *after* exhausting the reasoning ceiling. Native
        # common-support and bare routes must reject it before any backend I/O.
        # The backend is an existing local HTTP fixture; no physical inference.
        message='forced extra token ' * 512
        for model in ('mimo9b','deepseek4b','qwen38','dasd4b'):
            base=self.configured_support(model)
            if model=='deepseek4b':base['ai_core_inference']={**base['ai_core_inference'],'purpose':'command'}
            for value in (message,None,False,[]):
                with self.subTest(model=model,mode='common',value_type=type(value).__name__):
                    self.assert_blocked_before_backend(dict(base,reasoning_budget_message=value),
                        'NATIVE_DIRECT_REASONING_MESSAGE_OVERRIDE_FORBIDDEN')
            bare=self.body(max_tokens=512,reasoning_budget_tokens=128,reasoning_budget_message=message)
            hdr={'X-AI-Core-Client':'mimo-harness'} if model=='mimo9b' else {'X-AI-Core-Answer-Reserve-Tokens':'256'}
            with self.subTest(model=model,mode='bare'):
                self.assert_blocked_before_backend(bare,'NATIVE_DIRECT_REASONING_MESSAGE_OVERRIDE_FORBIDDEN',**hdr)
            # Empty means no caller-injected tokens. Existing explicit/native
            # thinking and reserve agreement remain unchanged.
            valid=dict(base,reasoning_budget_message='')
            self.fixture.backend_requests.clear()
            status,_,raw=self.call('/v1/chat/completions/input_tokens',valid)
            self.assertEqual(status,200,raw)
            self.assertEqual(json.loads(raw)['ai_core_inference']['answer_reserve_tokens'],256)
            status,headers,raw=self.call('/v1/chat/completions',valid)
            self.assertEqual(status,200,raw)
            self.assertEqual(json.loads(headers['X-AI-Core-Inference-Support'])['answer_reserve_tokens'],256)
            self.assertEqual(sum(p=='/v1/chat/completions' for p,_ in self.fixture.backend_requests),1)
            self.assertEqual(self.fixture.backend_requests[-1][1]['reasoning_budget_message'],'')
            self.assertEqual(self.coord.active[model],0)

    def test_clean_preflight_cannot_authorize_different_native_bound_at_generation(self):
        for model in ('mimo9b','deepseek4b','qwen38','dasd4b'):
            with self.subTest(model=model):
                body=self.configured_support(model)
                status,_,raw=self.call('/v1/chat/completions/input_tokens',body)
                self.assertEqual(status,200,raw)
                self.assertEqual(json.loads(raw)['ai_core_inference']['effective_max_tokens'],512)
                self.fixture.backend_requests.clear()
                status,_,raw=self.call('/v1/chat/completions',dict(body,n_predict=-1))
                self.assertEqual(status,422,(raw,self.fixture.backend_requests))
                self.assertEqual(json.loads(raw)['error']['code'],'NATIVE_DIRECT_OUTPUT_BUDGET_ALIAS_FORBIDDEN')
                self.assertEqual(self.fixture.backend_requests,[])
                self.assertEqual(self.coord.orphaned,set()) # no actual dispatch to quarantine

    def test_existing_unwrapped_native_and_mimo_harness_cannot_bypass_canonical_cap(self):
        for model,client in [('qwen38','debug-ai'),('deepseek4b','debug-ai'),('dasd4b','debug-ai'),('mimo9b','mimo-harness')]:
            with self.subTest(model=model):
                self.configure(model)
                body=self.body(n_predict=-1,**({'reasoning_budget_tokens':128} if model=='dasd4b' else {}))
                headers={'X-AI-Core-Client':client}
                if model=='dasd4b':headers['X-AI-Core-Answer-Reserve-Tokens']='256'
                self.assert_blocked_before_backend(body,'NATIVE_DIRECT_OUTPUT_BUDGET_ALIAS_FORBIDDEN',**headers)

    def test_legitimate_common_native_tool_and_profile_body_is_preserved(self):
        for model in ('mimo9b','deepseek4b','qwen38','dasd4b'):
            with self.subTest(model=model):
                base=self.configured_support(model)
                schema={'type':'json_object','schema':{'type':'object','properties':{'ok':{'type':'boolean'}}}}
                body=dict(base,n=1,cache_prompt=False,response_format=schema,temperature=1.0 if model=='dasd4b' else 0.4,
                    chat_template_kwargs={'enable_thinking':True})
                if model!='dasd4b':
                    body.update(tools=[{'type':'function','function':{'name':'source_read','parameters':{'type':'object','properties':{'path':{'type':'string'}}}}}],tool_choice='auto')
                status,_,raw=self.call('/v1/chat/completions/input_tokens',body)
                self.assertEqual(status,200,raw);planned=json.loads(raw)['ai_core_inference']
                status,headers,raw=self.call('/v1/chat/completions',body)
                self.assertEqual(status,200,raw)
                self.assertEqual(json.loads(headers['X-AI-Core-Inference-Support']),planned)
                backend=self.fixture.backend_requests[-1][1]
                self.assertEqual(backend['max_tokens'],body['max_tokens']);self.assertEqual(backend['n'],1)
                self.assertEqual(backend['cache_prompt'],False);self.assertEqual(backend['response_format'],schema)
                self.assertEqual(backend['temperature'],body['temperature'])
                if model!='dasd4b':self.assertEqual(backend['tools'],body['tools']);self.assertEqual(backend['tool_choice'],'auto')
                self.assertEqual(sum(p=='/v1/chat/completions' for p,_ in self.fixture.backend_requests),1)

    def test_existing_reasoning_alias_and_legacy_mimo_harness_request_remain_usable(self):
        self.configure('qwen38')
        body=self.body(ai_core_inference=self.support(),thinking_budget_tokens=128,max_tokens=512,n=1)
        status,headers,raw=self.call('/v1/chat/completions',body)
        self.assertEqual(status,200,raw)
        receipt=json.loads(headers['X-AI-Core-Inference-Support']);self.assertEqual(receipt['reasoning_budget_tokens'],128)
        self.assertNotIn('thinking_budget_tokens',self.fixture.backend_requests[-1][1])
        self.configure('mimo9b');body=self.body(max_tokens=512,n=1,cache_prompt=True,reasoning_budget_tokens=128,reasoning_format='deepseek',reasoning_effort='medium')
        for route in ('/v1/chat/completions/input_tokens','/v1/chat/completions'):
            status,_,raw=self.call(route,body,**{'X-AI-Core-Client':'mimo-harness'})
            self.assertEqual(status,200,raw)
        self.assertEqual(self.fixture.backend_requests[-1][1],body)
