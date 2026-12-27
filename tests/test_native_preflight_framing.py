"""Native capacity counts require complete, unambiguous backend HTTP framing."""
import json
import unittest
from http.server import BaseHTTPRequestHandler

import test_inference_support_gate as fixture


class NativePreflightFramingTests(unittest.TestCase):
    setUp=fixture.InferenceSupportGateTests.setUp
    tearDown=fixture.InferenceSupportGateTests.tearDown
    configure=fixture.InferenceSupportGateTests.configure
    body=fixture.InferenceSupportGateTests.body
    support=fixture.InferenceSupportGateTests.support
    call=fixture.InferenceSupportGateTests.call

    def configure_model(self,model):
        self.configure(model)
        if model=='dasd4b':
            self.coord.specs[model]['native_inference_defaults']={'temperature':1.0,'top_p':1.0,'enable_thinking':True}

    def provider(self,*,fault_path=None,fault='short',fallback=False):
        observed=self.fixture.backend_requests
        class Backend(BaseHTTPRequestHandler):
            def log_message(self,*_):pass
            def do_GET(self):self.reply(None)
            def do_POST(self):
                payload=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                observed.append((self.path,payload))
                self.reply(payload)
            def reply(self,payload):
                status=200
                if self.path=='/props':
                    value={'default_generation_settings':{'n_ctx':8192},'total_slots':True if self.path==fault_path and fault=='bool_slots' else 1}
                elif self.path=='/v1/chat/completions/input_tokens':
                    if fallback:status=404;value={'error':'missing'}
                    else:value={'input_tokens':3000}
                elif self.path=='/apply-template':value={'prompt':'visible source'}
                elif self.path=='/tokenize':value={'tokens':[1,2,3]}
                elif self.path=='/v1/chat/completions':
                    value={'choices':[{'message':{'content':'ok'},'finish_reason':'stop'}],'usage':{'prompt_tokens':3 if fallback else 3000,'completion_tokens':1}}
                else:raise AssertionError(self.path)
                if self.path==fault_path and fault=='mixed_error':
                    value['error']={'code':'BACKEND_FIXTURE_ERROR'}
                elif self.path==fault_path and fault=='null_error':
                    value['error']=None
                raw=json.dumps(value).encode()
                if self.path==fault_path and fault=='duplicate_json':
                    raw={'/props':b'{"default_generation_settings":{"n_ctx":1,"n_ctx":8192},"total_slots":1}',
                         '/v1/chat/completions/input_tokens':b'{"input_tokens":99999,"input_tokens":3000}',
                         '/apply-template':b'{"prompt":"","prompt":"visible source"}',
                         '/tokenize':b'{"tokens":[],"tokens":[1,2,3]}'}[self.path]
                if self.path==fault_path and fault=='nonfinite_json':
                    raw=raw[:-1]+b',"unexpected_metric":NaN}'
                self.send_response(status);self.send_header('Content-Type','application/json')
                if self.path==fault_path and fault=='short':self.send_header('Content-Length',str(len(raw)+8))
                elif self.path==fault_path and fault=='bad_length':self.send_header('Content-Length','invalid')
                elif self.path==fault_path and fault=='duplicate':
                    self.send_header('Content-Length',str(len(raw)));self.send_header('Content-Length',str(len(raw)+8))
                elif self.path==fault_path and fault=='chunked':
                    self.send_header('Transfer-Encoding','chunked');raw=('%x\r\n'%len(raw)).encode()+raw+b'\r\n0\r\n\r\n'
                elif self.path==fault_path and fault=='close':pass
                else:self.send_header('Content-Length',str(len(raw)))
                self.end_headers();self.wfile.write(raw)
        self.fixture.backend.RequestHandlerClass=Backend

    def request(self,path):
        return self.call(path,self.body(ai_core_inference=self.support(),reasoning_budget_tokens=128))

    def assert_blocked(self,path,expected='LOCAL_CHAT_TOKEN_BUDGET_INVALID'):
        status,_,raw=self.request(path)
        self.assertEqual(status,503,raw)
        self.assertEqual(json.loads(raw)['error']['code'],expected)
        self.assertNotIn('/v1/chat/completions',[p for p,_ in self.fixture.backend_requests])
        self.assertEqual(self.coord.active[self.model],0)

    def test_four_models_refuse_truncated_native_count_for_preflight_and_generation(self):
        for model in ('mimo9b','deepseek4b','qwen38','dasd4b'):
            for path in ('/v1/chat/completions/input_tokens','/v1/chat/completions'):
                with self.subTest(model=model,path=path):
                    self.configure_model(model)
                    self.provider(fault_path='/v1/chat/completions/input_tokens')
                    self.assert_blocked(path)

    def test_props_truncation_malformed_and_boolean_slots_refuse_without_token_dispatch(self):
        for fault in ('short','bad_length','duplicate','bool_slots'):
            with self.subTest(fault=fault):
                self.configure_model('mimo9b');self.provider(fault_path='/props',fault=fault)
                self.assert_blocked('/v1/chat/completions', 'LOCAL_CHAT_CONTEXT_UNVERIFIED' if fault=='bool_slots' else 'LOCAL_CHAT_TOKEN_BUDGET_INVALID')
                self.assertEqual(self.fixture.backend_requests,[])

    def test_incomplete_old_provider_fallback_is_never_promoted(self):
        for target in ('/v1/chat/completions/input_tokens','/apply-template','/tokenize'):
            with self.subTest(target=target):
                self.configure_model('mimo9b');self.provider(fault_path=target,fallback=True)
                self.assert_blocked('/v1/chat/completions')
                self.assertEqual(self.fixture.backend_requests[-1][0],target)

    def test_four_models_reject_mixed_error_and_duplicate_native_measurements(self):
        for model in ('mimo9b','deepseek4b','qwen38','dasd4b'):
            for endpoint in ('/v1/chat/completions/input_tokens','/v1/chat/completions'):
                for fault in ('mixed_error','duplicate_json','nonfinite_json'):
                    with self.subTest(model=model,endpoint=endpoint,fault=fault):
                        self.configure_model(model)
                        self.provider(fault_path='/v1/chat/completions/input_tokens',fault=fault)
                        self.assert_blocked(endpoint)
                        self.assertEqual(self.coord.orphaned,set())
    def test_backend_props_error_or_duplicate_context_blocks_before_token_measurement(self):
        for fault in ('mixed_error','duplicate_json','nonfinite_json'):
            with self.subTest(fault=fault):
                self.configure_model('mimo9b');self.provider(fault_path='/props',fault=fault)
                self.assert_blocked('/v1/chat/completions')
                self.assertEqual(self.fixture.backend_requests,[])
                self.assertEqual(self.coord.orphaned,set())
    def test_old_fallback_never_accepts_ambiguous_template_or_tokens(self):
        for target in ('/apply-template','/tokenize'):
            for fault in ('mixed_error','duplicate_json','nonfinite_json'):
                with self.subTest(target=target,fault=fault):
                    self.configure_model('mimo9b');self.provider(fault_path=target,fault=fault,fallback=True)
                    self.assert_blocked('/v1/chat/completions')
                    self.assertEqual(self.fixture.backend_requests[-1][0],target)
                    self.assertEqual(self.coord.orphaned,set())
    def test_null_error_compatible_and_normal_exact_measurement_remains_usable(self):
        for fallback,target in ((False,'/props'),(False,'/v1/chat/completions/input_tokens'),(True,'/apply-template'),(True,'/tokenize')):
            with self.subTest(fallback=fallback,target=target):
                self.configure_model('mimo9b');self.provider(fault_path=target,fault='null_error',fallback=fallback)
                code,h,raw=self.request('/v1/chat/completions')
                self.assertEqual(code,200,raw)
                self.assertEqual(json.loads(h['X-AI-Core-Inference-Support'])['input_tokens'],3 if fallback else 3000)
                self.assertEqual(sum(p=='/v1/chat/completions' for p,_ in self.fixture.backend_requests),1)
                self.assertEqual(self.coord.active[self.model],0)
    def test_complete_legacy_close_delimited_and_native_chunked_remain_usable(self):
        for fallback,fault,target in ((True,'close','/apply-template'),(False,'chunked','/v1/chat/completions/input_tokens')):
            with self.subTest(fallback=fallback):
                self.configure_model('mimo9b');self.provider(fault_path=target,fault=fault,fallback=fallback)
                status,headers,raw=self.request('/v1/chat/completions')
                self.assertEqual(status,200,raw)
                receipt=json.loads(headers['X-AI-Core-Inference-Support'])
                self.assertEqual(receipt['input_tokens'],3 if fallback else 3000)
                self.assertEqual(self.fixture.backend_requests[-1][0],'/v1/chat/completions')

if __name__=='__main__':unittest.main()
