"""Actual loopback transport, no real model or production operations."""
import json
import unittest
from http.server import BaseHTTPRequestHandler
import test_inference_support_gate as fixture


class NativeGenerationFramingTests(unittest.TestCase):
    setUp = fixture.InferenceSupportGateTests.setUp
    tearDown = fixture.InferenceSupportGateTests.tearDown
    configure = fixture.InferenceSupportGateTests.configure
    body = fixture.InferenceSupportGateTests.body
    support = fixture.InferenceSupportGateTests.support
    call = fixture.InferenceSupportGateTests.call

    def configure_model(self, model):
        self.configure(model)
        if model == 'dasd4b':
            self.coord.specs[model]['native_inference_defaults'] = {
                'temperature': 1.0, 'top_p': 1.0, 'enable_thinking': True}

    def install_provider(self, framing):
        observed = self.fixture.backend_requests
        class Backend(BaseHTTPRequestHandler):
            def log_message(self,*_): pass
            def do_GET(self):
                value = b'{"default_generation_settings":{"n_ctx":8192},"total_slots":1}'
                self.send_response(200)
                self.send_header('Content-Type','application/json')
                self.send_header('Content-Length',str(len(value)))
                self.end_headers()
                self.wfile.write(value)
            def do_POST(self):
                payload=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                observed.append((self.path,payload))
                ctype='application/json'
                if self.path=='/v1/chat/completions/input_tokens':
                    raw=b'{"input_tokens":3000}'
                    mode='length'
                elif payload.get('stream',False):
                    raw=(b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\n'
                         b'data: {"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":3000,"completion_tokens":8}}\n\n'
                         b'data: [DONE]\n\n')
                    ctype='text/event-stream';mode=framing
                else:
                    raw=(b'{"choices":[{"message":{"content":"ok"},"finish_reason":"stop"}],'
                         b'"usage":{"prompt_tokens":3000,"completion_tokens":8}}')
                    mode=framing
                self.send_response(200)
                self.send_header('Content-Type',ctype)
                if mode=='length':
                    self.send_header('Content-Length',str(len(raw)))
                elif mode in ('duplicate-identical','duplicate-conflicting'):
                    self.send_header('Content-Length',str(len(raw)))
                    self.send_header('Content-Length',str(len(raw)+(0 if mode=='duplicate-identical' else 9)))
                elif mode in ('chunked','mixed','duplicate-encoding'):
                    self.send_header('Transfer-Encoding','chunked')
                    if mode=='mixed': self.send_header('Content-Length',str(len(raw)))
                    if mode=='duplicate-encoding': self.send_header('Transfer-Encoding','chunked')
                    raw=(f'{len(raw):x}\r\n'.encode()+raw+b'\r\n0\r\n\r\n')
                elif mode=='unsupported-encoding':
                    self.send_header('Transfer-Encoding','identity')
                elif mode=='signed-length':
                    self.send_header('Content-Length','+'+str(len(raw)))
                elif mode=='close':
                    pass
                else:
                    raise AssertionError(mode)
                self.end_headers()
                try:self.wfile.write(raw)
                except OSError:pass
        self.fixture.backend.RequestHandlerClass=Backend

    def request(self, stream):
        return self.call('/v1/chat/completions',
                         self.body(ai_core_inference=self.support(),reasoning_budget_tokens=128,stream=stream))

    def test_four_models_reject_ambiguous_generation_before_success_publication(self):
        for model in ('mimo9b','deepseek4b','qwen38','dasd4b'):
            for stream in (False, True):
                for mode in ('duplicate-identical','duplicate-conflicting','mixed','duplicate-encoding','unsupported-encoding','signed-length'):
                    with self.subTest(model=model,stream=stream,mode=mode):
                        self.configure_model(model)
                        self.install_provider(mode)
                        status,_,raw=self.request(stream)
                        self.assertEqual(status,502,raw)
                        value=json.loads(raw)
                        self.assertEqual(value['error']['code'],'UPSTREAM_HTTP_FRAMING_INVALID')
                        self.assertEqual(value['generation_outcome'],'UNKNOWN')
                        self.assertEqual(value['backend_slot_status'],'RECOVERY_PENDING')
                        self.assertEqual(self.coord.active[model],0)
                        self.assertEqual(self.coord.orphaned,{model})
                        status,_,raw=self.request(stream)
                        self.assertEqual(status,503,raw)
                        self.assertEqual(json.loads(raw)['error']['code'],'ORPHANED_LEASE_RECOVERY_PENDING')
                        self.assertEqual([p for p,_ in self.fixture.backend_requests].count('/v1/chat/completions'),1)

    def test_valid_length_chunked_and_connection_close_remain_compatible(self):
        for model in ('mimo9b','deepseek4b','qwen38','dasd4b'):
            for stream in (False,True):
                for mode in ('length','chunked','close'):
                    with self.subTest(model=model,stream=stream,mode=mode):
                        self.configure_model(model)
                        self.install_provider(mode)
                        status,_,raw=self.request(stream)
                        self.assertEqual(status,200,raw)
                        if stream:self.assertIn(b'[DONE]',raw)
                        else:self.assertEqual(json.loads(raw)['choices'][0]['message']['content'],'ok')
                        self.assertEqual(self.coord.active[model],0)
                        self.assertEqual(self.coord.orphaned,set())
                        self.assertEqual([p for p,_ in self.fixture.backend_requests].count('/v1/chat/completions'),1)

    def test_legacy_non_native_behavior_unchanged(self):
        self.configure_model('mimo9b')
        self.install_provider('signed-length')
        status,_,raw=self.call('/v1/chat/completions',self.body(),**{'X-AI-Core-Client':'default'})
        self.assertEqual(status,200,raw)
        self.assertEqual(json.loads(raw)['choices'][0]['message']['content'],'ok')
        self.assertEqual(self.coord.orphaned,set())
