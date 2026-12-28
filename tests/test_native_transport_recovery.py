"""Real local HTTP provider fixture, not actual model/physical cancel evidence."""
import http.client
import json
from pathlib import Path
import socket
import struct
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler
from unittest.mock import patch

import test_inference_support_gate as fixture
from test_model_gate import FakeDriver
from runtime.model_gate import AdmissionError, Coordinator


class NativeTransportRecoveryTests(unittest.TestCase):
    setUp=fixture.InferenceSupportGateTests.setUp
    tearDown=fixture.InferenceSupportGateTests.tearDown
    configure=fixture.InferenceSupportGateTests.configure
    body=fixture.InferenceSupportGateTests.body
    support=fixture.InferenceSupportGateTests.support
    call=fixture.InferenceSupportGateTests.call

    def install_provider(self):
        state={'mode':'ok','busy':False,'slot_reads':0,'dispatches':0,
               'first_written':threading.Event(),'continue':threading.Event()}
        class Backend(BaseHTTPRequestHandler):
            def log_message(self,*_): pass
            def send_body(self,raw,ctype='application/json',length=None):
                self.send_response(200); self.send_header('Content-Type',ctype)
                self.send_header('Content-Length',str(len(raw) if length is None else length)); self.end_headers()
                self.wfile.write(raw); self.wfile.flush()
            def do_GET(self):
                if self.path=='/props':
                    self.send_body(b'{"default_generation_settings":{"n_ctx":8192},"total_slots":1}')
                elif self.path=='/slots':
                    state['slot_reads']+=1
                    if state['mode']=='slots-disconnect':
                        self.connection.shutdown(socket.SHUT_RDWR); return
                    if state['mode']=='slots-invalid':
                        self.send_body(b'{}'); return
                    raw=json.dumps([{'is_processing':state['busy']}]).encode()
                    self.send_body(raw,length=len(raw)+12 if state['mode']=='slots-short' else None)
                else:self.send_error(404)
            def do_POST(self):
                body=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                mode=state['mode']
                if self.path=='/v1/chat/completions/input_tokens':
                    if mode=='count-failure':self.send_error(503); return
                    self.send_body(b'{"input_tokens":3000}');return
                state['dispatches']+=1
                if mode.startswith('http-rejection'):
                    raw=b'{"error":{"message":"PRIVATE_REJECTION","type":"invalid_request_error"}}'
                    status=422
                    if mode=='http-rejection-null':raw=b'{"error":null}'
                    elif mode=='http-rejection-mixed':raw=b'{"error":{"message":"PRIVATE_REJECTION"},"choices":[]}'
                    elif mode=='http-rejection-usage':raw=b'{"error":{"message":"PRIVATE_REJECTION"},"usage":{}}'
                    elif mode=='http-rejection-duplicate-json':raw=b'{"error":{"message":"PRIVATE_REJECTION"},"error":{"message":"again"}}'
                    elif mode=='http-rejection-malformed':raw=b'{"error":'
                    elif mode=='http-rejection-server':status=503
                    state['busy']=mode!='http-rejection'
                    self.send_response(status)
                    self.send_header('Content-Type','text/plain' if mode=='http-rejection-content-type' else 'application/json')
                    self.send_header('Content-Length',str(len(raw)+12 if mode=='http-rejection-short' else len(raw)))
                    if mode=='http-rejection-duplicate-length':self.send_header('Content-Length',str(len(raw)))
                    if mode=='http-rejection-te':self.send_header('Transfer-Encoding','chunked')
                    self.end_headers();self.wfile.write(raw);self.wfile.flush();return
                if mode=='disconnect':
                    state['busy']=True
                    self.connection.shutdown(socket.SHUT_RDWR);return
                if mode=='client-disconnect':
                    state['busy']=True
                    first=b'data: {"choices":[{"delta":{"content":"first"}}]}\n\n'
                    last=b'data: {"choices":[{"delta":{"content":"last"}}]}\n\ndata: [DONE]\n\n'
                    self.send_response(200);self.send_header('Content-Type','text/event-stream')
                    self.send_header('Content-Length',str(len(first)+len(last)));self.end_headers()
                    self.wfile.write(first);self.wfile.flush();state['first_written'].set()
                    state['continue'].wait(3)
                    try:self.wfile.write(last);self.wfile.flush()
                    except OSError:pass
                    return
                if mode in ('provider-error-done','provider-error-incomplete','provider-event-error-done','provider-multiline-error-done','provider-invalid-event-done','provider-error-after-done','provider-error-short-done'):
                    raw=b'data: {"choices":[{"delta":{"content":"before"}}]}\n\n'
                    if mode=='provider-error-after-done':
                        raw+=b'data: [DONE]\n\n'
                    if mode=='provider-event-error-done':
                        raw+=b'event: error\ndata: {"message":"PRIVATE_PROVIDER_ERROR"}\n\n'
                    elif mode=='provider-multiline-error-done':
                        raw+=b'data: {"error":\r\ndata: {"message":"PRIVATE_PROVIDER_ERROR"}}\r\n\r\n'
                    elif mode=='provider-invalid-event-done':
                        raw+=b'data: {PRIVATE_PROVIDER_ERROR\n\n'
                    else:
                        raw+=b'data: {"error":{"message":"PRIVATE_PROVIDER_ERROR"}}\n\n'
                    raw+=b'data: {"choices":[{"delta":{"content":"PRIVATE_AFTER_ERROR"}}]}\n\n'
                    if mode!='provider-error-incomplete':raw+=b'data: [DONE]\n\n'
                    state['busy']=mode in ('provider-error-incomplete','provider-error-after-done','provider-error-short-done')
                    self.send_body(raw,'text/event-stream',length=len(raw)+16 if mode=='provider-error-short-done' else None);return
                if mode.startswith('ambiguous-sse-'):
                    case=mode.removeprefix('ambiguous-sse-').removesuffix('-short')
                    invalid={
                        'error':b'{"error":{"message":"PRIVATE_DUPLICATE_ERROR"},"error":null,"choices":[{"delta":{"content":"PRIVATE_AMBIGUOUS"}}]}',
                        'choices':b'{"choices":[{"delta":{"content":"prior"}}],"choices":[{"delta":{"content":"PRIVATE_AMBIGUOUS"}}]}',
                        'usage':b'{"choices":[],"usage":{"prompt_tokens":7000,"prompt_tokens":3000,"completion_tokens":8}}',
                        'cache':b'{"choices":[],"usage":{"prompt_tokens":3000,"completion_tokens":8,"prompt_tokens_details":{"cached_tokens":3000,"cached_tokens":0}}}',
                        'nan':b'{"choices":[{"delta":{"content":"PRIVATE_AMBIGUOUS"}}],"timings":{"prompt_ms":NaN}}',
                        'valid':b'{"error":null,"choices":[{"delta":{"content":"ok"}}]}',
                    }[case]
                    raw=b'data: {"choices":[{"delta":{"content":"before"}}]}\n\n'+b'data: '+invalid+b'\n\n'
                    raw+=b'data: {"choices":[{"delta":{"content":"after"}}]}\n\ndata: [DONE]\n\n'
                    state['busy']=mode.endswith('-short')
                    self.send_body(raw,'text/event-stream',length=len(raw)+12 if state['busy'] else None);return
                if mode.startswith('terminal-wire-'):
                    marker={
                        'metadata':b'id: 7\nevent: message\n: comment\ndata: [DONE]\n\n',
                        'metadata-crlf':b': comment\r\ndata:[DONE]\r\nid: 7\r\n\r\n',
                        'standalone-crlf':b'data:[DONE]\r\n\r\n',
                        'standalone':b'data: [DONE]\n\n',
                        'multidata':b'data: [DONE]\ndata:\n\n',
                        'duplicate':b'id: 7\ndata: [DONE]\n\ndata: [DONE]\n\n',
                        'short':b'id: 7\ndata: [DONE]\n\n',
                        'error':b'event: error\ndata: [DONE]\n\n',
                    }[mode.removeprefix('terminal-wire-')]
                    prefix=b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\n'
                    raw=prefix+marker
                    self.send_body(raw,'text/event-stream',length=len(raw)+12 if mode.endswith('-short') else None);return
                if mode=='multiline-ok':
                    raw=b'data: {"choices":\r\ndata: [{"delta":{"content":"ok"}}]}\r\n\r\ndata:[DONE]\n\n'
                    self.send_body(raw,'text/event-stream');return
                if mode in ('sse-multi','sse-duplicate','sse-index','sse-index-bool','sse-index-string','sse-index-incomplete','sse-index-short','sse-usage-only-ok'):
                    raw=b'data: {"choices":[{"index":0,"delta":{"content":"before"}}]}\n\n'
                    if mode=='sse-usage-only-ok':
                        raw+=b'data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\n'
                        raw+=b'data: {"choices":[],"usage":{"prompt_tokens":3000,"completion_tokens":8,"total_tokens":3008}}\n\n'
                    else:
                        event={"choices":[{"index":0,"delta":{"content":"PRIVATE_EXTRA_CHOICE"}}]}
                        if mode in ('sse-multi','sse-duplicate'):
                            event['choices'].append({"index":1 if mode=='sse-multi' else 0,"delta":{"content":"PRIVATE_EXTRA_CHOICE"}})
                        else:
                            event['choices'][0]['index']=True if mode=='sse-index-bool' else '0' if mode=='sse-index-string' else 1
                        raw+=b'data: '+json.dumps(event).encode()+b'\n\n'
                        raw+=b'data: {"choices":[{"index":0,"delta":{"content":"PRIVATE_AFTER_CONTRADICTION"}}]}\n\n'
                    if mode!='sse-index-incomplete':raw+=b'data: [DONE]\n\n'
                    state['busy']=mode in ('sse-index-incomplete','sse-index-short')
                    self.send_body(raw,'text/event-stream',length=len(raw)+12 if mode=='sse-index-short' else None);return
                if mode.startswith('choice-contract-'):
                    case=mode.removeprefix('choice-contract-').removesuffix('-short')
                    choice={'index':0,'delta':{'content':'PRIVATE_INVALID_CHOICE'}} if body.get('stream') else {'index':0,'message':{'content':'PRIVATE_INVALID_CHOICE'},'finish_reason':'stop'}
                    choices=[choice]
                    if case=='foreign':choice['index']=1
                    elif case=='bool':choice['index']=True
                    elif case=='string':choice['index']='0'
                    elif case=='nondict':choices=[None]
                    elif case=='object':choices=choice
                    elif case=='null':choices=None
                    elif case=='missing-index':choice.pop('index')
                    event={'choices':choices,'usage':{'prompt_tokens':3000,'completion_tokens':8}}
                    state['busy']=mode.endswith('-short')
                    raw=json.dumps(event).encode()
                    if body.get('stream'):
                        raw=b'data: {"choices":[{"delta":{"content":"before"}}]}\n\n'+b'data: '+raw+b'\n\ndata: [DONE]\n\n'
                    self.send_body(raw,'text/event-stream' if body.get('stream') else 'application/json',
                        length=len(raw)+12 if state['busy'] else None);return
                if body.get('stream'):
                    raw=b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\n'
                    if mode!='incomplete-sse':raw+=b'data: [DONE]\n\n'
                    state['busy']=mode!='ok'
                    self.send_body(raw,'text/event-stream',length=len(raw)+12 if mode=='short-sse' else None); return
                completion={'choices':[{'message':{'content':'ok'},'finish_reason':'stop'}],
                                'usage':{'prompt_tokens':3000,'completion_tokens':8}}
                if mode in ('mixed-json-error','mixed-json-error-short'):
                    completion['error']={'message':'PRIVATE_PROVIDER_JSON_ERROR'}
                    completion['choices'][0]['message']['content']='PRIVATE_CONTRADICTORY_CHOICE'
                elif mode=='json-error-null':completion['error']=None
                elif mode in ('multiple-choices','multiple-choices-short'):
                    completion['choices'][0]['index']=0
                    completion['choices'].append({'index':1,'message':{'content':'PRIVATE_EXTRA_CHOICE'},'finish_reason':'stop'})
                raw=json.dumps(completion).encode()
                if mode.startswith('ambiguous-json-'):
                    case=mode.removeprefix('ambiguous-json-').removesuffix('-short')
                    raw={
                        'error':b'{"error":{"message":"PRIVATE_DUPLICATE_ERROR"},"error":null,"choices":[{"message":{"content":"PRIVATE_AMBIGUOUS"}}],"usage":{"prompt_tokens":3000,"completion_tokens":8}}',
                        'choices':b'{"choices":[{"message":{"content":"prior"}}],"choices":[{"message":{"content":"PRIVATE_AMBIGUOUS"}}],"usage":{"prompt_tokens":3000,"completion_tokens":8}}',
                        'usage':b'{"choices":[{"message":{"content":"PRIVATE_AMBIGUOUS"}}],"usage":{"prompt_tokens":7000,"prompt_tokens":3000,"completion_tokens":8}}',
                        'cache':b'{"choices":[{"message":{"content":"PRIVATE_AMBIGUOUS"}}],"usage":{"prompt_tokens":3000,"completion_tokens":8,"prompt_tokens_details":{"cached_tokens":3000,"cached_tokens":0}}}',
                        'nan':b'{"choices":[{"message":{"content":"PRIVATE_AMBIGUOUS"}}],"usage":{"prompt_tokens":3000,"completion_tokens":8},"timings":{"prompt_ms":NaN}}',
                    }[case]
                if mode=='malformed-full':raw=b'{bad json'
                state['busy']=mode in ('short-json','mixed-json-error-short','multiple-choices-short') or mode.startswith('ambiguous-json-') and mode.endswith('-short')
                self.send_body(raw,length=len(raw)+20 if state['busy'] else None)
        self.fixture.backend.RequestHandlerClass=Backend
        return state

    def request(self,stream=False):
        return self.body(ai_core_inference=self.support(),reasoning_budget_tokens=128,stream=stream)

    def assert_reserved(self, state, *, count=1):
        self.assertEqual(self.coord.active[self.model],0)
        self.assertEqual(self.coord.orphaned,{self.model})
        status,_,raw=self.call('/v1/chat/completions',self.request())
        self.assertEqual(status,503,raw)
        self.assertEqual(json.loads(raw)['error']['code'],'ORPHANED_LEASE_RECOVERY_PENDING')
        self.assertEqual(state['dispatches'],count)

    def test_disconnect_keeps_durable_reservation_and_only_two_idle_samples_recover(self):
        self.configure('mimo9b');state=self.install_provider();state['mode']='disconnect'
        with tempfile.TemporaryDirectory() as folder:
            self.coord.configure_recovery(folder)
            code,_,raw=self.call('/v1/chat/completions',self.request())
            self.assertEqual(code,503,raw);data=json.loads(raw)
            self.assertEqual(data['error']['code'],'UPSTREAM_UNAVAILABLE')
            self.assertEqual(data['generation_outcome'],'UNKNOWN')
            self.assertEqual(data['backend_slot_status'],'RECOVERY_PENDING')
            self.assert_reserved(state)
            journal=Path(folder)/'active-leases.json'
            self.assertEqual(json.loads(journal.read_text())['active'][self.model],1)
            restarted=Coordinator(self.coord.specs,self.coord.driver,max_loaded=1,max_active=1)
            restarted.configure_recovery(folder)
            self.assertEqual(restarted.orphaned,{self.model})
            self.coord.recover_orphans();self.assertEqual(self.coord.orphaned,{self.model})
            state.update(mode='ok',busy=False)
            self.coord.recover_orphans();self.assertEqual(self.coord.orphaned,{self.model})
            state['mode']='slots-invalid';self.coord.recover_orphans();self.assertEqual(self.coord.orphan_idle_samples[self.model],0)
            state['mode']='slots-disconnect';self.coord.recover_orphans();self.assertEqual(self.coord.orphaned,{self.model})
            state['mode']='slots-short';self.coord.recover_orphans();self.assertEqual(self.coord.orphan_idle_samples[self.model],0);self.assertEqual(self.coord.orphaned,{self.model})
            state['mode']='ok';self.coord.recover_orphans();self.assertEqual(self.coord.orphaned,{self.model})
            self.coord.recover_orphans();self.assertEqual(self.coord.orphaned,set())
            self.assertEqual(json.loads(journal.read_text())['active'][self.model],0)
            code,_,raw=self.call('/v1/chat/completions',self.request());self.assertEqual(code,200,raw)
            self.assertEqual(state['dispatches'],2)

    def test_short_valid_json_and_short_done_sse_are_not_terminal(self):
        for mode,stream in [('short-json',False),('short-sse',True),('incomplete-sse',True)]:
            with self.subTest(mode=mode):
                self.configure('mimo9b');state=self.install_provider();state['mode']=mode
                code,_,raw=self.call('/v1/chat/completions',self.request(stream))
                if stream:
                    self.assertEqual(code,200,raw);self.assertNotIn(b'data: [DONE]',raw)
                    self.assertIn(b'UPSTREAM_STREAM_INCOMPLETE',raw);self.assertIn(b'"generation_outcome": "UNKNOWN"',raw)
                else:
                    self.assertEqual(code,502,raw);self.assertEqual(json.loads(raw)['error']['code'],'UPSTREAM_HTTP_FRAMING_INCOMPLETE')
                    self.assertEqual(json.loads(raw)['generation_outcome'],'UNKNOWN')
                self.assert_reserved(state)

    def test_native_bounded_explicit_http_rejection_stream_has_terminal_transport_parity(self):
        for model in ('mimo9b','deepseek4b','qwen38','dasd4b'):
            for streaming in (False,True):
                with self.subTest(model=model,streaming=streaming):
                    self.configure(model)
                    if model=='dasd4b':
                        self.coord.specs[model]['native_inference_defaults']={'temperature':1.0,'top_p':1.0,'enable_thinking':True}
                    state=self.install_provider();state['mode']='http-rejection'
                    with tempfile.TemporaryDirectory() as folder:
                        self.coord.configure_recovery(folder)
                        status,_,raw=self.call('/v1/chat/completions',self.request(streaming))
                        self.assertEqual(status,502 if streaming else 422,raw)
                        response=json.loads(raw)
                        self.assertEqual(response['error']['code'],'UPSTREAM_STREAM_CONTRACT_INVALID' if streaming else 'LOCAL_CHAT_UPSTREAM_REJECTED')
                        self.assertNotIn('generation_outcome',response) # no retry/idle certainty
                        self.assertNotIn('gate_lease_status',response)
                        self.assertNotIn(b'PRIVATE_REJECTION',raw)
                        self.assertEqual(self.coord.orphaned,set())
                        self.assertEqual(self.coord.active[self.model],0)
                        self.assertEqual(json.loads((Path(folder)/'active-leases.json').read_text())['active'][self.model],0)
                        self.assertEqual(state['dispatches'],1)
                        self.assertEqual(state['slot_reads'],0)
                        self.assertEqual(self.coord.driver.ops,[])

    def test_native_http_rejection_ambiguous_or_aborted_preserves_existing_unknown(self):
        for mode in ('http-rejection-short','http-rejection-duplicate-length','http-rejection-te',
                     'http-rejection-content-type','http-rejection-null','http-rejection-mixed',
                     'http-rejection-usage','http-rejection-duplicate-json','http-rejection-malformed','http-rejection-server'):
            with self.subTest(mode=mode):
                self.configure('mimo9b');state=self.install_provider();state['mode']=mode
                with tempfile.TemporaryDirectory() as folder:
                    self.coord.configure_recovery(folder)
                    status,_,raw=self.call('/v1/chat/completions',self.request(True))
                    self.assertEqual(status,502,raw)
                    self.assertEqual(json.loads(raw),{'error':{'code':'UPSTREAM_STREAM_CONTRACT_INVALID'},
                        'generation_outcome':'UNKNOWN','backend_slot_status':'RECOVERY_PENDING'})
                    self.assertNotIn(b'PRIVATE_REJECTION',raw)
                    self.assert_reserved(state)
                    self.assertEqual(json.loads((Path(folder)/'active-leases.json').read_text())['active'][self.model],1)
                    self.assertEqual(self.coord.driver.ops,[])

    def test_native_explicit_provider_error_is_never_success_even_with_done(self):
        for model in ('mimo9b','deepseek4b','qwen38','dasd4b'):
            for mode in ('provider-error-done','provider-event-error-done','provider-multiline-error-done','provider-invalid-event-done'):
                with self.subTest(model=model,mode=mode):
                    self.configure(model)
                    if model=='dasd4b':
                        self.coord.specs[model]['native_inference_defaults']={'temperature':1.0,'top_p':1.0,'enable_thinking':True}
                    state=self.install_provider();state['mode']=mode
                    status,_,raw=self.call('/v1/chat/completions',self.request(True))
                    self.assertEqual(status,200,raw)
                    code='UPSTREAM_STREAM_EVENT_INVALID' if mode=='provider-invalid-event-done' else 'UPSTREAM_STREAM_PROVIDER_ERROR'
                    terminal=json.loads([line[5:] for line in raw.splitlines() if line.startswith(b'data:')][-1])
                    self.assertEqual(terminal,{'error':{'code':code},'generation_outcome':'FAILED','gate_lease_status':'RELEASED'})
                    self.assertNotIn(b'[DONE]',raw)
                    self.assertNotIn(b'PRIVATE_PROVIDER_ERROR',raw)
                    self.assertNotIn(b'PRIVATE_AFTER_ERROR',raw)
                    self.assertNotIn(b'RECOVERY_PENDING',raw)
                    self.assertEqual(self.coord.orphaned,set())
                    self.assertEqual(self.coord.active[self.model],0)
                    self.assertEqual(state['dispatches'],1)
                    deadline=time.monotonic()+2
                    while not self.coord.metric_samples and time.monotonic()<deadline:time.sleep(.005)
                    self.assertFalse(self.coord.metric_samples[-1]['success'])

    def test_native_sse_single_choice_bound_rejects_multiple_choices_and_indexes(self):
        for model in ('deepseek4b','qwen38','dasd4b','mimo9b'):
            for mode in ('sse-multi','sse-duplicate','sse-index','sse-index-bool','sse-index-string'):
                with self.subTest(model=model,mode=mode):
                    self.configure(model)
                    if model=='dasd4b':
                        self.coord.specs[model]['native_inference_defaults']={'temperature':1.0,'top_p':1.0,'enable_thinking':True}
                    state=self.install_provider();state['mode']=mode
                    status,_,raw=self.call('/v1/chat/completions',dict(self.request(True),n=1))
                    self.assertEqual(status,200,raw)
                    self.assertNotIn(b'[DONE]',raw)
                    terminal=json.loads([line[5:] for line in raw.splitlines() if line.startswith(b'data:')][-1])
                    self.assertEqual(terminal,{'error':{'code':'UPSTREAM_STREAM_EVENT_INVALID'},'generation_outcome':'FAILED','gate_lease_status':'RELEASED'})
                    self.assertIn(b'"before"',raw)
                    self.assertNotIn(b'PRIVATE_EXTRA_CHOICE',raw)
                    self.assertNotIn(b'PRIVATE_AFTER_CONTRADICTION',raw)
                    self.assertNotIn(b'[DONE]',raw)
                    self.assertEqual(self.coord.orphaned,set())
                    self.assertEqual(self.coord.active[model],0)
                    self.assertEqual(state['dispatches'],1)
                    deadline=time.monotonic()+2
                    while not self.coord.metric_samples and time.monotonic()<deadline:time.sleep(.005)
                    self.assertFalse(self.coord.metric_samples[-1]['success'])

    def test_native_sse_single_choice_incomplete_preserves_unknown(self):
        for mode in ('sse-index-incomplete','sse-index-short'):
            with self.subTest(mode=mode):
                self.configure('qwen38');state=self.install_provider();state['mode']=mode
                status,_,raw=self.call('/v1/chat/completions',self.request(True))
                self.assertEqual(status,200,raw)
                terminal=json.loads([line[5:] for line in raw.splitlines() if line.startswith(b'data:')][-1])
                self.assertEqual(terminal,{'error':{'code':'UPSTREAM_STREAM_INCOMPLETE'},'generation_outcome':'UNKNOWN','backend_slot_status':'RECOVERY_PENDING'})
                self.assertNotIn(b'PRIVATE_EXTRA_CHOICE',raw);self.assertNotIn(b'PRIVATE_AFTER_CONTRADICTION',raw)
                self.assertNotIn(b'[DONE]',raw)
                self.assert_reserved(state)

    def test_native_sse_usage_only_and_legacy_multi_choice_remain_unchanged(self):
        self.configure('qwen38');state=self.install_provider();state['mode']='sse-usage-only-ok'
        status,_,raw=self.call('/v1/chat/completions',self.request(True))
        self.assertEqual(status,200,raw)
        self.assertIn(b'"choices":[],"usage"',raw)
        self.assertIn(b'[DONE]',raw)
        self.assertEqual(state['dispatches'],1)
        self.assertEqual(self.coord.orphaned,set())
        self.configure('qwen38');state=self.install_provider();state['mode']='sse-multi'
        status,_,raw=self.call('/v1/chat/completions',self.body(n=2,stream=True),**{'X-AI-Core-Client':'default'})
        self.assertEqual(status,200,raw);self.assertIn(b'PRIVATE_EXTRA_CHOICE',raw)
        self.assertIn(b'[DONE]',raw);self.assertEqual(state['dispatches'],1)

    def test_native_multiline_json_and_done_without_space_preserve_success_wire(self):
        self.configure('mimo9b');state=self.install_provider();state['mode']='multiline-ok'
        status,_,raw=self.call('/v1/chat/completions',self.request(True))
        self.assertEqual(status,200,raw)
        self.assertEqual(raw,b'data: {"choices":\r\ndata: [{"delta":{"content":"ok"}}]}\r\n\r\ndata:[DONE]\n\n')
        self.assertEqual(self.coord.orphaned,set())
        self.assertEqual(state['dispatches'],1)
        deadline=time.monotonic()+2
        while not self.coord.metric_samples and time.monotonic()<deadline:time.sleep(.005)
        self.assertTrue(self.coord.metric_samples[-1]['success'])

    def test_native_terminal_wire_metadata_projected_only_after_verified_eof(self):
        prefix=b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\n'
        for model in ('mimo9b','qwen38','deepseek4b','dasd4b'):
            for mode in ('metadata','metadata-crlf','standalone-crlf','standalone'):
                with self.subTest(model=model,mode=mode):
                    self.configure(model)
                    if model=='dasd4b':
                        self.coord.specs[model]['native_inference_defaults']={'temperature':1.0,'top_p':1.0,'enable_thinking':True}
                    state=self.install_provider();state['mode']='terminal-wire-'+mode
                    status,_,raw=self.call('/v1/chat/completions',self.request(True))
                    self.assertEqual(status,200,raw)
                    self.assertEqual(raw,prefix+(b'data:[DONE]\r\n\r\n' if mode=='standalone-crlf' else b'data: [DONE]\n\n'))
                    self.assertEqual(self.coord.active[model],0);self.assertEqual(self.coord.orphaned,set());self.assertEqual(state['dispatches'],1)
        for mode in ('multidata','duplicate','short','error'):
            with self.subTest(mode=mode):
                self.configure('mimo9b');state=self.install_provider();state['mode']='terminal-wire-'+mode
                status,_,raw=self.call('/v1/chat/completions',self.request(True))
                self.assertEqual(status,200,raw);self.assertNotIn(b'[DONE]',raw)
                self.assert_reserved(state)
        self.configure('mimo9b');state=self.install_provider();state['mode']='terminal-wire-metadata'
        status,_,raw=self.call('/v1/chat/completions',self.body(stream=True),**{'X-AI-Core-Client':'default'})
        self.assertEqual(status,200,raw)
        self.assertEqual(raw,prefix+b'id: 7\nevent: message\n: comment\ndata: [DONE]\n\n')

    def test_native_provider_error_without_complete_terminal_preserves_unknown(self):
        for mode,code in (('provider-error-incomplete','UPSTREAM_STREAM_INCOMPLETE'),('provider-error-short-done','UPSTREAM_STREAM_INCOMPLETE'),('provider-error-after-done','UPSTREAM_STREAM_AFTER_DONE')):
            with self.subTest(mode=mode):
                self.configure('mimo9b');state=self.install_provider();state['mode']=mode
                status,_,raw=self.call('/v1/chat/completions',self.request(True))
                self.assertEqual(status,200,raw)
                terminal=json.loads([line[5:] for line in raw.splitlines() if line.startswith(b'data:')][-1])
                self.assertEqual(terminal,{'error':{'code':code},'generation_outcome':'UNKNOWN','backend_slot_status':'RECOVERY_PENDING'})
                self.assertNotIn(b'[DONE]',raw)
                self.assertNotIn(b'PRIVATE_PROVIDER_ERROR',raw)
                self.assertNotIn(b'PRIVATE_AFTER_ERROR',raw)
                self.assert_reserved(state)

    def test_complete_provider_error_release_failure_cannot_claim_released(self):
        self.configure('mimo9b');state=self.install_provider();state['mode']='provider-error-done'
        with tempfile.TemporaryDirectory() as folder:
            self.coord.configure_recovery(folder)
            persist=self.coord._persist_leases
            def fail_release():
                if state['dispatches'] and self.coord.active[self.model]==0:
                    raise AdmissionError(503,'LEASE_JOURNAL_WRITE_FAILED')
                return persist()
            with patch.object(self.coord,'_persist_leases',side_effect=fail_release):
                status,_,raw=self.call('/v1/chat/completions',self.request(True))
            self.assertEqual(status,200,raw)
            self.assertIn(b'"before"',raw)
            self.assertNotIn(b'gate_lease_status',raw)
            self.assertNotIn(b'UPSTREAM_STREAM_PROVIDER_ERROR',raw)
            self.assertNotIn(b'[DONE]',raw)
            self.assertEqual(state['dispatches'],1)
            self.assertEqual(json.loads((Path(folder)/'active-leases.json').read_text())['active'][self.model],1)

    def test_native_complete_json_error_with_choices_is_not_success(self):
        for model in ('mimo9b','deepseek4b','qwen38','dasd4b'):
            with self.subTest(model=model):
                self.configure(model)
                if model=='dasd4b':
                    self.coord.specs[model]['native_inference_defaults']={'temperature':1.0,'top_p':1.0,'enable_thinking':True}
                state=self.install_provider();state['mode']='mixed-json-error'
                status,headers,raw=self.call('/v1/chat/completions',self.request(False))
                self.assertEqual(status,502,raw)
                self.assertEqual(json.loads(raw),{'error':{'code':'UPSTREAM_COMPLETION_CONTRACT_INVALID'}})
                self.assertNotIn('X-AI-Core-Inference-Audit',headers)
                self.assertNotIn('X-AI-Core-Inference-Support',headers)
                self.assertNotIn('X-AI-Core-Native-Cache',headers)
                self.assertNotIn(b'PRIVATE_PROVIDER_JSON_ERROR',raw)
                self.assertNotIn(b'PRIVATE_CONTRADICTORY_CHOICE',raw)
                self.assertEqual(self.coord.orphaned,set())
                self.assertEqual(self.coord.active[model],0)
                self.assertEqual(state['dispatches'],1)
                deadline=time.monotonic()+2
                while not self.coord.metric_samples and time.monotonic()<deadline:time.sleep(.005)
                self.assertFalse(self.coord.metric_samples[-1]['success'])
        for model,client in (('mimo9b','mimo-harness'),('deepseek4b','debug-ai')):
            with self.subTest(model=model,client=client):
                self.configure(model);state=self.install_provider();state['mode']='mixed-json-error'
                status,_,raw=self.call('/v1/chat/completions',self.body(),**{'X-AI-Core-Client':client})
                self.assertEqual(status,502,raw)
                self.assertEqual(json.loads(raw),{'error':{'code':'UPSTREAM_COMPLETION_CONTRACT_INVALID'}})
                self.assertEqual(self.coord.orphaned,set());self.assertEqual(state['dispatches'],1)

    def test_native_ambiguous_generation_json_rejected_all_models(self):
        for model in ('mimo9b','deepseek4b','qwen38','dasd4b'):
            for stream in (False,True):
                for case in ('error','choices','usage','cache','nan'):
                    with self.subTest(model=model,stream=stream,case=case):
                        self.configure(model)
                        if model=='dasd4b':
                            self.coord.specs[model]['native_inference_defaults']={'temperature':1.0,'top_p':1.0,'enable_thinking':True}
                        state=self.install_provider()
                        state['mode']='ambiguous-'+('sse-' if stream else 'json-')+case
                        status,headers,raw=self.call('/v1/chat/completions',self.request(stream))
                        if stream:
                            self.assertEqual(status,200,raw)
                            self.assertNotIn(b'[DONE]',raw)
                            terminal=json.loads([line[5:] for line in raw.splitlines() if line.startswith(b'data:')][-1])
                            self.assertEqual(terminal,{'error':{'code':'UPSTREAM_STREAM_EVENT_INVALID'},'generation_outcome':'FAILED','gate_lease_status':'RELEASED'})
                            self.assertIn(b'"before"',raw)
                            self.assertNotIn(b'"after"',raw)
                            self.assertNotIn(b'[DONE]',raw)
                        else:
                            self.assertEqual(status,502,raw)
                            self.assertEqual(json.loads(raw),{'error':{'code':'UPSTREAM_JSON_CONTRACT_INVALID'}})
                            self.assertNotIn('X-AI-Core-Inference-Support',headers)
                            self.assertNotIn('X-AI-Core-Native-Cache',headers)
                        self.assertNotIn(b'PRIVATE_',raw)
                        self.assertEqual(self.coord.orphaned,set())
                        self.assertEqual(self.coord.active[model],0)
                        self.assertEqual(state['dispatches'],1)
                        deadline=time.monotonic()+2
                        while not self.coord.metric_samples and time.monotonic()<deadline:time.sleep(.005)
                        self.assertFalse(self.coord.metric_samples[-1]['success'])

    def test_ambiguous_generation_incomplete_preserves_unknown(self):
        for stream in (False,True):
            with self.subTest(stream=stream):
                self.configure('mimo9b')
                state=self.install_provider()
                state['mode']='ambiguous-'+('sse-' if stream else 'json-')+'error-short'
                status,_,raw=self.call('/v1/chat/completions',self.request(stream))
                if stream:
                    self.assertEqual(status,200,raw)
                    terminal=json.loads([line[5:] for line in raw.splitlines() if line.startswith(b'data:')][-1])
                    self.assertEqual(terminal['error']['code'],'UPSTREAM_STREAM_INCOMPLETE')
                    self.assertNotIn(b'[DONE]',raw)
                else:
                    self.assertEqual(status,502,raw)
                    terminal=json.loads(raw)
                    self.assertEqual(terminal['error']['code'],'UPSTREAM_HTTP_FRAMING_INCOMPLETE')
                self.assertEqual(terminal['generation_outcome'],'UNKNOWN')
                self.assertEqual(terminal['backend_slot_status'],'RECOVERY_PENDING')
                self.assertNotIn(b'PRIVATE_',raw)
                self.assert_reserved(state)

    def test_valid_native_null_error_absent_usage_stream_and_legacy_wire(self):
        self.configure('mimo9b');state=self.install_provider();state['mode']='ambiguous-sse-valid'
        status,_,raw=self.call('/v1/chat/completions',self.request(True))
        self.assertEqual(status,200,raw)
        self.assertIn(b'"error":null',raw)
        self.assertIn(b'[DONE]',raw)
        self.assertEqual(state['dispatches'],1)
        self.assertEqual(self.coord.orphaned,set())
        for stream in (False,True):
            self.configure('mimo9b');state=self.install_provider()
            state['mode']='ambiguous-'+('sse-' if stream else 'json-')+'choices'
            status,_,raw=self.call('/v1/chat/completions',self.body(stream=stream),**{'X-AI-Core-Client':'default'})
            self.assertEqual(status,200,raw)
            self.assertIn(b'PRIVATE_AMBIGUOUS',raw)
            self.assertEqual(state['dispatches'],1)

    def test_native_explicit_completion_identity_and_shape(self):
        for model in ('deepseek4b','qwen38','dasd4b','mimo9b'):
            for stream in (False,True):
                for case in ('foreign','bool','string','nondict','object','null','zero','missing-index'):
                    with self.subTest(model=model,stream=stream,case=case):
                        self.configure(model)
                        if model=='dasd4b':
                            self.coord.specs[model]['native_inference_defaults']={'temperature':1.0,'top_p':1.0,'enable_thinking':True}
                        state=self.install_provider();state['mode']='choice-contract-'+case
                        status,headers,raw=self.call('/v1/chat/completions',self.request(stream))
                        if case in ('zero','missing-index'):
                            self.assertEqual(status,200,raw)
                            if stream:self.assertIn(b'[DONE]',raw)
                        elif stream:
                            self.assertEqual(status,200,raw)
                            self.assertNotIn(b'[DONE]',raw)
                            self.assertNotIn(b'PRIVATE_INVALID_CHOICE',raw)
                            terminal=json.loads([line[5:] for line in raw.splitlines() if line.startswith(b'data:')][-1])
                            self.assertEqual(terminal,{'error':{'code':'UPSTREAM_STREAM_EVENT_INVALID'},'generation_outcome':'FAILED','gate_lease_status':'RELEASED'})
                        else:
                            self.assertEqual(status,502,raw)
                            self.assertEqual(json.loads(raw),{'error':{'code':'UPSTREAM_COMPLETION_CONTRACT_INVALID'}})
                            self.assertNotIn('X-AI-Core-Inference-Support',headers)
                            self.assertNotIn(b'PRIVATE_INVALID_CHOICE',raw)
                        self.assertEqual(state['dispatches'],1)
                        self.assertEqual(self.coord.active[model],0)
                        self.assertEqual(self.coord.orphaned,set())

    def test_native_explicit_completion_identity_short_preserves_unknown(self):
        for stream in (False,True):
            with self.subTest(stream=stream):
                self.configure('deepseek4b');state=self.install_provider();state['mode']='choice-contract-foreign-short'
                status,_,raw=self.call('/v1/chat/completions',self.request(stream))
                self.assertEqual(status,200 if stream else 502,raw)
                terminal=json.loads([line[5:] for line in raw.splitlines() if line.startswith(b'data:')][-1]) if stream else json.loads(raw)
                self.assertEqual(terminal,{'error':{'code':'UPSTREAM_STREAM_INCOMPLETE' if stream else 'UPSTREAM_HTTP_FRAMING_INCOMPLETE'},'generation_outcome':'UNKNOWN','backend_slot_status':'RECOVERY_PENDING'})
                self.assertNotIn(b'[DONE]',raw)
                self.assertNotIn(b'PRIVATE_INVALID_CHOICE',raw)
                self.assert_reserved(state)

    def test_native_single_choice_contract_rejects_multiple_complete_choices(self):
        # Every native route admits one completion, with or without explicit n=1.
        for model in ('deepseek4b','qwen38','dasd4b','mimo9b'):
            for explicit_n in (False,True):
                with self.subTest(model=model,explicit_n=explicit_n):
                    self.configure(model)
                    if model=='dasd4b':
                        self.coord.specs[model]['native_inference_defaults']={'temperature':1.0,'top_p':1.0,'enable_thinking':True}
                    state=self.install_provider();state['mode']='multiple-choices'
                    body=self.request(False)
                    if explicit_n:body['n']=1
                    status,headers,raw=self.call('/v1/chat/completions',body)
                    self.assertEqual(status,502,raw)
                    self.assertEqual(json.loads(raw),{'error':{'code':'UPSTREAM_COMPLETION_CONTRACT_INVALID'}})
                    self.assertNotIn(b'PRIVATE_EXTRA_CHOICE',raw)
                    self.assertNotIn('X-AI-Core-Inference-Support',headers)
                    self.assertEqual(self.coord.orphaned,set())
                    self.assertEqual(self.coord.active[model],0)
                    self.assertEqual(state['dispatches'],1)
                    deadline=time.monotonic()+2
                    while not self.coord.metric_samples and time.monotonic()<deadline:time.sleep(.005)
                    self.assertFalse(self.coord.metric_samples[-1]['success'])
                    state['mode']='ok'
                    status,_,raw=self.call('/v1/chat/completions',body)
                    self.assertEqual(status,200,raw)
                    self.assertEqual(len(json.loads(raw)['choices']),1)
                    self.assertEqual(state['dispatches'],2)
        # Bare native specialist path also carries the one-completion invariant.
        for model in ('deepseek4b','qwen38','mimo9b'):
            with self.subTest(model=model,bare=True):
                self.configure(model);state=self.install_provider();state['mode']='multiple-choices'
                client='mimo-harness' if model=='mimo9b' else 'debug-ai'
                status,_,raw=self.call('/v1/chat/completions',self.body(),**{'X-AI-Core-Client':client})
                self.assertEqual(status,502,raw)
                self.assertEqual(json.loads(raw),{'error':{'code':'UPSTREAM_COMPLETION_CONTRACT_INVALID'}})
                self.assertEqual(state['dispatches'],1)
                self.assertEqual(self.coord.orphaned,set())

    def test_multiple_choices_truncated_native_remains_unknown(self):
        self.configure('qwen38');state=self.install_provider();state['mode']='multiple-choices-short'
        status,_,raw=self.call('/v1/chat/completions',self.request(False))
        self.assertEqual(status,502,raw)
        self.assertEqual(json.loads(raw),{'error':{'code':'UPSTREAM_HTTP_FRAMING_INCOMPLETE'},
            'generation_outcome':'UNKNOWN','backend_slot_status':'RECOVERY_PENDING'})
        self.assertNotIn(b'PRIVATE_EXTRA_CHOICE',raw)
        self.assert_reserved(state)

    def test_legacy_multi_choice_response_remains_unchanged(self):
        self.configure('qwen38');state=self.install_provider();state['mode']='multiple-choices'
        status,_,raw=self.call('/v1/chat/completions',self.body(n=2),**{'X-AI-Core-Client':'default'})
        self.assertEqual(status,200,raw)
        self.assertEqual(len(json.loads(raw)['choices']),2)
        self.assertEqual(state['dispatches'],1)

    def test_truncated_mixed_json_error_remains_generation_unknown(self):
        self.configure('mimo9b');state=self.install_provider();state['mode']='mixed-json-error-short'
        status,_,raw=self.call('/v1/chat/completions',self.request(False))
        self.assertEqual(status,502,raw)
        self.assertEqual(json.loads(raw),{'error':{'code':'UPSTREAM_HTTP_FRAMING_INCOMPLETE'},
            'generation_outcome':'UNKNOWN','backend_slot_status':'RECOVERY_PENDING'})
        self.assertNotIn(b'PRIVATE_PROVIDER_JSON_ERROR',raw)
        self.assertNotIn(b'PRIVATE_CONTRADICTORY_CHOICE',raw)
        self.assert_reserved(state)

    def test_null_error_native_and_legacy_compatibility_wire_unchanged(self):
        self.configure('mimo9b');state=self.install_provider();state['mode']='json-error-null'
        status,_,raw=self.call('/v1/chat/completions',self.request(False))
        self.assertEqual(status,200,raw);self.assertIsNone(json.loads(raw)['error'])
        self.assertEqual(self.coord.orphaned,set())
        self.configure('mimo9b');state=self.install_provider();state['mode']='mixed-json-error'
        status,_,raw=self.call('/v1/chat/completions',self.body(),**{'X-AI-Core-Client':'default'})
        self.assertEqual(status,200,raw) # existing nonnative compatibility unchanged
        self.assertEqual(json.loads(raw)['error']['message'],'PRIVATE_PROVIDER_JSON_ERROR')
        self.assertEqual(state['dispatches'],1)

    def test_success_and_complete_malformed_response_do_not_false_reserve(self):
        self.configure('mimo9b');state=self.install_provider()
        for mode,stream,status in [('ok',False,200),('ok',True,200),('malformed-full',False,502),('ok',False,200)]:
            state['mode']=mode
            code,_,raw=self.call('/v1/chat/completions',self.request(stream))
            self.assertEqual(code,status,raw);self.assertEqual(self.coord.orphaned,set())
            self.assertEqual(self.coord.active[self.model],0)
            self.assertNotIn(b'generation_outcome',raw)
        self.assertEqual(state['dispatches'],4)

    def test_count_failure_is_not_generation_and_timeout_is_unknown(self):
        self.configure('mimo9b');state=self.install_provider();state['mode']='count-failure'
        code,_,raw=self.call('/v1/chat/completions',self.request())
        self.assertEqual(code,503,raw);self.assertEqual(self.coord.orphaned,set());self.assertEqual(state['dispatches'],0)
        state['mode']='ok'
        with patch('runtime.model_gate.UpstreamConnection') as connection:
            connection.return_value.getresponse.side_effect=TimeoutError('test timeout, not physical 600 seconds')
            code,_,raw=self.call('/v1/chat/completions',self.request())
        self.assertEqual(code,503,raw);data=json.loads(raw)
        self.assertEqual(data['generation_outcome'],'UNKNOWN');self.assertEqual(data['transport_failure_kind'],'UPSTREAM_TIMEOUT')
        self.assert_reserved(state,count=0)

    def test_uncertain_native_timeout_reports_only_observed_transport_phase(self):
        # Real HTTP Gate + actual preflight; inject a timeout at each exact
        # upstream transport operation without waiting 600s or running a model.
        for method,stream,phase in [('request',False,'REQUEST_DISPATCH'),
                ('getresponse',False,'RESPONSE_HEADERS'),('read',False,'RESPONSE_BODY'),
                ('read1',True,'SSE_BODY')]:
            with self.subTest(phase=phase):
                self.configure('mimo9b');state=self.install_provider()
                with patch('runtime.model_gate.UpstreamConnection') as connection:
                    conn=connection.return_value;response=conn.getresponse.return_value
                    response.status=200
                    # Model this fixture's existing connection-close frame
                    # consistently through the raw message and parsed API.
                    response.headers.get_all.side_effect=lambda key,default=None: default
                    response.getheader.side_effect=lambda key,default=None: ('text/event-stream' if stream else 'application/json') if key.lower()=='content-type' else default
                    failed=conn if method in ('request','getresponse') else response
                    getattr(failed,method).side_effect=TimeoutError('PRIVATE_TEST_TIMEOUT')
                    code,_,raw=self.call('/v1/chat/completions',self.request(stream))
                if stream:
                    self.assertEqual(code,200,raw)
                    self.assertNotIn(b'[DONE]',raw)
                    data=json.loads(next(line[6:] for line in raw.splitlines() if line.startswith(b'data: ')))
                    self.assertEqual(data['error']['code'],'UPSTREAM_STREAM_INTERRUPTED')
                else:
                    self.assertEqual(code,503,raw);data=json.loads(raw)
                    self.assertEqual(data['error']['code'],'UPSTREAM_UNAVAILABLE')
                self.assertEqual(data['generation_outcome'],'UNKNOWN')
                self.assertEqual(data['backend_slot_status'],'RECOVERY_PENDING')
                self.assertEqual(data['transport_failure_kind'],'UPSTREAM_TIMEOUT')
                self.assertEqual(data['transport_failure_phase'],phase)
                self.assertNotIn(b'PRIVATE_TEST_TIMEOUT',raw)
                self.assert_reserved(state,count=0)
        self.configure('mimo9b');state=self.install_provider();state['mode']='count-failure'
        code,_,raw=self.call('/v1/chat/completions',self.request())
        self.assertEqual(code,503,raw);self.assertNotIn(b'transport_failure_phase',raw)
        self.assertEqual(state['dispatches'],0);self.assertEqual(self.coord.orphaned,set())
        self.configure('mimo9b');state=self.install_provider()
        with patch('runtime.model_gate.UpstreamConnection') as connection:
            connection.return_value.getresponse.side_effect=OSError('not a timeout')
            code,_,raw=self.call('/v1/chat/completions',self.request())
        self.assertEqual(code,503,raw);self.assertNotIn(b'transport_failure_phase',raw)
        self.assert_reserved(state,count=0)

    def test_client_disconnect_mid_stream_is_not_verified_backend_cancel(self):
        self.configure('mimo9b');state=self.install_provider();state['mode']='client-disconnect'
        raw=json.dumps(self.request(True)).encode()
        sock=socket.create_connection(('127.0.0.1',self.fixture.gate.server_port),timeout=3)
        try:
            sock.sendall(b'POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer EXISTING_TEST_KEY_12345\r\nX-AI-Core-Client: debug-ai\r\nContent-Type: application/json\r\nContent-Length: '+str(len(raw)).encode()+b'\r\n\r\n'+raw)
            data=b''
            while b'"first"' not in data:data+=sock.recv(8192)
            self.assertTrue(state['first_written'].wait(2));self.assertEqual(self.coord.active[self.model],1)
            # Force local peer reset; backend will still write a later chunk.
            sock.setsockopt(socket.SOL_SOCKET,socket.SO_LINGER,struct.pack('ii',1,0));sock.close()
            time.sleep(.05);state['continue'].set()
            deadline=time.monotonic()+3
            while self.coord.active[self.model] and time.monotonic()<deadline:time.sleep(.01)
            self.assert_reserved(state)
        finally:
            state['continue'].set();sock.close()

    def test_reservation_transition_skips_active_sampling_and_preserves_global_capacity_on_release_error(self):
        self.configure('mimo9b');state=self.install_provider()
        other=dict(self.coord.specs[self.model],service='qwen38',model_id='/models/other.gguf')
        self.coord=Coordinator({self.model:self.coord.specs[self.model],'qwen38':other},
            FakeDriver((self.model,'qwen38')),max_loaded=2,max_active=1)
        with tempfile.TemporaryDirectory() as folder:
            # Same existing journal and active lease; do not create a new lifecycle owner.
            self.coord.configure_recovery(folder)
            self.coord.acquire(self.model);self.coord.reserve_uncertain_generation(self.model)
            self.coord.recover_orphans();self.assertEqual(state['slot_reads'],0)
            self.assertEqual(self.coord.orphaned,{self.model})
            with patch.object(self.coord,'_persist_leases',side_effect=AdmissionError(503,'LEASE_JOURNAL_WRITE_FAILED')):
                with self.assertRaisesRegex(AdmissionError,'LEASE_JOURNAL_WRITE_FAILED'):self.coord.release(self.model)
            self.assertEqual(self.coord.active[self.model],0);self.assertEqual(self.coord.orphaned,{self.model})
            self.assertEqual(json.loads((Path(folder)/'active-leases.json').read_text())['active'][self.model],1)
            with self.assertRaisesRegex(AdmissionError,'ORPHANED_LEASE_RECOVERY_PENDING'):self.coord.acquire(self.model)
            # Another model cannot consume the globally reserved last slot.
            with self.assertRaisesRegex(AdmissionError,'GLOBAL_CONCURRENCY_LIMIT'):self.coord.acquire('qwen38')
