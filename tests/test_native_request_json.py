"""Actual loopback native request admission; duplicate original intent is not evidence."""
import json
import unittest
from urllib import error, request
from http.server import BaseHTTPRequestHandler
import test_native_preflight_framing as framing
import test_model_local_continuation_gate as continuation

class NativeRequestJsonTests(unittest.TestCase):
    setUp=framing.NativePreflightFramingTests.setUp
    tearDown=framing.NativePreflightFramingTests.tearDown
    configure=framing.NativePreflightFramingTests.configure
    configure_model=framing.NativePreflightFramingTests.configure_model
    body=framing.NativePreflightFramingTests.body
    support=framing.NativePreflightFramingTests.support
    provider=framing.NativePreflightFramingTests.provider
    phase=continuation.ModelLocalContinuationGateTests.phase
    mock_provider=continuation.ModelLocalContinuationGateTests.mock_provider
    def raw(self, route, body, client='debug-ai'):
        req=request.Request(self.fixture.base+route,data=body,headers={'Authorization':'Bearer EXISTING_TEST_KEY_12345','Content-Type':'application/json','X-AI-Core-Client':client})
        try:
            with request.urlopen(req,timeout=3) as response:return response.status,dict(response.headers),response.read()
        except error.HTTPError as ex:return ex.code,dict(ex.headers),ex.read()
    def test_ambiguous_native_budget_and_support_never_count_or_generate(self):
        for model in ('mimo9b','deepseek4b','qwen38','dasd4b'):
            self.configure_model(model);self.provider()
            body=self.body(ai_core_inference=self.support(),reasoning_budget_tokens=128)
            raw=json.dumps(body).encode()
            cases=(raw.replace(b'"max_tokens": 512',b'"max_tokens": 768, "max_tokens": 512'),
                   raw.replace(b'"answer_reserve_tokens": 256',b'"answer_reserve_tokens": 512, "answer_reserve_tokens": 256'),
                   raw.replace(b'"max_tokens": 512',b'"max_tokens": 512, "max_\\u0074okens": 512'))
            for route in ('/v1/chat/completions/input_tokens','/v1/chat/completions'):
                for ambiguous in cases:
                    with self.subTest(model=model,route=route,body=ambiguous[:20]):
                        self.assertNotEqual(ambiguous,raw)
                        self.fixture.backend_requests.clear();status,headers,response=self.raw(route,ambiguous)
                        self.assertEqual(status,400,response)
                        self.assertEqual(json.loads(response),{'error':{'code':'BAD_REQUEST'}})
                        self.assertEqual(self.fixture.backend_requests,[])
                        self.assertNotIn('X-AI-Core-Inference-Support',headers)
                        self.assertEqual(self.coord.active[model],0);self.assertEqual(self.coord.orphaned,set())
            self.fixture.backend_requests.clear()
            self.assertEqual(self.raw('/v1/chat/completions/input_tokens',raw)[0],200)
            self.assertEqual(self.raw('/v1/chat/completions',raw)[0],200)
    def test_ambiguous_continuation_hash_cannot_masquerade_as_verified_original(self):
        self.configure('mimo9b');self.mock_provider()
        body=self.phase();raw=json.dumps(body).encode()
        ambiguous=raw.replace(b'"transcript_sha256":',b'"transcript_sha256": "'+b'0'*64+b'", "transcript_sha256":')
        self.assertNotEqual(ambiguous,raw)
        for route in ('/v1/chat/completions/input_tokens','/v1/chat/completions'):
            with self.subTest(route=route):
                self.fixture.backend_requests.clear();status,headers,response=self.raw(route,ambiguous)
                self.assertEqual(status,400,response);self.assertEqual(json.loads(response),{'error':{'code':'BAD_REQUEST'}})
                self.assertEqual(self.fixture.backend_requests,[]);self.assertNotIn('X-AI-Core-Inference-Continuation',headers)
                self.assertEqual(self.coord.active['mimo9b'],0);self.assertEqual(self.coord.orphaned,set())
        self.assertEqual(self.raw('/v1/chat/completions/input_tokens',raw)[0],200)
        self.assertEqual(self.raw('/v1/chat/completions',raw)[0],200)
    def test_bare_native_harness_and_stream_reject_duplicate_original_intent(self):
        self.configure('mimo9b');self.provider()
        raw=json.dumps(self.body()).encode()
        ambiguous=raw.replace(b'"max_tokens": 512',b'"max_tokens": 768, "max_tokens": 512')
        for route in ('/v1/chat/completions/input_tokens','/v1/chat/completions'):
            status,_,response=self.raw(route,ambiguous,client='mimo-harness')
            self.assertEqual(status,400,response)
        stream=ambiguous.replace(b'"stream": false',b'"stream": true')
        status,_,response=self.raw('/v1/chat/completions',stream,client='mimo-harness')
        self.assertEqual(status,400,response)
        self.assertEqual(self.fixture.backend_requests,[])
        self.assertEqual(self.coord.active['mimo9b'],0);self.assertEqual(self.coord.orphaned,set())
        self.assertEqual(self.raw('/v1/chat/completions/input_tokens',raw,client='mimo-harness')[0],200)
        self.assertEqual(self.raw('/v1/chat/completions',raw,client='mimo-harness')[0],200)
    def test_existing_non_native_legacy_request_unchanged(self):
        self.configure('mimo9b',False);self.provider()
        raw=json.dumps(self.body()).encode();raw=raw.replace(b'"max_tokens": 512',b'"max_tokens": 768, "max_tokens": 512')
        status,_,response=self.raw('/v1/chat/completions',raw,client='default')
        self.assertEqual(status,200,response)
        self.assertEqual(self.fixture.backend_requests[-1][1]['max_tokens'],512)

    def overflow_provider(self,mode="normal"):
        captured=[];self.fixture.backend_requests.clear()
        class Backend(BaseHTTPRequestHandler):
            def log_message(self,*_):pass
            def reply(self,raw,ctype="application/json"):
                self.send_response(200);self.send_header("Content-Type",ctype);self.send_header("Content-Length",str(len(raw)));self.end_headers();self.wfile.write(raw)
            def do_GET(self):self.reply(b'{"default_generation_settings":{"n_ctx":8192},"total_slots":1}')
            def do_POST(self):
                raw=self.rfile.read(int(self.headers["Content-Length"]));captured.append((self.path,raw));body=json.loads(raw)
                if self.path=="/v1/chat/completions/input_tokens":
                    self.reply(b'{"input_tokens":3000,"numeric_observation":1e400}' if mode=="count" else b'{"input_tokens":3000}');return
                if body.get("stream",False):
                    raw=b'data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}\n\ndata: {"choices":[],"usage":{"prompt_tokens":3000,"completion_tokens":1},"timings":{"prompt_ms":1e400}}\n\ndata: [DONE]\n\n'
                    self.reply(raw,"text/event-stream");return
                suffix=b',"timings":{"prompt_ms":1e400}' if mode=="generation" else b''
                self.reply(b'{"choices":[{"message":{"content":"ok"},"finish_reason":"stop"}],"usage":{"prompt_tokens":3000,"completion_tokens":1}'+suffix+b'}')
        self.fixture.backend.RequestHandlerClass=Backend
        return captured
    def test_exponent_overflow_native_request_never_serializes_non_json_to_backend(self):
        for model,client in (("mimo9b","mimo-harness"),("qwen38","debug-ai"),("deepseek4b","debug-ai")):
            self.configure(model);captured=self.overflow_provider()
            base=json.dumps(self.body(temperature=0.5)).encode()
            for route in ("/v1/chat/completions/input_tokens","/v1/chat/completions"):
                for number in (b"1e400",b"-1E+400"):
                    with self.subTest(model=model,route=route,number=number):
                        captured.clear();body=base.replace(b'"temperature": 0.5',b'"temperature": '+number)
                        self.assertNotEqual(body,base);status,headers,response=self.raw(route,body,client=client)
                        print("NATIVE_OVERFLOW_REQUEST",model,route,number.decode(),status,[(x,b"Infinity" in y) for x,y in captured])
                        self.assertEqual(status,400,response);self.assertEqual(json.loads(response),{"error":{"code":"BAD_REQUEST"}})
                        self.assertEqual(captured,[]);self.assertNotIn("X-AI-Core-Local-Token-Budget",headers)
                        self.assertEqual(self.coord.active[model],0);self.assertEqual(self.coord.orphaned,set())
            captured.clear();finite=base.replace(b'"temperature": 0.5',b'"temperature": 5e-1')
            self.assertEqual(self.raw("/v1/chat/completions/input_tokens",finite,client=client)[0],200)
            self.assertEqual(self.raw("/v1/chat/completions",finite,client=client)[0],200)
            self.assertTrue(all(json.loads(raw)["temperature"]==0.5 for _,raw in captured))
    def test_native_provider_exponent_overflow_does_not_qualify_receipt(self):
        self.configure("mimo9b");raw=json.dumps(self.body(ai_core_inference=self.support(),reasoning_budget_tokens=128)).encode()
        for mode,route,expected in (("count","/v1/chat/completions/input_tokens",503),("count","/v1/chat/completions",503),("generation","/v1/chat/completions",502)):
            with self.subTest(mode=mode,route=route):
                captured=self.overflow_provider(mode);status,headers,response=self.raw(route,raw)
                print("NATIVE_OVERFLOW_PROVIDER",mode,route,status,[(x,len(y)) for x,y in captured])
                self.assertEqual(status,expected,response);self.assertEqual(json.loads(response)["error"]["code"],"LOCAL_CHAT_TOKEN_BUDGET_INVALID" if mode=="count" else "UPSTREAM_JSON_CONTRACT_INVALID")
                self.assertNotIn("X-AI-Core-Inference-Support",headers);self.assertNotIn(b"1e400",response)
                self.assertEqual([p for p,_ in captured],["/v1/chat/completions/input_tokens"]+(["/v1/chat/completions"] if mode=="generation" else []))
                self.assertEqual(self.coord.active["mimo9b"],0);self.assertEqual(self.coord.orphaned,set())
        captured=self.overflow_provider("generation");stream=raw.replace(b'"stream": false',b'"stream": true')
        status,_,response=self.raw("/v1/chat/completions",stream)
        self.assertEqual(status,200,response);self.assertNotIn(b"[DONE]",response);self.assertNotIn(b"1e400",response)
        terminal=json.loads([line[5:] for line in response.splitlines() if line.startswith(b"data:")][-1])
        self.assertEqual(terminal,{"error":{"code":"UPSTREAM_STREAM_EVENT_INVALID"},"generation_outcome":"FAILED","gate_lease_status":"RELEASED"})
        self.assertEqual(self.coord.active["mimo9b"],0);self.assertEqual(self.coord.orphaned,set())
