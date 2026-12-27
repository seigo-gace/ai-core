"""Actual loopback native request admission; duplicate original intent is not evidence."""
import json
import unittest
from urllib import error, request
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
