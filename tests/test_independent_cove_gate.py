"""Local HTTP CoVe phase: one generated answer, no draft in backend input."""
import hashlib
import json
import unittest
from http.server import BaseHTTPRequestHandler
import test_inference_support_gate as fixture_module
from runtime.mimo_reasoning_support import independent_cove_prompt

class IndependentCoveGateTests(unittest.TestCase):
    setUp = fixture_module.InferenceSupportGateTests.setUp
    tearDown = fixture_module.InferenceSupportGateTests.tearDown
    configure = fixture_module.InferenceSupportGateTests.configure
    call = fixture_module.InferenceSupportGateTests.call
    body = fixture_module.InferenceSupportGateTests.body
    support = fixture_module.InferenceSupportGateTests.support
    question = 'Is the sky blue in daytime? Answer yes or no.'
    draft = 'No. PRIVATE_DRAFT_SENTINEL'
    def phase_body(self):
        hash_text=lambda x: hashlib.sha256(x.encode('utf-8')).hexdigest()
        return self.body(messages=[{'role':'user','content':self.question}],
            ai_core_inference=dict(self.support(),purpose='independent_cove'),
            ai_core_cove={'schema':'gace.ai-core.independent-cove/v1','question_sha256':hash_text(self.question),
                'draft_sha256':hash_text(self.draft),'draft':self.draft})

    def mock_backend(self, answer, *, mixed_error=False):
        observed=self.fixture.backend_requests
        class Backend(BaseHTTPRequestHandler):
            def log_message(self,*_): pass
            def do_GET(self):
                self.send_response(200); self.end_headers()
                self.wfile.write(b'{"default_generation_settings":{"n_ctx":8192},"total_slots":1}')
            def do_POST(self):
                data=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                observed.append((self.path,data))
                output=({'input_tokens':3000} if self.path=='/v1/chat/completions/input_tokens' else
                    {'choices':[{'message':{'content':answer},'finish_reason':'stop'}],
                    'usage':{'prompt_tokens':3000,'completion_tokens':20}})
                if mixed_error and self.path=='/v1/chat/completions':
                    output['error']={'message':'PRIVATE_PROVIDER_JSON_ERROR'}
                raw=json.dumps(output).encode()
                self.send_response(200); self.send_header('Content-Type','application/json'); self.send_header('Content-Length',str(len(raw))); self.end_headers(); self.wfile.write(raw)
        self.fixture.backend.RequestHandlerClass=Backend

    def test_one_dispatch_isolated_prompt_and_comparison(self):
        self.configure('mimo9b'); self.mock_backend('INDEPENDENT_ANSWER: Yes\nINDEPENDENT_STATUS: PASS')
        body=self.phase_body()
        code,_,raw=self.call('/v1/chat/completions/input_tokens',body)
        self.assertEqual(code,200,raw)
        self.assertEqual(len(self.fixture.backend_requests),1)
        self.assertEqual(self.fixture.backend_requests[0][1]['messages'],independent_cove_prompt(self.question))
        code,headers,raw=self.call('/v1/chat/completions',body)
        self.assertEqual(code,200,raw)
        receipt=json.loads(headers['X-AI-Core-Inference-Cove'])
        self.assertEqual(receipt['comparison_status'],'DISAGREEMENT_SIGNAL')
        self.assertIs(receipt['gate_single_dispatch_observed'],True)
        self.assertIs(receipt['semantic_verified'],False)
        self.assertIs(receipt['formal_acceptance_claimed'],False)
        self.assertEqual(receipt['draft_sha256'],body['ai_core_cove']['draft_sha256'])
        self.assertEqual(receipt['question_sha256'],body['ai_core_cove']['question_sha256'])
        self.assertNotIn('PRIVATE_DRAFT_SENTINEL',json.dumps(receipt))
        self.assertEqual([p for p,_ in self.fixture.backend_requests],['/v1/chat/completions/input_tokens','/v1/chat/completions/input_tokens','/v1/chat/completions'])
        for _,payload in self.fixture.backend_requests:
            self.assertEqual(payload['messages'],independent_cove_prompt(self.question))
            self.assertIs(payload['cache_prompt'],False)
            self.assertNotIn('ai_core_cove',payload)
            self.assertNotIn('ai_core_inference',payload)
            self.assertNotIn('PRIVATE_DRAFT_SENTINEL',json.dumps(payload))
        self.assertEqual(self.coord.active['mimo9b'],0)

    def test_mixed_provider_error_cannot_issue_independent_cove_receipt(self):
        self.configure('mimo9b');self.mock_backend('INDEPENDENT_ANSWER: Yes\nINDEPENDENT_STATUS: PASS',mixed_error=True)
        status,headers,raw=self.call('/v1/chat/completions',self.phase_body())
        self.assertEqual(status,502,raw)
        self.assertEqual(json.loads(raw),{'error':{'code':'UPSTREAM_COMPLETION_CONTRACT_INVALID'}})
        self.assertNotIn('X-AI-Core-Inference-Cove',headers)
        self.assertNotIn(b'PRIVATE_PROVIDER_JSON_ERROR',raw)
        self.assertNotIn(b'INDEPENDENT_STATUS',raw)
        self.assertEqual([p for p,_ in self.fixture.backend_requests],['/v1/chat/completions/input_tokens','/v1/chat/completions'])
        self.assertEqual(self.coord.orphaned,set());self.assertEqual(self.coord.active['mimo9b'],0)

    def test_malformed_response_does_not_claim_pass(self):
        self.configure('mimo9b'); self.mock_backend('INDEPENDENT_STATUS: PASS')
        code,headers,raw=self.call('/v1/chat/completions',self.phase_body())
        self.assertEqual(code,200,raw)
        receipt=json.loads(headers['X-AI-Core-Inference-Cove'])
        self.assertEqual(receipt['comparison_status'],'NOT_EVALUATED_MALFORMED')
        self.assertIsNone(receipt['model_reported_status'])
        self.assertIs(receipt['formal_acceptance_claimed'],False)
        self.assertEqual(sum(p=='/v1/chat/completions' for p,_ in self.fixture.backend_requests),1)

    def test_rejects_nonisolated_and_wrong_hash_before_dispatch(self):
        self.configure('mimo9b'); self.mock_backend('not reached')
        b=self.phase_body()
        cases=[dict(b,stream=True),dict(b,cache_prompt=True),dict(b,tools=[]),dict(b,slot_id=0),dict(b,n=2),
               dict(b,chat_template_kwargs={'extra':'PRIVATE_DRAFT_SENTINEL'}),
               dict(b,messages=[{'role':'system','content':'old context'},*b['messages']]),
               dict(b,ai_core_cove=dict(b['ai_core_cove'],draft_sha256='0'*64)),
               dict(b,ai_core_cove=dict(b['ai_core_cove'],question_sha256='0'*64)),
               dict(b,ai_core_inference=dict(b['ai_core_inference'],budget_mode='auto'))]
        for body in cases:
            code,_,raw=self.call('/v1/chat/completions',body)
            self.assertEqual(code,422,raw)
        self.assertEqual(self.fixture.backend_requests,[])
        for model,enabled,headers,status in [('mimo9b',False,{},403),('deepseek4b',True,{},403),('mimo9b',True,{'X-AI-Core-Client':'untrusted'},403),('mimo9b',True,{'Authorization':'Bearer wrong'},401)]:
            self.configure(model,enabled)
            code,_,raw=self.call('/v1/chat/completions',self.phase_body(),**headers)
            self.assertEqual(code,status,raw)
            self.assertEqual(self.fixture.backend_requests,[])

    def test_missing_phase_envelope_and_oversize_preflight_rejects(self):
        self.configure('mimo9b'); self.mock_backend('not reached')
        body=self.phase_body(); missing=dict(body); missing.pop('ai_core_cove')
        code,_,raw=self.call('/v1/chat/completions',missing)
        self.assertEqual(code,422,raw)
        self.assertEqual(json.loads(raw)['error']['code'],'INDEPENDENT_COVE_REQUIRED')
        long_draft='X'*32769
        bad=dict(body,ai_core_cove=dict(body['ai_core_cove'],draft=long_draft,draft_sha256=hashlib.sha256(long_draft.encode()).hexdigest()))
        for route in ('/v1/chat/completions/input_tokens','/v1/chat/completions'):
            code,_,raw=self.call(route,bad)
            self.assertEqual(code,422,raw)
        self.assertEqual(self.fixture.backend_requests,[])

    def test_raw_question_outer_whitespace_preserved_and_preflight_status(self):
        self.configure('mimo9b'); self.mock_backend('INDEPENDENT_ANSWER: Yes\nINDEPENDENT_STATUS: PASS')
        self.question='  Is the sky blue? Answer yes or no.\n'
        body=self.phase_body()
        code,_,raw=self.call('/v1/chat/completions/input_tokens',body)
        self.assertEqual(code,200,raw)
        preflight=json.loads(raw)['ai_core_cove']
        self.assertEqual(preflight['dispatch_status'],'NOT_EXECUTED')
        self.assertEqual(preflight['question_sha256'],body['ai_core_cove']['question_sha256'])
        self.assertTrue(self.fixture.backend_requests[-1][1]['messages'][-1]['content'].endswith(self.question))
        self.assertEqual([p for p,_ in self.fixture.backend_requests],['/v1/chat/completions/input_tokens'])
