"""Actual HTTP explicit reflection phases; one generation per owner request."""
import hashlib
import json
import unittest
import test_independent_cove_gate as fixture_module

class ReflectionGateTests(unittest.TestCase):
    setUp = fixture_module.IndependentCoveGateTests.setUp
    tearDown = fixture_module.IndependentCoveGateTests.tearDown
    configure = fixture_module.IndependentCoveGateTests.configure
    support = fixture_module.IndependentCoveGateTests.support
    body = fixture_module.IndependentCoveGateTests.body
    call = fixture_module.IndependentCoveGateTests.call
    mock_backend = fixture_module.IndependentCoveGateTests.mock_backend
    question = '  Do not use tools. Answer concisely.\n'
    draft = '  I used bash to answer. PRIVATE_DRAFT_SENTINEL\n'
    def phase_body(self,phase,critique=None):
        digest=lambda text:hashlib.sha256(text.encode()).hexdigest()
        envelope={'schema':'gace.ai-core.reflection/v1','phase':phase,
            'question_sha256':digest(self.question),'draft_sha256':digest(self.draft),'draft':self.draft}
        if critique is not None:
            envelope.update(critique=critique,critique_sha256=digest(critique))
        return self.body(messages=[{'role':'user','content':self.question}],
            ai_core_inference=dict(self.support(),purpose=phase),ai_core_reflection=envelope)

    def verify_receipt(self,headers,body):
        receipt=json.loads(headers['X-AI-Core-Inference-Reflection'])
        self.assertEqual(receipt['schema'],'gace.ai-core.reflection-observation/v1')
        self.assertEqual(receipt['question_sha256'],body['ai_core_reflection']['question_sha256'])
        self.assertEqual(receipt['draft_sha256'],body['ai_core_reflection']['draft_sha256'])
        self.assertIs(receipt['gate_single_dispatch_observed'],True)
        self.assertIs(receipt['semantic_verified'],False)
        self.assertIs(receipt['formal_acceptance_claimed'],False)
        self.assertIs(receipt['model_self_correction_verified'],False)
        self.assertNotIn('PRIVATE_DRAFT_SENTINEL',json.dumps(receipt))
        self.assertNotIn('X-AI-Core-Inference-Audit',headers)
        return receipt

    def test_self_check_actual_verdict_one_dispatch_and_original_bounds(self):
        self.configure('mimo9b')
        self.mock_backend('CRITIQUE[1] STEP=tools; WHY=question forbids; IMPACT=constraint\nVERDICT: CONTRADICTION_FOUND\n- Tool use CONTRADICTS the question')
        body=self.phase_body('self_check')
        code,_,raw=self.call('/v1/chat/completions/input_tokens',body)
        self.assertEqual(code,200,raw)
        self.assertEqual(json.loads(raw)['ai_core_reflection']['dispatch_status'],'NOT_EXECUTED')
        code,headers,raw=self.call('/v1/chat/completions',body)
        self.assertEqual(code,200,raw)
        receipt=self.verify_receipt(headers,body)
        self.assertEqual(receipt['model_reported_verdict'],'CONTRADICTION_FOUND')
        self.assertGreater(receipt['candidate_issue_count'],0)
        self.assertGreater(receipt['deterministic_issue_count'],0)
        self.assertEqual([p for p,_ in self.fixture.backend_requests],['/v1/chat/completions/input_tokens','/v1/chat/completions/input_tokens','/v1/chat/completions'])
        for _,payload in self.fixture.backend_requests:
            self.assertNotIn('ai_core_reflection',payload)
            self.assertIs(payload['cache_prompt'],False)
            self.assertIn(self.question,payload['messages'][-1]['content'])
            self.assertIn(self.draft,payload['messages'][-1]['content'])
        self.assertEqual(self.coord.active['mimo9b'],0)

    def test_revision_deterministic_issue_reaudits_real_candidate(self):
        self.configure('mimo9b'); self.mock_backend('No.')
        body=self.phase_body('revision')
        code,headers,raw=self.call('/v1/chat/completions',body)
        self.assertEqual(code,200,raw)
        receipt=self.verify_receipt(headers,body)
        self.assertGreater(receipt['deterministic_issue_count'],0)
        self.assertEqual(receipt['candidate_audit_status'],'NO_CANDIDATE_ISSUES_NOT_VERIFIED')
        self.assertEqual(receipt['candidate_issue_count'],0)
        self.assertIn('CONTRADICTIONS TO RESOLVE',self.fixture.backend_requests[-1][1]['messages'][-1]['content'])
        self.assertEqual(sum(p=='/v1/chat/completions' for p,_ in self.fixture.backend_requests),1)

    def test_mixed_provider_error_cannot_issue_reflection_receipt(self):
        for phase,answer in (('self_check','VERDICT: NO_CONTRADICTION'),('revision','No.')):
            with self.subTest(phase=phase):
                self.configure('mimo9b');self.mock_backend(answer,mixed_error=True)
                status,headers,raw=self.call('/v1/chat/completions',self.phase_body(phase))
                self.assertEqual(status,502,raw)
                self.assertEqual(json.loads(raw),{'error':{'code':'UPSTREAM_COMPLETION_CONTRACT_INVALID'}})
                self.assertNotIn('X-AI-Core-Inference-Reflection',headers)
                self.assertNotIn(b'PRIVATE_PROVIDER_JSON_ERROR',raw)
                self.assertEqual([p for p,_ in self.fixture.backend_requests],['/v1/chat/completions/input_tokens','/v1/chat/completions'])
                self.assertEqual(self.coord.orphaned,set());self.assertEqual(self.coord.active['mimo9b'],0)

    def test_revision_requires_concrete_candidate_and_hash(self):
        self.configure('mimo9b'); self.mock_backend('Yes.')
        self.question='Is water wet?'; self.draft='Yes.'
        for critique in (None,'VERDICT: CONTRADICTION_FOUND','VERDICT: NO_CONTRADICTION','no structured verdict'):
            code,_,raw=self.call('/v1/chat/completions',self.phase_body('revision',critique))
            self.assertEqual(code,422,raw)
            self.assertEqual(json.loads(raw)['error']['code'],'REFLECTION_REVISION_NO_ISSUE')
        self.assertEqual(self.fixture.backend_requests,[])
        body=self.phase_body('revision','VERDICT: CONTRADICTION_FOUND\n- Claim CONTRADICTS original requirement')
        bad=dict(body,ai_core_reflection=dict(body['ai_core_reflection'],critique_sha256='0'*64))
        code,_,raw=self.call('/v1/chat/completions',bad)
        self.assertEqual(code,422,raw)
        code,headers,raw=self.call('/v1/chat/completions',body)
        self.assertEqual(code,200,raw)
        receipt=self.verify_receipt(headers,body)
        self.assertEqual(receipt['critique_sha256'],body['ai_core_reflection']['critique_sha256'])
        self.assertEqual(receipt['critique_issue_count'],1)
        self.assertEqual(sum(p=='/v1/chat/completions' for p,_ in self.fixture.backend_requests),1)
        self.assertNotIn('VERDICT: CONTRADICTION_FOUND',self.fixture.backend_requests[-1][1]['messages'][-1]['content'])

    def test_ambiguous_self_check_and_unsafe_fields_not_pass(self):
        self.configure('mimo9b'); self.mock_backend('VERDICT: NO_CONTRADICTION\nVERDICT: CONTRADICTION_FOUND')
        body=self.phase_body('self_check')
        code,headers,raw=self.call('/v1/chat/completions',body)
        self.assertEqual(code,200,raw)
        self.assertEqual(self.verify_receipt(headers,body)['model_reported_verdict'],'UNKNOWN')
        self.fixture.backend_requests.clear()
        for bad in (dict(body,tools=[]),dict(body,stream=True),dict(body,cache_prompt=True),
                    dict(body,messages=[{'role':'assistant','content':'old context'},*body['messages']]),
                    dict(body,ai_core_reflection=dict(body['ai_core_reflection'],draft_sha256='0'*64))):
            code,_,raw=self.call('/v1/chat/completions',bad)
            self.assertEqual(code,422,raw)
        self.assertEqual(self.fixture.backend_requests,[])

    def test_auto_reflection_reallocates_original_question_and_preserves_review(self):
        self.configure('mimo9b'); self.mock_backend('VERDICT: NO_CONTRADICTION')
        body=self.phase_body('self_check')
        body['max_tokens']=1024
        body['ai_core_inference']['budget_mode']='auto'
        code,headers,raw=self.call('/v1/chat/completions',body)
        self.assertEqual(code,200,raw)
        receipt=json.loads(headers['X-AI-Core-Inference-Support'])
        self.assertIs(receipt['preserve_for_review'],True)
        self.assertEqual(receipt['reallocation_reason'],'preserve_initial_budget_for_adversarial_review')
        self.assertLessEqual(receipt['reasoning_budget_tokens']+receipt['answer_reserve_tokens'],1024)
        self.assertEqual(receipt['reasoning_budget_status'],'UNCONFIRMED')
        self.assertEqual(receipt['reasoning_budget_tokens'],self.fixture.backend_requests[-1][1]['reasoning_budget_tokens'])
        self.assertIs(self.fixture.backend_requests[-1][1]['cache_prompt'],False)
