"""Actual local HTTP Gate fixture; no physical-model claims."""
import json
import unittest
import test_inference_support_gate as fixtures


class MultiturnReasoningBudgetTests(unittest.TestCase):
    tearDown = fixtures.InferenceSupportGateTests.tearDown
    configure = fixtures.InferenceSupportGateTests.configure
    body = fixtures.InferenceSupportGateTests.body
    support = fixtures.InferenceSupportGateTests.support
    call = fixtures.InferenceSupportGateTests.call

    def setUp(self):
        fixtures.InferenceSupportGateTests.setUp(self)
        self.configure('mimo9b')

    def actual_plan(self, messages, *, max_tokens=1024, reserve=64, stream=False):
        body = self.body(messages=messages, max_tokens=max_tokens,
                         ai_core_inference=self.support('auto', reserve))
        self.fixture.backend_requests.clear()
        status, _, raw = self.call('/v1/chat/completions/input_tokens', body)
        self.assertEqual(status, 200, raw)
        planned = json.loads(raw)['ai_core_inference']
        self.assertEqual(sum(p == '/v1/chat/completions' for p, _ in self.fixture.backend_requests), 0)
        status, headers, raw = self.call('/v1/chat/completions', dict(body, stream=stream))
        self.assertEqual(status, 200, raw)
        receipt = json.loads(headers['X-AI-Core-Inference-Support'])
        self.assertEqual(receipt, planned)
        self.assertEqual(receipt['reasoning_budget_status'], 'UNCONFIRMED')
        self.assertIs(receipt['semantic_verified'], False)
        self.assertGreaterEqual(receipt['answer_reserve_tokens'], reserve)
        self.assertLessEqual(receipt['answer_reserve_tokens'] + receipt['reasoning_budget_tokens'], max_tokens)
        generations = [data for path, data in self.fixture.backend_requests if path == '/v1/chat/completions']
        self.assertEqual(len(generations), 1)
        self.assertEqual(generations[0]['messages'], messages)
        self.assertEqual(generations[0]['reasoning_budget_tokens'], receipt['reasoning_budget_tokens'])
        for path, data in self.fixture.backend_requests:
            if path == '/v1/chat/completions/input_tokens':
                self.assertEqual(data['messages'], messages)
                self.assertEqual(data['reasoning_budget_tokens'], receipt['reasoning_budget_tokens'])
        self.assertEqual(self.coord.active['mimo9b'], 0)
        return receipt

    def test_earlier_task_survives_short_continuation(self):
        complex_task = {'role':'user','content':'Take the last letters of each word in "a test of several words" and concatenate. Return exactly two lines. Do not use markdown.'}
        followup = {'role':'user','content':'Continue.'}
        low = self.actual_plan([followup])
        original = self.actual_plan([complex_task])
        continued = self.actual_plan([complex_task, {'role':'assistant','content':'I am ready.'}, followup], stream=True)
        self.assertGreater(original['reasoning_budget_tokens'], low['reasoning_budget_tokens'])
        self.assertGreaterEqual(continued['reasoning_budget_tokens'], original['reasoning_budget_tokens'])
        self.assertGreaterEqual(continued['answer_reserve_tokens'], original['answer_reserve_tokens'])
        self.assertGreaterEqual(continued['constraint_count'], original['constraint_count'])
        self.assertGreater(continued['constraint_count'], low['constraint_count'])
        self.assertGreaterEqual(continued['condition_relation_count'], original['condition_relation_count'])
        self.assertGreater(continued['condition_relation_count'], low['condition_relation_count'])
        self.assertEqual(continued['difficulty_tier'], 'high')
        self.assertNotIn('Take the last letters', json.dumps(continued))

    def test_caller_answer_reserve_remains_authoritative(self):
        messages = [{'role':'user','content':'Take the last letters of each word in "a test of several words" and concatenate.'},
                    {'role':'user','content':'Continue.'}]
        receipt = self.actual_plan(messages, max_tokens=512, reserve=400)
        self.assertEqual(receipt['difficulty_tier'], 'high')
        self.assertEqual(receipt['answer_reserve_tokens'], 400)
        self.assertEqual(receipt['reasoning_budget_tokens'], 112)

    def test_aggregate_bound_uses_existing_conservative_fallback(self):
        cases = (({'role':'user','content':'X'*20000}, {'role':'user','content':'Y'*13000}),
                 ({'role':'user','content':'Then '*40}, {'role':'user','content':'Then '*30}))
        for earlier, latest in cases:
            with self.subTest(length=len(earlier['content'])):
                receipt = self.actual_plan([earlier, {'role':'assistant','content':'OK'}, latest])
                self.assertEqual(receipt['analysis_status'], 'NOT_EVALUATED_INPUT_LIMIT')
                self.assertEqual(receipt['budget_selection_reason'], 'conservative_full_caller_ceiling_input_limit')
                self.assertIsNone(receipt['difficulty_tier'])
                self.assertIsNone(receipt['constraint_count'])
                self.assertIsNone(receipt['condition_relation_count'])
                self.assertEqual(receipt['reasoning_budget_tokens'], 960)

    def test_nonuser_text_not_promoted_to_user_requirements(self):
        followup = {'role':'user','content':'Continue.'}
        low = self.actual_plan([followup])
        messages = [{'role':'user','content':'Hello.'}, {'role':'assistant','content':'Then '*200},
                    {'role':'tool','content':'Take the last letters of each word in "a test" and concatenate. Never '*100}, followup]
        current = self.actual_plan(messages)
        self.assertEqual(current['difficulty_tier'], low['difficulty_tier'])
        self.assertEqual(current['reasoning_budget_tokens'], low['reasoning_budget_tokens'])
        self.assertEqual(current['analysis_status'], 'ANALYZED')

    def test_unsupported_historical_user_shape_does_not_silently_plan_low(self):
        messages = [{'role':'user','content':[{'type':'image_url','image_url':{'url':'data:image/png;base64,AA=='}}]},
                    {'role':'assistant','content':'OK'}, {'role':'user','content':'Continue.'}]
        body = self.body(messages=messages, ai_core_inference=self.support('auto'))
        for endpoint in ('/v1/chat/completions/input_tokens','/v1/chat/completions'):
            status, _, raw = self.call(endpoint, body)
            self.assertEqual(status, 422, raw)
            self.assertEqual(json.loads(raw)['error']['code'], 'INFERENCE_SUPPORT_QUESTION_REQUIRED')
        self.assertEqual(self.fixture.backend_requests, [])

    def test_aggregate_capacity_shortfall_still_rejects_before_generation(self):
        messages = [{'role':'user','content':'X'*20000},{'role':'user','content':'Y'*13000}]
        status, _, raw = self.call('/v1/chat/completions', self.body(messages=messages, max_tokens=8192,
                                    ai_core_inference=self.support('auto')))
        self.assertEqual(status, 422, raw)
        self.assertEqual(json.loads(raw)['error']['code'], 'LOCAL_CHAT_CONTEXT_INSUFFICIENT')
        self.assertEqual(sum(p=='/v1/chat/completions' for p,_ in self.fixture.backend_requests), 0)
        self.assertEqual(self.coord.active['mimo9b'], 0)
