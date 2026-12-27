"""Actual local Core HTTP fixture, no physical model."""
import copy,hashlib,json,unittest,tempfile,contextlib,io
from pathlib import Path
import test_model_local_continuation_gate as base
from scripts import evaluate_model_local_continuation_receipts as e
from runtime.model_local_continuation import prepare_visible_continuation
class Test(unittest.TestCase):
 setUp=base.ModelLocalContinuationGateTests.setUp
 tearDown=base.ModelLocalContinuationGateTests.tearDown
 configure=base.ModelLocalContinuationGateTests.configure
 body=base.ModelLocalContinuationGateTests.body
 support=base.ModelLocalContinuationGateTests.support
 call=base.ModelLocalContinuationGateTests.call
 phase=base.ModelLocalContinuationGateTests.phase
 mock_provider=base.ModelLocalContinuationGateTests.mock_provider
 def actual_pair(self,projection=False,finish='stop',usage_count=None):
  self.configure('mimo9b');self.mock_provider(original_count=8000 if projection else 3000,projected_count=3000,finish=finish,usage_count=usage_count)
  request=self.phase(projection)
  _,_,anchor=prepare_visible_continuation(request['messages'],request['ai_core_continuation'])
  p,_,pre=self.call('/v1/chat/completions/input_tokens',request);self.assertEqual(p,200,pre)
  status,h,raw=self.call('/v1/chat/completions',request);self.assertEqual(status,200,raw)
  response=json.loads(raw);choice=response['choices'][0];content=choice['message']['content']
  return {'schema':e.PAIR,'anchor':{k:anchor[k] for k in e.ANCHORS},'preflight':{'http_status':p,'body':json.loads(pre)},'generation':{'http_status':status,'continuation':json.loads(h['X-AI-Core-Inference-Continuation']),'support':json.loads(h['X-AI-Core-Inference-Support']),'local_budget':json.loads(h['X-AI-Core-Local-Token-Budget']),'native_cache':json.loads(h['X-AI-Core-Native-Cache']),'usage':response['usage'],'visible_output_sha256':hashlib.sha256(content.encode()).hexdigest(),'finish_reason':choice['finish_reason']}}
 def test_exact_actual_pair(self):
  pair=self.actual_pair();z=e.observe(pair);self.assertEqual(z['measured_input_tokens_reduced'],0);self.assertIsNone(z['speed_ratio']);self.assertFalse(z['quality_or_semantic_verified']);self.assertFalse(z['formal_acceptance_claimed']);self.assertNotIn('VISIBLE_RESPONSE',json.dumps(z));self.assertEqual(self.coord.active['mimo9b'],0)
 def test_actual_projection_full_capacity_not_completed(self):
  p=self.actual_pair(True,'length');z=e.observe(p);self.assertEqual(z['measured_input_tokens_reduced'],5000);self.assertEqual(z['requested_max_tokens'],512);self.assertEqual(z['visible_output_status'],'VISIBLE_OUTPUT_LIMIT');self.assertFalse(z['physical_resume_verified']);self.assertIsNone(z['speed_ratio'])
 def test_actual_provider_mismatch_no_qualified_pair(self):
  p=self.actual_pair(usage_count=3100)
  with self.assertRaisesRegex(ValueError,'PROVIDER_PROMPT_OR_COMPLETION_MISMATCH'):e.observe(p)
 def test_mutated_pair_controls(self):
  p=self.actual_pair(True)
  for fn,expected in ((lambda q:q['generation']['continuation'].update(input_tokens=2999),'RECEIPT_DRIFT'),(lambda q:q['anchor'].update(wire_messages_sha256='f'*64),'ANCHOR_MISMATCH'),(lambda q:q['generation']['usage'].update(total_tokens=1),'TOTAL_TOKEN_CONTRADICTION'),(lambda q:q['generation']['usage'].update(total_tokens=True),'TOTAL_TOKEN_CONTRADICTION'),(lambda q:q['generation']['support'].update(context_tokens=8191),'SUPPORT_BINDING_MISMATCH'),(lambda q:q['generation']['local_budget'].update(effective_max_tokens=500),'LOCAL_BUDGET_MISMATCH'),(lambda q:q['generation']['native_cache'].update(provider_usage_cached_tokens=2),'CACHE_ACCOUNTING_CONTRADICTION'),(lambda q:q['generation'].update(visible_output_sha256='a'*64),'OUTPUT_BINDING_MISMATCH'),(lambda q:q['generation'].update(http_status=502),'GENERATION_NOT_OBSERVED')):
   with self.subTest(expected=expected):
    q=copy.deepcopy(p);fn(q)
    with self.assertRaisesRegex(ValueError,expected):e.observe(q)
  p['generation']['usage']['total_tokens']=3020
  self.assertEqual(e.observe(p)['provider_total_tokens'],3020)
 def test_internal_projection_arithmetic_controls(self):
  p=self.actual_pair(True)
  for vals,expected in (({'input_tokens_before_projection':3000,'input_tokens_reduced':0},'PROJECTION_NOT_REQUIRED'),({'input_tokens_before_projection':5000,'input_tokens_reduced':2000},'PROJECTION_NOT_REQUIRED'),({'input_tokens_reduced':1},'ARITHMETIC_INVALID'),({'effective_max_tokens':500},'ARITHMETIC_INVALID')):
   q=copy.deepcopy(p);q['preflight']['body']['ai_core_continuation'].update(vals);q['generation']['continuation'].update(vals)
   with self.assertRaisesRegex(ValueError,expected):e.observe(q)
 def test_cli_content_free_failure_and_duplicate_key(self):
  p=self.actual_pair()
  with tempfile.TemporaryDirectory() as tmp:
   f=Path(tmp)/'pair.json'
   for raw in (b'{"schema":1,"schema":2}',b'{"schema":NaN}',json.dumps({**p,'raw_output':'HIDDEN_SENTINEL'}).encode()):
    f.write_bytes(raw);out=io.StringIO()
    with contextlib.redirect_stdout(out):self.assertEqual(e.main([str(f)]),3)
    z=json.loads(out.getvalue());self.assertEqual(z['result'],'RECEIPT_PAIR_UNVERIFIED_NO_RETRY');self.assertNotIn('HIDDEN_SENTINEL',out.getvalue());self.assertFalse(z['retry_authorized'])
   f.write_text(json.dumps(p));out=io.StringIO()
   with contextlib.redirect_stdout(out):self.assertEqual(e.main([str(f)]),0)
   self.assertNotIn('VISIBLE_RESPONSE',out.getvalue());self.assertEqual(json.loads(out.getvalue())['measured_input_tokens'],3000)
if __name__=='__main__':unittest.main()
