"""HTTP fixture only: explicit new generation, same Gate lease, no physical model."""
import copy
import hashlib
import json
import unittest
from http.server import BaseHTTPRequestHandler
import test_inference_support_gate as fixture
from runtime.model_local_continuation import SCHEMA, transcript_bytes, prepare_visible_continuation


def hash_text(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


class ModelLocalContinuationGateTests(unittest.TestCase):
    setUp=fixture.InferenceSupportGateTests.setUp
    tearDown=fixture.InferenceSupportGateTests.tearDown
    configure=fixture.InferenceSupportGateTests.configure
    body=fixture.InferenceSupportGateTests.body
    support=fixture.InferenceSupportGateTests.support
    call=fixture.InferenceSupportGateTests.call

    def phase(self, projection=False):
        rows=[{'role':'system','content':'  Preserve system requirements exactly.\n'},
              {'role':'user','content':'  Original question, 日本語.\n'},
              {'role':'assistant','content':'OLD_VISIBLE_SENTINEL '+('word '*300)},
              {'role':'user','content':'Keep all conditions.\n'},
              {'role':'assistant','content':'  LATEST_VISIBLE_SENTINEL\n'}]
        tail='  Explicit next question.\n'
        extension={'schema':SCHEMA,'mode':'owner_projection' if projection else 'exact',
                   'transcript_sha256':hashlib.sha256(transcript_bytes(rows)).hexdigest(),
                   'continuation_user':tail,'continuation_sha256':hash_text(tail),
                   'replacements':([{'index':2,'original_sha256':hash_text(rows[2]['content']),'replacement':'Owner-provided shorter old assistant note.'}] if projection else [])}
        return self.body(messages=rows,ai_core_inference=dict(self.support(),purpose='model_local_continuation'),
                         ai_core_continuation=extension,reasoning_budget_tokens=128)

    def mock_provider(self,*,original_count=3000,projected_count=3000,finish='stop',bad_count=False,usage_count=None,usage_total="omitted",usage_cached=None,timing_cached=None,timing_prompt=None,timing_output=None,short_generation=False,fallback_arms=()):
        observed=self.fixture.backend_requests
        coord=self.coord
        model=self.model
        class Backend(BaseHTTPRequestHandler):
            def log_message(self,*_): pass
            def do_GET(self):
                self.send_response(200); self.end_headers()
                self.wfile.write(b'{"default_generation_settings":{"n_ctx":8192},"total_slots":1}')
            def do_POST(self):
                value=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                observed.append((self.path,value))
                orig=(value.get('content')=='rendered-original' if self.path=='/tokenize'
                      else 'OLD_VISIBLE_SENTINEL' in value['messages'][2]['content'])
                arm='original' if orig else 'projected'
                count=original_count if orig else projected_count
                if coord.active[model]!=1:
                    self.send_response(503); self.end_headers(); return
                if self.path=='/v1/chat/completions/input_tokens':
                    if bad_count:
                        self.send_response(503); self.end_headers(); return
                    if arm in fallback_arms:
                        raw=b'{}'
                        self.send_response(404);self.send_header('Content-Length',str(len(raw)));self.end_headers();self.wfile.write(raw);return
                    output={'input_tokens':count}
                elif self.path=='/apply-template':
                    output={'prompt':'rendered-'+arm}
                elif self.path=='/tokenize':
                    output={'tokens':[1]*count}
                else:
                    output={'choices':[{'message':{'content':'VISIBLE_RESPONSE'},'finish_reason':finish}],
                            'usage':{'prompt_tokens':count if usage_count is None else usage_count,'completion_tokens':20}}
                    if usage_total!="omitted":output["usage"]["total_tokens"]=usage_total
                    if usage_cached is not None:output['usage']['prompt_tokens_details']={'cached_tokens':usage_cached}
                    if timing_cached is not None:output['timings']={'cache_n':timing_cached,'prompt_n':count-timing_cached,'predicted_n':20}
                    if timing_prompt is not None:output.setdefault('timings',{})['prompt_n']=timing_prompt
                    if timing_output is not None:output.setdefault('timings',{})['predicted_n']=timing_output
                raw=json.dumps(output).encode()
                length=len(raw)+16 if short_generation and self.path=='/v1/chat/completions' else len(raw)
                self.send_response(200); self.send_header('Content-Type','application/json'); self.send_header('Content-Length',str(length)); self.end_headers(); self.wfile.write(raw)
        self.fixture.backend.RequestHandlerClass=Backend

    def test_exact_transcript_preserved_no_hidden_dispatch(self):
        self.configure('mimo9b'); self.mock_provider()
        body=self.phase(); original=copy.deepcopy(body)
        status,_,raw=self.call('/v1/chat/completions/input_tokens',body)
        self.assertEqual(status,200,raw)
        planned=json.loads(raw)['ai_core_continuation']
        self.assertEqual(planned['dispatch_status'],'NOT_EXECUTED')
        status,headers,raw=self.call('/v1/chat/completions',body)
        self.assertEqual(status,200,raw)
        receipt=json.loads(headers['X-AI-Core-Inference-Continuation'])
        self.assertNotIn('X-AI-Core-Inference-Audit',headers)
        self.assertEqual(receipt['dispatch_status'],'GENERATION_RESPONSE_OBSERVED')
        self.assertEqual(receipt['output_status'],'VISIBLE_STOP')
        self.assertEqual(receipt['visible_output_sha256'],hash_text('VISIBLE_RESPONSE'))
        self.assertEqual(receipt['provider_prompt_tokens_alignment'],'MATCH')
        for key in ('semantic_verified','physical_resume_verified','formal_acceptance_claimed'):
            self.assertIs(receipt[key],False)
        self.assertIs(receipt['protected_turns_exact'],True)
        self.assertEqual(receipt['input_tokens_reduced'],0)
        self.assertEqual(body,original)
        for _,value in self.fixture.backend_requests:
            self.assertEqual(value['messages'],body['messages']+[{'role':'user','content':body['ai_core_continuation']['continuation_user']}])
            self.assertNotIn('ai_core_continuation',value)
            self.assertNotIn('ai_core_inference',value)
            self.assertIs(value['cache_prompt'],False)
        self.assertEqual([p for p,_ in self.fixture.backend_requests],['/v1/chat/completions/input_tokens']*2+['/v1/chat/completions'])
        self.assertNotIn('LATEST_VISIBLE_SENTINEL',json.dumps(receipt))

    def test_measured_projection_restores_full_budget_before_one_generation(self):
        self.configure('mimo9b'); self.mock_provider(original_count=8000,projected_count=3000,finish='length')
        body=self.phase(True)
        status,_,raw=self.call('/v1/chat/completions/input_tokens',body)
        self.assertEqual(status,200,raw)
        plan=json.loads(raw)['ai_core_continuation']
        self.assertEqual(plan['input_tokens_before_projection'],8000)
        self.assertEqual(plan['input_tokens'],3000)
        self.assertEqual(plan['input_tokens_reduced'],5000)
        self.assertEqual(plan['effective_max_tokens'],512)
        self.assertIs(plan['full_request_fits'],True)
        status,headers,raw=self.call('/v1/chat/completions',body)
        self.assertEqual(status,200,raw)
        receipt=json.loads(headers['X-AI-Core-Inference-Continuation'])
        self.assertEqual(receipt['wire_messages_sha256'],plan['wire_messages_sha256'])
        self.assertEqual(receipt['output_status'],'VISIBLE_OUTPUT_LIMIT')
        self.assertEqual(receipt['replacement_count'],1)
        self.assertIs(receipt['semantic_verified'],False)
        self.assertIs(receipt['physical_resume_verified'],False)
        paths=[p for p,_ in self.fixture.backend_requests]
        self.assertEqual(paths,['/v1/chat/completions/input_tokens']*4+['/v1/chat/completions'])
        for index in (0,2):
            self.assertEqual(self.fixture.backend_requests[index][1]['messages'][:-1],body['messages'])
        for index in (1,3,4):
            wire=self.fixture.backend_requests[index][1]['messages']
            for protected in (0,1,3,4): self.assertEqual(wire[protected],body['messages'][protected])
            self.assertEqual(wire[2]['content'],body['ai_core_continuation']['replacements'][0]['replacement'])
        self.assertEqual(self.fixture.backend_requests[-1][1],self.fixture.backend_requests[-2][1])

    def test_projection_rejects_mismatched_native_and_fallback_counts(self):
        # Two exact counts from different API counting paths cannot establish
        # one comparable reduction. No dispatch or repeated inference on drift.
        for arms in (('original',),('projected',)):
            for route in ('/v1/chat/completions/input_tokens','/v1/chat/completions'):
                with self.subTest(arms=arms,route=route):
                    self.configure('mimo9b')
                    self.mock_provider(original_count=8000,projected_count=3000,fallback_arms=arms)
                    body=self.phase(True)
                    status,headers,raw=self.call(route,body)
                    self.assertEqual(status,503,raw)
                    self.assertEqual(json.loads(raw)['error']['code'],'MODEL_LOCAL_CONTINUATION_COUNT_METHOD_CHANGED')
                    self.assertNotIn('X-AI-Core-Inference-Continuation',headers)
                    self.assertNotIn('ai_core_continuation',json.loads(raw))
                    paths=[p for p,_ in self.fixture.backend_requests]
                    expected=['/v1/chat/completions/input_tokens','/apply-template','/tokenize'] if arms==('original',) else ['/v1/chat/completions/input_tokens']
                    expected+=['/v1/chat/completions/input_tokens'] if arms==('original',) else ['/v1/chat/completions/input_tokens','/apply-template','/tokenize']
                    self.assertEqual(paths,expected)
                    self.assertEqual(self.coord.active['mimo9b'],0)
                    self.assertEqual(self.coord.orphaned,set())

    def test_projection_comparable_old_provider_fallback_remains_usable(self):
        self.configure('mimo9b')
        self.mock_provider(original_count=8000,projected_count=3000,fallback_arms=('original','projected'))
        status,headers,raw=self.call('/v1/chat/completions',self.phase(True))
        self.assertEqual(status,200,raw)
        receipt=json.loads(headers['X-AI-Core-Inference-Continuation'])
        self.assertEqual(receipt['input_tokens_before_projection'],8000)
        self.assertEqual(receipt['input_tokens'],3000)
        self.assertEqual(receipt['input_tokens_reduced'],5000)
        self.assertEqual(receipt['provider_prompt_tokens_alignment'],'MATCH')
        self.assertIs(receipt['semantic_verified'],False)
        self.assertIs(receipt['physical_resume_verified'],False)
        self.assertEqual([p for p,_ in self.fixture.backend_requests],
            ['/v1/chat/completions/input_tokens','/apply-template','/tokenize']*2+['/v1/chat/completions'])
        self.assertEqual(self.coord.active['mimo9b'],0)
        self.assertEqual(self.coord.orphaned,set())

    def test_original_fit_and_still_overflow_fail_before_generation(self):
        self.configure('mimo9b'); body=self.phase(True)
        for original,projected,expected in [(3000,1000,'MODEL_LOCAL_CONTINUATION_PROJECTION_NOT_REQUIRED'),(8000,7900,'LOCAL_CHAT_CONTEXT_INSUFFICIENT'),(8000,8100,'LOCAL_CHAT_CONTEXT_INSUFFICIENT'),(7700,7701,'MODEL_LOCAL_CONTINUATION_PROJECTION_NOT_REDUCED')]:
            self.fixture.backend_requests.clear(); self.mock_provider(original_count=original,projected_count=projected)
            status,_,raw=self.call('/v1/chat/completions',body)
            self.assertEqual(status,422,raw); self.assertEqual(json.loads(raw)['error']['code'],expected)
            self.assertNotIn('/v1/chat/completions',[p for p,_ in self.fixture.backend_requests])
        self.fixture.backend_requests.clear(); self.mock_provider(original_count=8000,projected_count=3000,bad_count=True)
        status,_,raw=self.call('/v1/chat/completions',body)
        self.assertEqual(status,503,raw)
        self.assertEqual([p for p,_ in self.fixture.backend_requests],['/v1/chat/completions/input_tokens'])

    def test_exact_overflow_preserves_numeric_refusal_no_generation(self):
        self.configure('mimo9b'); self.mock_provider(original_count=8000)
        for route in ('/v1/chat/completions/input_tokens','/v1/chat/completions'):
            self.fixture.backend_requests.clear()
            status,_,raw=self.call(route,self.phase())
            self.assertEqual(status,422,raw)
            data=json.loads(raw)
            self.assertEqual(data['error']['code'],'LOCAL_CHAT_CONTEXT_INSUFFICIENT')
            self.assertEqual(data['token_budget']['input_tokens'],8000)
            self.assertEqual([p for p,_ in self.fixture.backend_requests],['/v1/chat/completions/input_tokens'])

    def test_rejects_protected_mutation_bad_hashes_hidden_or_tools(self):
        self.configure('mimo9b'); self.mock_provider()
        for index in (0,1,3,4,True):
            bad=self.phase(True); bad['ai_core_continuation']['replacements'][0]['index']=index
            self.assertEqual(self.call('/v1/chat/completions',bad)[0],422)
        bad=self.phase(True); bad['ai_core_continuation']['replacements'][0]['original_sha256']='0'*64
        self.assertEqual(self.call('/v1/chat/completions',bad)[0],422)
        bad=self.phase(True); bad['ai_core_continuation']['replacements'].append(copy.deepcopy(bad['ai_core_continuation']['replacements'][0]))
        self.assertEqual(self.call('/v1/chat/completions',bad)[0],422)
        for field in ('transcript_sha256','continuation_sha256'):
            bad=self.phase(); bad['ai_core_continuation'][field]='0'*64
            self.assertEqual(self.call('/v1/chat/completions',bad)[0],422)
        for key,value in [('tools',[]),('slot_id',0),('cache_prompt',True),('stream',True),('reasoning_content','hidden')]:
            bad=dict(self.phase(),**{key:value})
            self.assertEqual(self.call('/v1/chat/completions',bad)[0],422)
        bad=self.phase(); bad['messages'][2]['reasoning_content']='hidden'
        self.assertEqual(self.call('/v1/chat/completions',bad)[0],422)
        bad=self.phase(); bad['ai_core_inference']['budget_mode']='auto'
        self.assertEqual(self.call('/v1/chat/completions',bad)[0],422)
        bad=self.phase(); del bad['ai_core_continuation']
        self.assertEqual(self.call('/v1/chat/completions',bad)[0],422)
        self.assertEqual(self.fixture.backend_requests,[])

    def test_admission_and_exact_tail_idempotency(self):
        self.configure('mimo9b'); self.mock_provider()
        body=self.phase()
        tail=body['ai_core_continuation']['continuation_user']; body['messages'].append({'role':'user','content':tail})
        body['ai_core_continuation']['transcript_sha256']=hashlib.sha256(transcript_bytes(body['messages'])).hexdigest()
        _,projected,_=prepare_visible_continuation(body['messages'],body['ai_core_continuation'])
        self.assertEqual(projected,body['messages'])
        for model,enabled,headers,status in [('mimo9b',False,{},403),('deepseek4b',True,{},403),('mimo9b',True,{'X-AI-Core-Client':'untrusted'},403),('mimo9b',True,{'Authorization':'Bearer wrong'},401)]:
            self.configure(model,enabled)
            code,_,raw=self.call('/v1/chat/completions',self.phase(),**headers)
            self.assertEqual(code,status,raw)
            self.assertEqual(self.fixture.backend_requests,[])

    def test_explicit_cache_off_positive_provider_report_cannot_admit_continuation_candidate(self):
        for projection in (False,True):
            for usage,timing in ((7,None),(None,7),(7,0),(0,7)):
                with self.subTest(projection=projection,usage=usage,timing=timing):
                    self.configure('mimo9b')
                    self.mock_provider(original_count=8000 if projection else 3000,projected_count=3000,
                                       usage_cached=usage,timing_cached=timing)
                    status,headers,raw=self.call('/v1/chat/completions',self.phase(projection))
                    self.assertEqual(status,502,raw)
                    self.assertEqual(json.loads(raw),{'error':{'code':'MODEL_LOCAL_CONTINUATION_CACHE_OFF_CONTRADICTION'}})
                    self.assertNotIn('X-AI-Core-Inference-Continuation',headers)
                    self.assertNotIn(b'VISIBLE_RESPONSE',raw)
                    self.assertEqual(self.coord.orphaned,set());self.assertEqual(self.coord.active['mimo9b'],0)
                    self.assertEqual([p for p,_ in self.fixture.backend_requests],['/v1/chat/completions/input_tokens']*(2 if projection else 1)+['/v1/chat/completions'])
                    for _,payload in self.fixture.backend_requests:self.assertIs(payload['cache_prompt'],False)

    def test_explicit_zero_or_missing_cache_reports_remain_nonproof_visible_results(self):
        for usage,timing in ((None,None),(0,None),(None,0),(0,0)):
            with self.subTest(usage=usage,timing=timing):
                self.configure('mimo9b');self.mock_provider(usage_cached=usage,timing_cached=timing)
                status,headers,raw=self.call('/v1/chat/completions',self.phase())
                self.assertEqual(status,200,raw)
                receipt=json.loads(headers['X-AI-Core-Inference-Continuation'])
                self.assertEqual(receipt['output_status'],'VISIBLE_STOP')
                self.assertFalse(receipt['physical_resume_verified']);self.assertFalse(receipt['semantic_verified'])
                self.assertEqual(self.coord.orphaned,set())

    def test_truncated_positive_cache_report_remains_unknown_and_reserved(self):
        self.configure('mimo9b');self.mock_provider(usage_cached=7,short_generation=True)
        status,headers,raw=self.call('/v1/chat/completions',self.phase())
        self.assertEqual(status,502,raw)
        self.assertEqual(json.loads(raw),{'error':{'code':'UPSTREAM_HTTP_FRAMING_INCOMPLETE'},
                                         'generation_outcome':'UNKNOWN','backend_slot_status':'RECOVERY_PENDING'})
        self.assertNotIn('X-AI-Core-Inference-Continuation',headers)
        self.assertEqual(self.coord.orphaned,{'mimo9b'});self.assertEqual(self.coord.active['mimo9b'],0)
        self.assertEqual([p for p,_ in self.fixture.backend_requests],['/v1/chat/completions/input_tokens','/v1/chat/completions'])

    def test_provider_count_mismatch_is_observed_not_proof(self):
        self.configure('mimo9b'); self.mock_provider(usage_count=3100)
        status,h,raw=self.call('/v1/chat/completions',self.phase())
        self.assertEqual(status,200,raw)
        receipt=json.loads(h['X-AI-Core-Inference-Continuation'])
        self.assertEqual(receipt['provider_prompt_tokens_alignment'],'MISMATCH')
        self.assertIs(receipt['semantic_verified'],False)

    def test_explicit_total_accounting_contradiction_never_admits_continuation(self):
        for projection in (False,True):
            for total in (0,3021,3019,True,None,"3020"):
                with self.subTest(projection=projection,total=total):
                    self.configure('mimo9b')
                    self.mock_provider(original_count=8000 if projection else 3000,projected_count=3000,usage_total=total)
                    status,headers,raw=self.call('/v1/chat/completions',self.phase(projection))
                    self.assertEqual(status,502,raw)
                    self.assertEqual(json.loads(raw),{'error':{'code':'MODEL_LOCAL_CONTINUATION_TOKEN_ACCOUNTING_CONTRADICTION'}})
                    self.assertNotIn('X-AI-Core-Inference-Continuation',headers)
                    self.assertNotIn(b'VISIBLE_RESPONSE',raw)
                    self.assertEqual(self.coord.orphaned,set());self.assertEqual(self.coord.active['mimo9b'],0)
                    self.assertEqual([p for p,_ in self.fixture.backend_requests],['/v1/chat/completions/input_tokens']*(2 if projection else 1)+['/v1/chat/completions'])

    def test_omitted_or_coherent_total_preserves_existing_continuation(self):
        for total in ("omitted",3020):
            with self.subTest(total=total):
                self.configure('mimo9b');self.mock_provider(usage_total=total)
                status,headers,raw=self.call('/v1/chat/completions',self.phase())
                self.assertEqual(status,200,raw)
                receipt=json.loads(headers['X-AI-Core-Inference-Continuation'])
                self.assertEqual(receipt['provider_prompt_tokens_alignment'],'MATCH')
                self.assertEqual(receipt['output_status'],'VISIBLE_STOP')
                self.assertFalse(receipt['semantic_verified']);self.assertFalse(receipt['physical_resume_verified'])


    def test_explicit_provider_partition_or_decode_conflict_cannot_admit_visible_continuation(self):
        cases=({'timing_output':19},{'usage_cached':0,'timing_cached':0,'timing_prompt':2999},
               {'usage_cached':0,'timing_cached':0,'timing_prompt':0})
        for projection in (False,True):
            for options in cases:
                with self.subTest(projection=projection,options=options):
                    self.configure('mimo9b')
                    self.mock_provider(original_count=8000 if projection else 3000,projected_count=3000,**options)
                    body=self.phase(projection)
                    status,headers,raw=self.call('/v1/chat/completions',body)
                    self.assertEqual(status,502,raw)
                    self.assertEqual(json.loads(raw),{'error':{'code':'MODEL_LOCAL_CONTINUATION_NATIVE_ACCOUNTING_CONTRADICTION'}})
                    self.assertNotIn('X-AI-Core-Inference-Continuation',headers)
                    self.assertNotIn(b'VISIBLE_RESPONSE',raw)
                    self.assertEqual(self.coord.active['mimo9b'],0)
                    self.assertEqual(self.coord.orphaned,set())
                    self.assertEqual(self.coord.driver.ops,[])
                    self.assertEqual([p for p,_ in self.fixture.backend_requests],
                      ['/v1/chat/completions/input_tokens']*(2 if projection else 1)+['/v1/chat/completions'])

    def test_incomplete_or_coherent_native_partition_and_decode_remain_visible_nonproof(self):
        for options in ({'timing_prompt':3000},{'timing_output':20},
                        {'usage_cached':0,'timing_cached':0,'timing_prompt':3000,'timing_output':20}):
            with self.subTest(options=options):
                self.configure('mimo9b');self.mock_provider(**options)
                status,headers,raw=self.call('/v1/chat/completions',self.phase())
                self.assertEqual(status,200,raw)
                receipt=json.loads(headers['X-AI-Core-Inference-Continuation'])
                self.assertEqual(receipt['output_status'],'VISIBLE_STOP')
                self.assertIs(receipt['physical_resume_verified'],False)
                self.assertIs(receipt['semantic_verified'],False)

    def test_truncated_native_accounting_conflict_stays_unknown_not_known_refusal(self):
        self.configure('mimo9b');self.mock_provider(timing_output=19,short_generation=True)
        status,headers,raw=self.call('/v1/chat/completions',self.phase())
        self.assertEqual(status,502,raw)
        self.assertEqual(json.loads(raw),{'error':{'code':'UPSTREAM_HTTP_FRAMING_INCOMPLETE'},
            'generation_outcome':'UNKNOWN','backend_slot_status':'RECOVERY_PENDING'})
        self.assertNotIn('X-AI-Core-Inference-Continuation',headers)
        self.assertEqual(self.coord.orphaned,{'mimo9b'})
        self.assertEqual(self.coord.active['mimo9b'],0)
        self.assertEqual([p for p,_ in self.fixture.backend_requests],['/v1/chat/completions/input_tokens','/v1/chat/completions'])

    def test_ordinary_native_request_still_observes_timing_conflict_without_continuation_refusal(self):
        self.configure('mimo9b');self.mock_provider(timing_output=19)
        body=self.phase()
        body.pop('ai_core_continuation')
        body['ai_core_inference']['purpose']='qualification'
        status,headers,raw=self.call('/v1/chat/completions',body)
        self.assertEqual(status,200,raw)
        self.assertNotIn('X-AI-Core-Inference-Continuation',headers)
        cache=json.loads(headers['X-AI-Core-Native-Cache'])
        self.assertEqual(cache['decode_counter_status'],'MISMATCH')
        self.assertEqual(cache['status'],'CONTRADICTORY')
        self.assertEqual(self.coord.active['mimo9b'],0)
