"""Real localhost transport fixture: terminal metering is not model quality."""
import json
import time
import unittest
from http.server import BaseHTTPRequestHandler

import test_inference_support_gate as fixture
from runtime.model_gate import observed_provider_metrics


def delta(text='part',usage=None,timings=None):
    item={'choices':[{'delta':{'content':text},'finish_reason':None}]}
    if usage is not None:item['usage']=usage
    if timings is not None:item['timings']=timings
    return item


def stop(**fields):
    return {'choices':[{'delta':{},'finish_reason':'stop'}],**fields}


def usage(pt=3000,ct=20,cached=100,reasoning=7,**extra):
    return {'prompt_tokens':pt,'completion_tokens':ct,'total_tokens':pt+ct,
        'prompt_tokens_details':{'cached_tokens':cached},
        'completion_tokens_details':{'reasoning_tokens':reasoning},**extra}


PARTIAL=delta(usage=usage(ct=4,cached=3,reasoning=1),timings={'cache_n':3,'prompt_ms':99,'predicted_ms':1})


class NativeTerminalMetricTests(unittest.TestCase):
    setUp=fixture.InferenceSupportGateTests.setUp
    tearDown=fixture.InferenceSupportGateTests.tearDown
    configure=fixture.InferenceSupportGateTests.configure
    body=fixture.InferenceSupportGateTests.body
    support=fixture.InferenceSupportGateTests.support
    call=fixture.InferenceSupportGateTests.call

    def provider(self,events,nonstream=None,simulate_timing=True):
        observed=self.fixture.backend_requests
        class Backend(BaseHTTPRequestHandler):
            def log_message(self,*_):pass
            def do_GET(self):
                self.send_response(200);self.end_headers()
                self.wfile.write(b'{"default_generation_settings":{"n_ctx":8192},"total_slots":1}')
            def do_POST(self):
                body=json.loads(self.rfile.read(int(self.headers['Content-Length'])));observed.append((self.path,body))
                ctype='application/json'
                if self.path=='/v1/chat/completions/input_tokens':raw=b'{"input_tokens":3000}'
                elif body.get('stream'):
                    raw=b''.join(b'data: '+json.dumps(x).encode()+b'\n\n' for x in events)+b'data: [DONE]\n\n';ctype='text/event-stream'
                else:raw=json.dumps(nonstream).encode()
                # Synthetic positive timings must fit the fixture wall time.
                # Intentionally contradictory measurements opt out.
                if simulate_timing and self.path!='/v1/chat/completions/input_tokens':
                    rows=events if body.get('stream') else [nonstream]
                    timings=[x.get('timings',{}) for x in rows if isinstance(x,dict) and isinstance(x.get('timings'),dict)]
                    def bounded_max(k):
                        return max((v for row in timings for v in [row.get(k)] if type(v) in (int,float) and 0<=v<=1000),default=0)
                    time.sleep((bounded_max('prompt_ms')+bounded_max('predicted_ms'))/1000)
                self.send_response(200);self.send_header('Content-Type',ctype);self.send_header('Content-Length',str(len(raw)));self.end_headers();self.wfile.write(raw)
        self.fixture.backend.RequestHandlerClass=Backend

    def request(self,stream=True):
        body=self.body(ai_core_inference=self.support(),reasoning_budget_tokens=128,stream=stream)
        if stream:body['stream_options']={'include_usage':True}
        return body

    def sample(self):
        deadline=time.monotonic()+2
        while not self.coord.metric_samples and time.monotonic()<deadline:time.sleep(.005)
        return self.coord.metric_samples[-1]

    def assert_unknown(self,sample):
        for field in ('prompt_tokens','output_tokens','reasoning_tokens','cached_prompt_tokens','backend_prefill_ms','backend_decode_ms'):
            self.assertIsNone(sample[field],field)

    def test_four_native_models_do_not_promote_interim_usage_to_completed_metrics(self):
        for model in ('mimo9b','deepseek4b','qwen38','dasd4b'):
            with self.subTest(model=model):
                self.configure(model)
                if model=='dasd4b':self.coord.specs[model]['native_inference_defaults']={'temperature':1.0,'top_p':1.0,'enable_thinking':True}
                self.provider([PARTIAL,stop()])
                status,_,raw=self.call('/v1/chat/completions',self.request())
                self.assertEqual(status,200,raw);self.assertIn(b'[DONE]',raw)
                sample=self.sample();self.assertIs(sample['success'],True)
                self.assertIsNotNone(sample['first_token_ms']);self.assertIsNotNone(sample['first_generation_ms'])
                self.assert_unknown(sample)
                self.assertIsNone(self.coord.metrics_snapshot()['model_metrics'][model]['effective_output_tps_p50'])

    def test_explicit_invalid_terminal_envelopes_clear_previous_terminal_metrics(self):
        self.configure('mimo9b');self.provider([PARTIAL,stop(usage=usage(),timings={'cache_n':100,'prompt_ms':5,'predicted_ms':6}),{'choices':[],'usage':None,'timings':None}])
        status,_,raw=self.call('/v1/chat/completions',self.request());self.assertEqual(status,200,raw)
        self.assert_unknown(self.sample())

    def test_terminal_usage_and_separate_timing_reports_bound_to_final_stream(self):
        self.configure('mimo9b');self.provider([PARTIAL,stop(),{'choices':[],'usage':usage()},{'choices':[],'timings':{'cache_n':100,'prompt_ms':12.25,'predicted_ms':34.5}}])
        status,_,raw=self.call('/v1/chat/completions',self.request());self.assertEqual(status,200,raw)
        sample=self.sample()
        self.assertEqual(sample['prompt_tokens'],3000);self.assertEqual(sample['output_tokens'],20)
        self.assertEqual(sample['cached_prompt_tokens'],100);self.assertEqual(sample['reasoning_tokens'],7)
        self.assertEqual(sample['backend_prefill_ms'],12.25);self.assertEqual(sample['backend_decode_ms'],34.5)
        self.assertIsNotNone(self.coord.metrics_snapshot()['model_metrics']['mimo9b']['effective_output_tps_p50'])

    def test_null_error_is_a_valid_native_terminal_measurement_all_models(self):
        final={'cache_n':100,'prompt_n':2900,'predicted_n':20,'prompt_ms':5,'predicted_ms':6}
        for model in ('mimo9b','deepseek4b','qwen38','dasd4b'):
            with self.subTest(model=model):
                self.configure(model)
                if model=='dasd4b':
                    self.coord.specs[model]['native_inference_defaults']={'temperature':1.0,'top_p':1.0,'enable_thinking':True}
                self.provider([PARTIAL,stop(error=None,usage=usage(),timings=final),{'error':None,'choices':[]}])
                status,_,raw=self.call('/v1/chat/completions',dict(self.request(),cache_prompt=True))
                self.assertEqual(status,200,raw);self.assertIn(b'[DONE]',raw)
                self.assertIn(b'"error": null',raw)
                row=self.sample()
                self.assertTrue(row['success'])
                for key,value in (('prompt_tokens',3000),('output_tokens',20),('reasoning_tokens',7),
                    ('cached_prompt_tokens',100),('backend_prefill_ms',5),('backend_decode_ms',6)):
                    self.assertEqual(row[key],value,key)
                self.assertEqual(row['native_cache_observation']['status'],'CONSISTENT_REPORTED')
                self.assertIsNotNone(self.coord.metrics_snapshot()['model_metrics'][model]['effective_output_tps_p50'])
                self.assertEqual([x for x,_ in self.fixture.backend_requests].count('/v1/chat/completions'),1)
                self.assertEqual(self.coord.active[model],0)
                self.assertEqual(self.coord.orphaned,set())

    def test_null_error_marker_does_not_erase_terminal_accounting_conflict(self):
        final={'cache_n':100,'prompt_n':2900,'predicted_n':20,'prompt_ms':5,'predicted_ms':6}
        for model in ('mimo9b','deepseek4b','qwen38','dasd4b'):
            with self.subTest(model=model):
                self.configure(model)
                if model=='dasd4b':
                    self.coord.specs[model]['native_inference_defaults']={'temperature':1.0,'top_p':1.0,'enable_thinking':True}
                self.provider([PARTIAL,stop(usage=usage(),timings=final),
                    {'choices':[],'usage':usage(ct=21),'timings':{**final,'predicted_n':21}},
                    {'error':None,'choices':[]},
                    {'choices':[],'usage':usage(),'timings':final}])
                status,_,raw=self.call('/v1/chat/completions',dict(self.request(),cache_prompt=True))
                self.assertEqual(status,200,raw);self.assertIn(b'[DONE]',raw)
                row=self.sample()
                self.assertTrue(row['success'])
                self.assertIsNone(row['output_tokens'])
                self.assertIsNone(row['reasoning_tokens'])
                self.assertEqual(row['native_cache_observation']['status'],'CONTRADICTORY')
                self.assertIsNone(self.coord.metrics_snapshot()['model_metrics'][model]['effective_output_tps_p50'])
                self.assertEqual([x for x,_ in self.fixture.backend_requests].count('/v1/chat/completions'),1)
                self.assertEqual(self.coord.active[model],0)
                self.assertEqual(self.coord.orphaned,set())

    def test_conflicting_counts_and_cache_are_unknown_not_observed_success(self):
        self.configure('qwen38');bad=usage();bad['total_tokens']=1
        self.provider([PARTIAL,stop(usage=bad,timings={'cache_n':100,'prompt_ms':9,'predicted_ms':10})])
        status,_,raw=self.call('/v1/chat/completions',self.request());self.assertEqual(status,200,raw)
        sample=self.sample()
        for field in ('prompt_tokens','output_tokens','reasoning_tokens','cached_prompt_tokens'):self.assertIsNone(sample[field],field)
        self.assertEqual(sample['backend_prefill_ms'],9)
        self.configure('qwen38');self.provider([PARTIAL,stop(),{'choices':[],'usage':usage()},{'choices':[],'timings':{'cache_n':101,'prompt_ms':8.5,'predicted_ms':9.5}}])
        status,_,raw=self.call('/v1/chat/completions',self.request());self.assertEqual(status,200,raw)
        sample=self.sample();self.assertEqual(sample['prompt_tokens'],3000);self.assertIsNone(sample['cached_prompt_tokens'])
        # A later timing-only report with no cache_n must not restore a
        # previously contradicted cache observation from the same suffix.
        self.configure('qwen38');self.provider([stop(),{'choices':[],'usage':usage()},
            {'choices':[],'timings':{'cache_n':101,'prompt_ms':8.5}},
            {'choices':[],'timings':{'predicted_ms':9.5}}])
        status,_,raw=self.call('/v1/chat/completions',self.request());self.assertEqual(status,200,raw)
        self.assertIsNone(self.sample()['cached_prompt_tokens'])

    def test_later_generation_invalidates_premature_finish_metrics(self):
        self.configure('mimo9b');self.provider([PARTIAL,stop(usage=usage(),timings={'cache_n':100,'prompt_ms':9,'predicted_ms':10}),delta('late'),stop()])
        status,_,raw=self.call('/v1/chat/completions',self.request());self.assertEqual(status,200,raw)
        self.assert_unknown(self.sample())
        self.configure('mimo9b');self.provider([stop(usage=usage()),
            {'choices':[{'delta':{'content':'late final'},'finish_reason':'stop'}]}])
        status,_,raw=self.call('/v1/chat/completions',self.request());self.assertEqual(status,200,raw)
        self.assert_unknown(self.sample())
        self.configure('mimo9b');self.provider([PARTIAL,{'choices':[],'timings':{'prompt_ms':8.5,'predicted_ms':9.5}}])
        status,_,raw=self.call('/v1/chat/completions',self.request());self.assertEqual(status,200,raw)
        self.assert_unknown(self.sample())

    def test_conflicting_completed_usage_is_not_speed_or_cache_evidence(self):
        for model in ('mimo9b','deepseek4b','qwen38','dasd4b'):
            with self.subTest(model=model):
                self.configure(model)
                if model=='dasd4b':self.coord.specs[model]['native_inference_defaults']={'temperature':1.0,'top_p':1.0,'enable_thinking':True}
                self.provider([PARTIAL,stop(usage=usage(),timings={'cache_n':100,'prompt_n':2900,'predicted_n':20,'prompt_ms':5,'predicted_ms':6}),
                    {'choices':[],'usage':usage(pt=3001,ct=21,reasoning=8)},
                    {'choices':[],'usage':usage()}])
                status,_,raw=self.call('/v1/chat/completions',dict(self.request(),cache_prompt=True))
                self.assertEqual(status,200,raw);self.assertIn(b'[DONE]',raw)
                row=self.sample();self.assertTrue(row['success']) # transport only
                for key in ('prompt_tokens','output_tokens','reasoning_tokens','cached_prompt_tokens'):
                    self.assertIsNone(row[key],key)
                self.assertEqual(row['native_cache_observation']['status'],'CONTRADICTORY')
                self.assertIsNone(self.coord.metrics_snapshot()['model_metrics'][model]['effective_output_tps_p50'])
                self.assertEqual(self.coord.active[model],0)
                self.assertEqual([p for p,_ in self.fixture.backend_requests],['/v1/chat/completions/input_tokens','/v1/chat/completions'])

    def test_numeric_total_contradiction_is_sticky_for_same_terminal_suffix(self):
        final={'cache_n':100,'prompt_n':2900,'predicted_n':20,'prompt_ms':5,'predicted_ms':6}
        bad=usage();bad['total_tokens']=3021
        for model in ('mimo9b','deepseek4b','qwen38','dasd4b'):
            for preceding_good in (False,True):
                with self.subTest(model=model,preceding_good=preceding_good):
                    self.configure(model)
                    if model=='dasd4b':self.coord.specs[model]['native_inference_defaults']={'temperature':1.0,'top_p':1.0,'enable_thinking':True}
                    events=[PARTIAL,stop(usage=usage() if preceding_good else bad,timings=final)]
                    if preceding_good:events.append({'choices':[],'usage':bad})
                    events.append({'choices':[],'usage':usage(),'timings':final})
                    self.provider(events)
                    status,_,raw=self.call('/v1/chat/completions',dict(self.request(),cache_prompt=True))
                    self.assertEqual(status,200,raw);self.assertIn(b'[DONE]',raw)
                    row=self.sample();self.assertTrue(row['success'])
                    for field in ('prompt_tokens','output_tokens','reasoning_tokens','cached_prompt_tokens'):
                        self.assertIsNone(row[field],field)
                    self.assertEqual(row['backend_prefill_ms'],5);self.assertEqual(row['backend_decode_ms'],6)
                    self.assertEqual(row['native_cache_observation']['status'],'CONTRADICTORY')
                    self.assertIsNone(row['native_cache_observation']['matched_cached_tokens'])
                    self.assertIsNone(self.coord.metrics_snapshot()['model_metrics'][model]['effective_output_tps_p50'])
                    self.assertEqual([p for p,_ in self.fixture.backend_requests],['/v1/chat/completions/input_tokens','/v1/chat/completions'])
                    self.assertEqual(self.coord.active[model],0);self.assertEqual(self.coord.orphaned,set())

    def test_numeric_total_nonstream_contradiction_and_new_generation_reset(self):
        final={'cache_n':100,'prompt_n':2900,'predicted_n':20,'prompt_ms':5,'predicted_ms':6}
        bad=usage();bad['total_tokens']=3021
        self.configure('deepseek4b')
        self.provider([],{'choices':[{'message':{'content':'ok'},'finish_reason':'stop'}],'usage':bad,'timings':final})
        status,headers,raw=self.call('/v1/chat/completions',dict(self.request(False),cache_prompt=True))
        self.assertEqual(status,200,raw)
        observation=json.loads(headers['X-AI-Core-Native-Cache'])
        self.assertEqual(observation['status'],'CONTRADICTORY')
        self.assertIsNone(observation['matched_cached_tokens'])
        self.assertEqual(self.sample()['native_cache_observation'],observation)
        self.configure('mimo9b')
        self.provider([stop(usage=bad,timings=final),delta('late'),stop(usage=usage(),timings=final)])
        status,_,raw=self.call('/v1/chat/completions',dict(self.request(),cache_prompt=True))
        self.assertEqual(status,200,raw);self.assertIn(b'[DONE]',raw)
        row=self.sample();self.assertEqual(row['output_tokens'],20)
        self.assertEqual(row['native_cache_observation']['status'],'CONSISTENT_REPORTED')

    def test_conflicting_terminal_timing_counters_cannot_be_rehabilitated(self):
        self.configure('mimo9b')
        first={'cache_n':100,'prompt_n':2900,'predicted_n':20,'prompt_ms':5,'predicted_ms':6}
        changed={**first,'cache_n':101,'prompt_n':2899,'predicted_n':21,'prompt_ms':7,'predicted_ms':8}
        self.provider([PARTIAL,stop(usage=usage(),timings=first),{'choices':[],'timings':changed},{'choices':[],'timings':first}])
        status,_,raw=self.call('/v1/chat/completions',dict(self.request(),cache_prompt=True))
        self.assertEqual(status,200,raw);self.assertIn(b'[DONE]',raw)
        row=self.sample();self.assertTrue(row['success'])
        self.assertIsNone(row['backend_prefill_ms']);self.assertIsNone(row['backend_decode_ms'])
        self.assertEqual(row['output_tokens'],20) # independently consistent usage
        cache=row['native_cache_observation'];self.assertEqual(cache['status'],'CONTRADICTORY')
        self.assertIsNone(cache['provider_prefill_processed_tokens']);self.assertIsNone(cache['provider_timing_output_tokens'])

    def test_field_local_conflicts_preserve_independent_confirmed_metrics(self):
        timings={'cache_n':100,'prompt_n':2900,'predicted_n':20,'prompt_ms':5,'predicted_ms':6}
        for changed,unknown,known in (
                (usage(ct=21),('output_tokens','reasoning_tokens'),{'prompt_tokens':3000,'backend_prefill_ms':5,'backend_decode_ms':6}),
                (usage(reasoning=8),('reasoning_tokens',),{'prompt_tokens':3000,'output_tokens':20,'cached_prompt_tokens':100,'backend_prefill_ms':5,'backend_decode_ms':6})):
            with self.subTest(changed=changed):
                self.configure('mimo9b');self.provider([PARTIAL,stop(usage=usage(),timings=timings),{'choices':[],'usage':changed}])
                status,_,raw=self.call('/v1/chat/completions',dict(self.request(),cache_prompt=True))
                self.assertEqual(status,200,raw);self.assertIn(b'[DONE]',raw)
                row=self.sample();self.assertTrue(row['success'])
                for key in unknown:self.assertIsNone(row[key],key)
                for key,value in known.items():self.assertEqual(row[key],value,key)

    def test_native_reasoning_aliases_agree_or_remain_unobserved(self):
        timings={'cache_n':100,'prompt_n':2900,'predicted_n':20,'prompt_ms':5,'predicted_ms':6}
        for model in ('mimo9b','deepseek4b','qwen38','dasd4b'):
            for stream in (True,False):
                for mode,expected in (('legacy',7),('agree',7),('conflict',None),('invalid',None),('missing',None)):
                    with self.subTest(model=model,stream=stream,mode=mode):
                        self.configure(model)
                        if model=='dasd4b':self.coord.specs[model]['native_inference_defaults']={'temperature':1.0,'top_p':1.0,'enable_thinking':True}
                        report=usage()
                        if mode in ('legacy','missing'):report.pop('completion_tokens_details')
                        if mode!='missing':report['thinking_tokens']=7 if mode in ('legacy','agree') else 8 if mode=='conflict' else '7'
                        events=[PARTIAL,stop(usage=report,timings=timings)]
                        body={'choices':[{'message':{'content':'ok'},'finish_reason':'stop'}],'usage':report,'timings':timings}
                        self.provider(events,body)
                        status,_,raw=self.call('/v1/chat/completions',dict(self.request(stream),cache_prompt=True))
                        self.assertEqual(status,200,raw)
                        if stream:self.assertIn(b'[DONE]',raw)
                        row=self.sample();self.assertTrue(row['success'])
                        self.assertEqual(row['reasoning_tokens'],expected)
                        self.assertEqual(row['prompt_tokens'],3000);self.assertEqual(row['output_tokens'],20)
                        self.assertEqual(row['native_cache_observation']['status'],'CONSISTENT_REPORTED')
                        self.assertEqual(self.coord.active[model],0)
                        self.assertEqual([p for p,_ in self.fixture.backend_requests],['/v1/chat/completions/input_tokens','/v1/chat/completions'])

    def test_terminal_full_equal_usage_without_optional_details_preserves_same_suffix_observations(self):
        final={'cache_n':100,'prompt_n':2900,'predicted_n':20,'prompt_ms':5,'predicted_ms':6}
        full=usage()
        bare={k:full[k] for k in ('prompt_tokens','completion_tokens','total_tokens')}
        for model in ('mimo9b','deepseek4b','qwen38','dasd4b'):
            for mode in ('omitted','explicit_unknown','not_observed','unknown_then_omitted','conflict_then_omitted','generation_reset'):
                with self.subTest(model=model,mode=mode):
                    self.configure(model)
                    if model=='dasd4b':self.coord.specs[model]['native_inference_defaults']={'temperature':1.0,'top_p':1.0,'enable_thinking':True}
                    last={**bare,'prompt_tokens_details':None,'completion_tokens_details':None} if mode=='explicit_unknown' else bare
                    events=[PARTIAL,stop(usage=bare if mode=='not_observed' else full,timings=final)]
                    if mode=='unknown_then_omitted':
                        events.append({'choices':[],'usage':{**bare,'prompt_tokens_details':None,'completion_tokens_details':None}})
                    if mode=='conflict_then_omitted':
                        events.append({'choices':[],'usage':usage(cached=101,reasoning=8)})
                    if mode=='generation_reset':
                        events.extend([delta('late'),stop(usage=bare,timings=final)])
                    events.append({'choices':[],'usage':last})
                    self.provider(events)
                    status,_,raw=self.call('/v1/chat/completions',dict(self.request(),cache_prompt=True))
                    self.assertEqual(status,200,raw);self.assertIn(b'[DONE]',raw)
                    row=self.sample();self.assertTrue(row['success'])
                    self.assertEqual(row['prompt_tokens'],3000);self.assertEqual(row['output_tokens'],20)
                    self.assertEqual(row['reasoning_tokens'],7 if mode=='omitted' else None)
                    self.assertEqual(row['cached_prompt_tokens'],100 if mode=='omitted' else None)
                    self.assertEqual(row['native_cache_observation']['status'],'CONSISTENT_REPORTED' if mode=='omitted' else 'CONTRADICTORY' if mode=='conflict_then_omitted' else 'INCOMPLETE')
                    self.assertEqual(self.coord.active[model],0);self.assertEqual(self.coord.orphaned,set())
                    self.assertEqual([p for p,_ in self.fixture.backend_requests],['/v1/chat/completions/input_tokens','/v1/chat/completions'])

    def test_explicit_reasoning_alias_conflict_cannot_be_rehabilitated_in_terminal_suffix(self):
        timings={'cache_n':100,'prompt_n':2900,'predicted_n':20,'prompt_ms':5,'predicted_ms':6}
        for model in ('mimo9b','deepseek4b','qwen38','dasd4b'):
            for invalid in (8,'7'):
                with self.subTest(model=model,invalid=invalid):
                    self.configure(model)
                    if model=='dasd4b':self.coord.specs[model]['native_inference_defaults']={'temperature':1.0,'top_p':1.0,'enable_thinking':True}
                    good=usage();bad=usage(thinking_tokens=invalid)
                    self.provider([PARTIAL,stop(usage=good,timings=timings),{'choices':[],'usage':bad},{'choices':[],'usage':good}])
                    status,_,raw=self.call('/v1/chat/completions',dict(self.request(),cache_prompt=True))
                    self.assertEqual(status,200,raw);self.assertIn(b'[DONE]',raw)
                    row=self.sample();self.assertTrue(row['success']);self.assertIsNone(row['reasoning_tokens'])
                    self.assertEqual(row['output_tokens'],20);self.assertEqual(row['cached_prompt_tokens'],100)
                    self.assertEqual(row['native_cache_observation']['status'],'CONSISTENT_REPORTED')
                    self.assertEqual(self.coord.active[model],0);self.assertEqual(self.coord.orphaned,set())

    def test_identical_terminal_duplicates_and_generation_reset_remain_measurable(self):
        final={'cache_n':100,'prompt_n':2900,'predicted_n':20,'prompt_ms':5,'predicted_ms':6}
        for events in ([PARTIAL,stop(usage=usage(),timings=final),{'choices':[],'usage':usage(),'timings':final}],
                       [stop(usage=usage(ct=10),timings={**final,'predicted_n':10}),{'choices':[],'usage':usage(ct=11)},delta('late'),stop(usage=usage(),timings=final)]):
            self.configure('mimo9b');self.provider(events)
            status,_,raw=self.call('/v1/chat/completions',dict(self.request(),cache_prompt=True))
            self.assertEqual(status,200,raw);self.assertIn(b'[DONE]',raw)
            row=self.sample();self.assertEqual(row['output_tokens'],20);self.assertEqual(row['prompt_tokens'],3000)
            self.assertEqual(row['backend_decode_ms'],6);self.assertEqual(row['native_cache_observation']['status'],'CONSISTENT_REPORTED')

    def test_invalid_total_must_not_hide_reported_budget_overrun(self):
        self.configure('mimo9b');bad=usage(pt=8000);bad['total_tokens']=1
        self.provider([stop(usage=bad)])
        status,_,raw=self.call('/v1/chat/completions',self.request());self.assertEqual(status,200,raw)
        self.assertIn(b'LOCAL_CHAT_TOKEN_USAGE_MISMATCH',raw);self.assertNotIn(b'[DONE]',raw)
        self.assertFalse(self.sample()['success'])

    def test_non_boolean_native_cache_intent_rejected_before_tokenization(self):
        for model,client in (('mimo9b','mimo-harness'),('deepseek4b','debug-ai')):
            for route in ('/v1/chat/completions/input_tokens','/v1/chat/completions'):
                self.configure(model)
                status,_,raw=self.call(route,self.body(cache_prompt='false'),**{'X-AI-Core-Client':client})
                self.assertEqual(status,422,raw);self.assertIn(b'NATIVE_DIRECT_CACHE_FLAG_INVALID',raw)
                self.assertEqual(self.fixture.backend_requests,[])

    def test_bare_native_routes_enforce_same_terminal_margin_without_support_envelope(self):
        for model,client in (('mimo9b','mimo-harness'),('deepseek4b','debug-ai')):
            for stream in (True,False):
                with self.subTest(model=model,stream=stream):
                    self.configure(model)
                    # 8192-512=7680 fits only if the measured 32-token margin
                    # is silently discarded. Native preflight owns the margin.
                    bad=usage(pt=7680,ct=20)
                    self.provider([stop(usage=bad)],{'choices':[{'message':{'content':'ok'},'finish_reason':'stop'}],'usage':bad})
                    body=self.body(stream=stream)
                    status,_,raw=self.call('/v1/chat/completions',body,**{'X-AI-Core-Client':client})
                    self.assertEqual(status,200 if stream else 502,raw)
                    self.assertIn(b'LOCAL_CHAT_TOKEN_USAGE_MISMATCH',raw)
                    self.assertNotIn(b'[DONE]',raw)
                    self.assertFalse(self.sample()['success'])
                    self.assertEqual(sum(p=='/v1/chat/completions' for p,_ in self.fixture.backend_requests),1)

    def test_nonstream_inconsistent_usage_and_cache_not_published_as_genuine_metrics(self):
        self.configure('deepseek4b');bad=usage();bad['total_tokens']=1
        self.provider([],{'choices':[{'message':{'content':'ok'},'finish_reason':'stop'}],'usage':bad,'timings':{'cache_n':100,'prompt_ms':1,'predicted_ms':2}})
        status,_,raw=self.call('/v1/chat/completions',self.request(False));self.assertEqual(status,200,raw)
        sample=self.sample();self.assertIsNone(sample['prompt_tokens']);self.assertIsNone(sample['output_tokens']);self.assertIsNone(sample['reasoning_tokens']);self.assertIsNone(sample['cached_prompt_tokens'])
        other=observed_provider_metrics({'usage':usage(),'timings':{'cache_n':101,'prompt_ms':1,'predicted_ms':2}})
        self.assertIsNone(other['cached_prompt_tokens']);self.assertEqual(other['prompt_tokens'],3000)

    def test_native_cache_accounting_noncached_and_reused_same_prompt_no_extra_dispatch(self):
        for intent,cached,processed,expected_status in ((False,0,3000,'CONSISTENT_REPORTED'),
                (True,100,2900,'CONSISTENT_REPORTED'),(False,100,2900,'CONTRADICTORY'),
                (True,100,3000,'CONTRADICTORY')):
            with self.subTest(intent=intent,cached=cached,processed=processed):
                self.configure('mimo9b')
                self.provider([],{'choices':[{'message':{'content':'ok'},'finish_reason':'stop'}],
                    'usage':usage(cached=cached),'timings':{'cache_n':cached,'prompt_n':processed,'predicted_n':20,'prompt_ms':5,'predicted_ms':6}})
                body=dict(self.request(False),cache_prompt=intent)
                status,headers,raw=self.call('/v1/chat/completions',body)
                self.assertEqual(status,200,raw)
                observation=json.loads(headers['X-AI-Core-Native-Cache'])
                self.assertEqual(observation['status'],expected_status)
                self.assertEqual(observation['preflight_input_tokens'],3000)
                self.assertEqual(observation['provider_prefill_processed_tokens'],processed)
                self.assertIsNone(observation['physical_kv_bytes']);self.assertFalse(observation['physical_cache_verified'])
                sample=self.sample();self.assertEqual(sample['native_cache_observation'],observation)
                self.assertEqual(sample['success'],True);self.assertEqual(self.coord.active['mimo9b'],0)
                paths=[p for p,_ in self.fixture.backend_requests]
                self.assertEqual(paths,['/v1/chat/completions/input_tokens','/v1/chat/completions'])
                if expected_status=='CONTRADICTORY':self.assertIsNone(sample['cached_prompt_tokens'])
                else:self.assertEqual(sample['cached_prompt_tokens'],cached)
                snap=self.coord.metrics_snapshot()['model_metrics']['mimo9b']
                self.assertEqual(snap['native_cache_contradictory_samples'],int(expected_status=='CONTRADICTORY'))
                self.assertEqual(snap['native_prefill_processed_tokens_p50'],processed if expected_status=='CONSISTENT_REPORTED' else None)

    def test_stream_cache_off_terminal_positive_conflict_never_rehabilitated(self):
        self.configure('mimo9b')
        self.provider([PARTIAL,stop(),{'choices':[],'usage':usage(cached=100)},
            {'choices':[],'timings':{'cache_n':0,'prompt_n':3000,'predicted_n':20,'prompt_ms':5}},
            {'choices':[],'usage':usage(cached=0),'timings':{'cache_n':0,'prompt_n':3000,'predicted_n':20}}])
        status,headers,raw=self.call('/v1/chat/completions',dict(self.request(),cache_prompt=False))
        self.assertEqual(status,200,raw);self.assertIn(b'[DONE]',raw)
        self.assertNotIn('X-AI-Core-Native-Cache',headers) # finished metrics after streaming headers
        sample=self.sample();self.assertEqual(sample['native_cache_observation']['status'],'CONTRADICTORY')
        self.assertEqual(sample['native_cache_observation']['cache_intent_status'],'OFF_POSITIVE_REPORTED')
        self.assertIsNone(sample['cached_prompt_tokens']);self.assertTrue(sample['success'])
        self.assertEqual(self.coord.active['mimo9b'],0)

    def test_incomplete_provider_cache_accounting_is_not_derived(self):
        self.configure('mimo9b');self.provider([],{'choices':[{'message':{'content':'ok'},'finish_reason':'stop'}],
            'usage':usage(cached=100),'timings':{'cache_n':100,'prompt_ms':10,'predicted_ms':20}})
        status,headers,raw=self.call('/v1/chat/completions',dict(self.request(False),cache_prompt=True))
        self.assertEqual(status,200,raw)
        observation=json.loads(headers['X-AI-Core-Native-Cache']);self.assertEqual(observation['status'],'INCOMPLETE')
        self.assertIsNone(observation['provider_prefill_processed_tokens']);self.assertEqual(observation['matched_cached_tokens'],100)

    def test_only_terminal_metrics_survive_existing_numeric_journal(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as folder:
            self.configure('mimo9b');self.coord.configure_metrics(folder);self.provider([PARTIAL,stop()])
            status,_,raw=self.call('/v1/chat/completions',self.request());self.assertEqual(status,200,raw)
            self.assert_unknown(self.sample())
            journal=Path(folder)/'inference-metrics-v1.json'
            deadline=time.monotonic()+2
            while not journal.exists() and time.monotonic()<deadline:time.sleep(.005)
            saved=json.loads(journal.read_text())['samples'][0]
            self.assert_unknown(saved)
            self.assertNotIn('_provider_cache_n',saved)
            self.assertNotIn('native_cache_observation',saved)
            self.coord.configure_metrics(folder);self.assert_unknown(self.coord.metric_samples[-1])

    def test_reloaded_and_live_impossible_usage_and_timing_stay_unknown(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as folder:
            self.configure('mimo9b');self.coord.configure_metrics(folder)
            self.coord.record_inference('mimo9b',100,True,first_token_ms=30,output_tokens=10,provider_metrics={
                'first_generation_ms':20,'prompt_tokens':100,'reasoning_tokens':5,'cached_prompt_tokens':6,
                'backend_prefill_ms':12.5,'backend_decode_ms':20.0})
            journal=Path(folder)/'inference-metrics-v1.json'
            good=json.loads(journal.read_text())['samples'][0]
            bad={**good,'first_token_ms':150,'first_generation_ms':180,'reasoning_tokens':11,'cached_prompt_tokens':101}
            orphan={**good,'prompt_tokens':None,'output_tokens':None,'reasoning_tokens':2,'cached_prompt_tokens':1}
            order={**good,'first_token_ms':30,'first_generation_ms':40}
            payload={'schema':1,'samples':[good,bad,orphan,order]}
            journal.write_text(json.dumps(payload));old_bytes=journal.read_bytes()
            self.coord.configure_metrics(folder)
            rows=list(self.coord.metric_samples)
            self.assertEqual(len(rows),4);self.assertEqual(rows[0],good)
            self.assertEqual(journal.read_bytes(),old_bytes) # no history rewrite on recovery
            for k in ('first_generation_ms','first_token_ms','reasoning_tokens','cached_prompt_tokens'):
                self.assertIsNone(rows[1][k],k)
            self.assertEqual(rows[1]['output_tokens'],10);self.assertEqual(rows[1]['prompt_tokens'],100)
            self.assertIsNone(rows[2]['reasoning_tokens']);self.assertIsNone(rows[2]['cached_prompt_tokens'])
            self.assertIsNone(rows[3]['first_generation_ms']);self.assertIsNone(rows[3]['first_token_ms'])
            summary=self.coord.metrics_snapshot()['model_metrics']['mimo9b']
            self.assertEqual(summary['first_generation_ms_p95'],20)
            self.assertEqual(summary['stream_first_token_ms_p95'],30)
            self.assertEqual(summary['reasoning_tokens_p95'],5);self.assertEqual(summary['cached_prompt_tokens_p95'],6)
            self.coord.record_inference('mimo9b',100,True,first_token_ms=150,output_tokens=10,provider_metrics={
                'first_generation_ms':180,'prompt_tokens':100,'reasoning_tokens':11,'cached_prompt_tokens':101})
            last=self.coord.metric_samples[-1]
            for k in ('first_generation_ms','first_token_ms','reasoning_tokens','cached_prompt_tokens'):
                self.assertIsNone(last[k],k)
            self.assertEqual(last['output_tokens'],10);self.assertEqual(last['prompt_tokens'],100)

    def test_native_backend_timings_must_fit_observed_request_wall(self):
        import tempfile
        from pathlib import Path
        for model in ('mimo9b','deepseek4b','qwen38','dasd4b'):
            with self.subTest(model=model), tempfile.TemporaryDirectory() as folder:
                self.configure(model)
                self.coord.configure_metrics(folder)
                cases=((90,20,None,None),(102,20,None,20),(50,50.9,50,50.9),(99,None,99,None))
                for p,d,ep,ed in cases:
                    self.coord.record_inference(model,100,True,output_tokens=20,provider_metrics={'prompt_tokens':100,'backend_prefill_ms':p,'backend_decode_ms':d})
                    row=self.coord.metric_samples[-1]
                    self.assertEqual((row['backend_prefill_ms'],row['backend_decode_ms']),(ep,ed))
                    self.assertEqual((row['prompt_tokens'],row['output_tokens']),(100,20))
                journal=Path(folder)/'inference-metrics-v1.json'
                payload=json.loads(journal.read_text())
                payload['samples'][0].update(backend_prefill_ms=90,backend_decode_ms=20)
                journal.write_text(json.dumps(payload)); original=journal.read_bytes()
                self.coord.configure_metrics(folder)
                row=self.coord.metric_samples[0]
                self.assertEqual((row['backend_prefill_ms'],row['backend_decode_ms']),(None,None))
                self.assertEqual(journal.read_bytes(),original)

    def test_native_impossible_backend_timing_wire_preserved_but_sample_unknown(self):
        for model in ('mimo9b','deepseek4b','qwen38','dasd4b'):
            with self.subTest(model=model):
                self.configure(model)
                if model=='dasd4b':self.coord.specs[model]['native_inference_defaults']={'temperature':1.0,'top_p':1.0,'enable_thinking':True}
                self.provider([stop(usage=usage(),timings={'cache_n':100,'prompt_ms':9000,'predicted_ms':9000})],simulate_timing=False)
                status,_,raw=self.call('/v1/chat/completions',self.request())
                self.assertEqual(status,200,raw)
                self.assertIn(b'9000',raw)
                row=self.sample()
                self.assertLess(row['elapsed_ms'],9000)
                self.assertEqual((row['backend_prefill_ms'],row['backend_decode_ms']),(None,None))
                self.assertEqual((row['prompt_tokens'],row['output_tokens']),(3000,20))
                self.assertTrue(row['success'])
                self.assertEqual(self.coord.active[model],0)
