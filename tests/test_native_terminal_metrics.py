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

    def provider(self,events,nonstream=None):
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

    def test_invalid_total_must_not_hide_reported_budget_overrun(self):
        self.configure('mimo9b');bad=usage(pt=8000);bad['total_tokens']=1
        self.provider([stop(usage=bad)])
        status,_,raw=self.call('/v1/chat/completions',self.request());self.assertEqual(status,200,raw)
        self.assertIn(b'LOCAL_CHAT_TOKEN_USAGE_MISMATCH',raw);self.assertNotIn(b'[DONE]',raw)
        self.assertFalse(self.sample()['success'])

    def test_nonstream_inconsistent_usage_and_cache_not_published_as_genuine_metrics(self):
        self.configure('deepseek4b');bad=usage();bad['total_tokens']=1
        self.provider([],{'choices':[{'message':{'content':'ok'},'finish_reason':'stop'}],'usage':bad,'timings':{'cache_n':100,'prompt_ms':1,'predicted_ms':2}})
        status,_,raw=self.call('/v1/chat/completions',self.request(False));self.assertEqual(status,200,raw)
        sample=self.sample();self.assertIsNone(sample['prompt_tokens']);self.assertIsNone(sample['output_tokens']);self.assertIsNone(sample['reasoning_tokens']);self.assertIsNone(sample['cached_prompt_tokens'])
        other=observed_provider_metrics({'usage':usage(),'timings':{'cache_n':101,'prompt_ms':1,'predicted_ms':2}})
        self.assertIsNone(other['cached_prompt_tokens']);self.assertEqual(other['prompt_tokens'],3000)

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
            self.coord.configure_metrics(folder);self.assert_unknown(self.coord.metric_samples[-1])
