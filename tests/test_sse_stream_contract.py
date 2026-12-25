import json
import unittest
from pathlib import Path
import tempfile
import time
from http.server import BaseHTTPRequestHandler
from urllib import request
from unittest.mock import patch
from test_model_gate import GateHttpTests
from runtime import model_gate

class StreamContractTests(unittest.TestCase):
    def setUp(self):
        self.fixture=GateHttpTests('test_unauthorized')
        self.fixture.setUp()
    def tearDown(self):
        self.fixture.tearDown()
    def probe(self,body,limit=None):
        class Backend(BaseHTTPRequestHandler):
            def log_message(self,*args): pass
            def do_POST(self):
                self.rfile.read(int(self.headers['Content-Length']))
                self.send_response(200)
                self.send_header('Content-Type','text/event-stream')
                self.end_headers()
                self.wfile.write(body)
        self.fixture.backend.RequestHandlerClass=Backend
        payload=json.dumps({'model':'/models/coder.gguf','stream':True}).encode()
        req=request.Request(self.fixture.base+'/v1/chat/completions',data=payload,
            headers={'Authorization':'Bearer EXISTING_TEST_KEY_12345'})
        with patch.object(model_gate,'MAX_RESPONSE_BYTES',limit or model_gate.MAX_RESPONSE_BYTES):
            with request.urlopen(req,timeout=3) as response:
                data=response.read()
        self.assertEqual(self.fixture.coord.active['coder'],0)
        return data
    def test_incomplete_reports_error(self):
        self.assertIn(b'UPSTREAM_STREAM_INCOMPLETE',self.probe(b'data: {}'))
    def test_oversize_reports_error(self):
        self.assertIn(b'UPSTREAM_STREAM_TOO_LARGE',self.probe(b'x'*50,20))
    def test_done_marker_has_no_error(self):
        data=self.probe(b'data: [DONE]\n\n')
        self.assertNotIn(b'event: error',data)
    def test_truncated_done_marker_is_not_a_success(self):
        data=self.probe(b'data: [DONE]')
        self.assertIn(b'UPSTREAM_STREAM_INCOMPLETE', data)

    def completed_sample(self):
        deadline=time.monotonic()+2
        while not self.fixture.coord.metric_samples and time.monotonic()<deadline:
            time.sleep(.005)
        return self.fixture.coord.metric_samples[-1]

    def test_reasoning_and_tool_first_generation_usage_and_timings(self):
        chunks=[{"choices":[{"delta":{"role":"assistant"}}]},
                {"choices":[{"delta":{"reasoning_content":"thought"}}]},
                {"choices":[{"delta":{"tool_calls":[{"id":"x","function":{"name":"read","arguments":"{}"}}]}}]},
                {"choices":[],"usage":{"prompt_tokens":10,"completion_tokens":20,
                    "prompt_tokens_details":{"cached_tokens":3},"completion_tokens_details":{"reasoning_tokens":7}},
                 "timings":{"prompt_ms":12.5,"predicted_ms":34.5}}]
        raw=b''.join(b'data: '+json.dumps(chunk).encode()+b'\n\n' for chunk in chunks)+b'data: [DONE]\n\n'
        self.assertEqual(self.probe(raw), raw)
        sample=self.completed_sample()
        self.assertTrue(sample['success'])
        self.assertIsNone(sample['first_token_ms'])  # legacy visible content metric
        self.assertIsNotNone(sample['first_generation_ms'])
        self.assertEqual(sample['output_tokens'],20)
        self.assertEqual(sample['prompt_tokens'],10)
        self.assertEqual(sample['reasoning_tokens'],7)
        self.assertEqual(sample['cached_prompt_tokens'],3)
        self.assertEqual(sample['backend_prefill_ms'],12.5)
        self.assertEqual(sample['backend_decode_ms'],34.5)
        self.assertNotIn('thought',json.dumps(sample))
        self.assertNotIn('read',json.dumps(sample))

    def test_invalid_final_usage_does_not_inherit_partial_or_overflow(self):
        events=[{"choices":[{"delta":{"content":"ok"}}],"usage":{"prompt_tokens":10,"completion_tokens":2}},
                {"choices":[],"usage":{"prompt_tokens":True,"completion_tokens":10**1000,
                   "prompt_tokens_details":{"cached_tokens":2},"completion_tokens_details":{"reasoning_tokens":1}}}]
        raw=b''.join(b'data: '+json.dumps(chunk).encode()+b'\n\n' for chunk in events)+b'data: [DONE]\n\n'
        self.assertEqual(self.probe(raw),raw)
        sample=self.completed_sample()
        self.assertTrue(sample['success'])
        for field in ('prompt_tokens','output_tokens','cached_prompt_tokens','reasoning_tokens'):
            self.assertIsNone(sample[field])

    def test_legacy_metric_journal_and_missing_usage_remain_unknown(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'inference-metrics-v1.json'
            path.write_text(json.dumps({'schema':1,'samples':[{'model':'coder','elapsed_ms':50,
                       'success':True,'first_token_ms':20,'output_tokens':None}]}))
            self.fixture.coord.configure_metrics(temp)
            self.assertIsNone(self.fixture.coord.metric_samples[0]['first_generation_ms'])
            self.assertIsNone(self.fixture.coord.metric_samples[0]['reasoning_tokens'])
            self.assertIn(b'[DONE]',self.probe(b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\ndata: [DONE]\n\n'))
            deadline=time.monotonic()+2
            while len(self.fixture.coord.metric_samples)<2 and time.monotonic()<deadline:time.sleep(.005)
            sample=self.fixture.coord.metric_samples[-1]
            self.assertIsNotNone(sample['first_generation_ms'])
            self.assertIsNone(sample['output_tokens'])
            self.assertIsNone(sample['cached_prompt_tokens'])
            self.fixture.coord.configure_metrics(temp)
            self.assertEqual(len(self.fixture.coord.metric_samples),2)
            self.assertIsNone(self.fixture.coord.metric_samples[0]['first_generation_ms'])
            self.assertIsNotNone(self.fixture.coord.metric_samples[1]['first_generation_ms'])
            self.assertEqual(self.fixture.coord.metrics_snapshot()['persistence'],'READY')

if __name__=='__main__': unittest.main()
