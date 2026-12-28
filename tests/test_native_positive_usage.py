"""Native terminal metering rejects impossible zero token accounting."""
import json
from pathlib import Path
import tempfile
import time
import unittest

import test_native_terminal_metrics as fixture


class NativePositiveUsageTests(unittest.TestCase):
    setUp=fixture.NativeTerminalMetricTests.setUp
    tearDown=fixture.NativeTerminalMetricTests.tearDown
    configure=fixture.NativeTerminalMetricTests.configure
    body=fixture.NativeTerminalMetricTests.body
    support=fixture.NativeTerminalMetricTests.support
    call=fixture.NativeTerminalMetricTests.call
    provider=fixture.NativeTerminalMetricTests.provider
    request=fixture.NativeTerminalMetricTests.request
    sample=fixture.NativeTerminalMetricTests.sample

    def configure_model(self, model):
        self.configure(model)
        if model=='dasd4b':
            self.coord.specs[model]['native_inference_defaults']={
                'temperature':1.0,'top_p':1.0,'enable_thinking':True}

    def assert_dispatch(self, model):
        status,_,raw=self.call('/v1/chat/completions',dict(self.request(),cache_prompt=True))
        self.assertEqual(status,200,raw)
        self.assertIn(b'[DONE]',raw)
        self.assertEqual(self.coord.active[model],0)
        self.assertEqual(self.coord.orphaned,set())
        self.assertEqual([p for p,_ in self.fixture.backend_requests].count('/v1/chat/completions'),1)
        self.assertTrue(self.sample()['success'])

    def test_four_models_never_publish_impossible_zero_terminal_counters(self):
        for model in ('mimo9b','deepseek4b','qwen38','dasd4b'):
            for invalid in ('prompt','output'):
                with self.subTest(model=model,invalid=invalid):
                    self.configure_model(model)
                    reported=fixture.usage(pt=0 if invalid=='prompt' else 3000,
                                          ct=0 if invalid=='output' else 20,
                                          cached=0 if invalid=='prompt' else 100,
                                          reasoning=0 if invalid=='output' else 7)
                    timing={'cache_n':0 if invalid=='prompt' else 100,
                            'prompt_n':0 if invalid=='prompt' else 2900,
                            'predicted_n':0 if invalid=='output' else 20}
                    self.provider([fixture.delta('ok'),fixture.stop(usage=reported,timings=timing)])
                    with tempfile.TemporaryDirectory() as folder:
                        self.coord.configure_metrics(folder)
                        self.assert_dispatch(model)
                        row=self.sample()
                        key='prompt_tokens' if invalid=='prompt' else 'output_tokens'
                        self.assertIsNone(row[key])
                        self.assertEqual(row['native_cache_observation']['status'],'CONTRADICTORY')
                        self.assertIsNone(row['cached_prompt_tokens'])
                        if invalid=='output':
                            self.assertEqual(row['prompt_tokens'],3000)
                            self.assertIsNone(row['reasoning_tokens'])
                            self.assertIsNone(self.coord.metrics_snapshot()['model_metrics'][model]['effective_output_tps_p50'])
                        else:
                            self.assertEqual(row['output_tokens'],20)
                            self.assertEqual(row['reasoning_tokens'],7)
                        journal=Path(folder)/'inference-metrics-v1.json'
                        until=time.monotonic()+2
                        while not journal.exists() and time.monotonic()<until:time.sleep(.005)
                        self.assertIsNone(json.loads(journal.read_text())['samples'][0][key])
                        self.coord.configure_metrics(folder)
                        self.assertIsNone(self.coord.metric_samples[-1][key])

    def test_reasoning_only_and_tool_generation_are_still_actual_generated_segments(self):
        for model,event in (
            ('mimo9b',{'choices':[{'delta':{'reasoning_content':'reason'}}]}),
            ('deepseek4b',{'choices':[{'delta':{'tool_calls':[{'function':{'name':'inspect','arguments':'{}'}}]}}]})
        ):
            with self.subTest(model=model):
                self.configure_model(model)
                self.provider([event,fixture.stop(usage=fixture.usage(ct=0,reasoning=0))])
                self.assert_dispatch(model)
                row=self.sample()
                self.assertIsNotNone(row['first_generation_ms'])
                self.assertIsNone(row['first_token_ms'])
                self.assertIsNone(row['output_tokens'])
                self.assertEqual(row['native_cache_observation']['status'],'CONTRADICTORY')

    def test_terminal_zero_conflict_remains_unknown_but_interim_zero_does_not_poison(self):
        self.configure_model('mimo9b')
        final=fixture.usage()
        self.provider([fixture.delta('ok'),fixture.stop(usage=fixture.usage(ct=0,reasoning=0)),
                       {'choices':[],'usage':final}])
        self.assert_dispatch('mimo9b')
        self.assertIsNone(self.sample()['output_tokens'])
        self.assertEqual(self.sample()['native_cache_observation']['status'],'CONTRADICTORY')
        self.configure_model('mimo9b')
        self.provider([fixture.delta('ok',usage=fixture.usage(pt=0,ct=0,cached=0,reasoning=0)),
                       fixture.stop(usage=final,timings={'cache_n':100,'prompt_n':2900,'predicted_n':20})])
        self.assert_dispatch('mimo9b')
        self.assertEqual(self.sample()['output_tokens'],20)
        self.assertEqual(self.sample()['prompt_tokens'],3000)
        self.assertEqual(self.sample()['native_cache_observation']['status'],'CONSISTENT_REPORTED')

    def test_zero_generated_tokens_without_observed_generation_remains_reported(self):
        self.configure_model('mimo9b')
        self.provider([fixture.stop(usage=fixture.usage(ct=0,reasoning=0))])
        self.assert_dispatch('mimo9b')
        self.assertIsNone(self.sample()['first_generation_ms'])
        self.assertEqual(self.sample()['prompt_tokens'],3000)
        self.assertEqual(self.sample()['output_tokens'],0)
