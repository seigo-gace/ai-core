"""Existing actual loopback HTTP fixture, offline comparison, never physical."""
import copy
import unittest
from scripts import host_uds_inference_probe as probe
from scripts import evaluate_personal_probe_comparison as compare
from runtime.personal_inference_profile import PERSONAL_IDENTITIES
import test_small_concurrency_probe as existing_fixture

class ComparisonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Real existing Gate/HTTP/backend fixtures. Fixture output intentionally
        # carries unverified physical identity; never pretend synthetic is Host.
        f=existing_fixture.SmallConcurrencyProbeTests()
        cls.one,_=f.run_fixture(1)
        cls.two,_=f.run_fixture(2)
        cls.bad,_=f.run_fixture(2,bad=True)
    def bundle(self,value):
        target={r['model'] for r in value['results']}
        return {'schema':compare.BINDING_SCHEMA,'report_sha256':compare.digest(value),
           'owner_receipt_sha256':'a'*64,'owner_fence_receipt_sha256':value['owner_fence_receipt_sha256'],
           'gate_source_sha256':value['expected_gate_source_sha256'],
           'owner_traffic_exclusion_verified':True,'initial_state_sha256':'b'*64,
           'resource':{'parent_cpu_percent':800,'cpu_set':'0-7','mimo_cpu_percent':600,
                     'memory_high':34*1024**3,'memory_max':36*1024**3,'zero_oom_kill_swap_verified':True},
           'models':{m:{'weight_sha256':'c'*64,'backend_image_sha256':'d'*64,
                        'effective_settings_sha256':'e'*64,'template_sha256':'f'*64,
                        'execution_settings_sha256':'1'*64} for m in target}}
    def test_actual_fixture_same_workload_quality_pass_without_physical_ratio(self):
        value=compare.evaluate(self.one,self.two)
        self.assertTrue(value['requested_workload_match'])
        self.assertTrue(value['left']['quality_complete'])
        self.assertTrue(value['right']['quality_complete'])
        self.assertIsNotNone(value['left']['quality_gated_jobs_per_s'])
        self.assertIsNotNone(value['right']['quality_gated_jobs_per_s'])
        self.assertIsNone(value['comparison']['jobs_per_s_ratio'])
        self.assertFalse(value['formal_acceptance_claimed'])
    def test_conditional_verified_owner_binding_and_comparison_variable(self):
        value=compare.evaluate(self.one,self.two,left_binding=self.bundle(self.one),right_binding=self.bundle(self.two))
        self.assertEqual(value['comparison']['status'],'CONDITIONAL_OWNER_BINDINGS_MATCHED')
        self.assertIsNotNone(value['comparison']['jobs_per_s_ratio'])
        self.assertFalse(value['physical_evidence_independently_verified'])
        # Exact weight/effective runtime/settings and source binding must match.
        for field in ('weight_sha256','effective_settings_sha256','backend_image_sha256','template_sha256','execution_settings_sha256'):
            other=self.bundle(self.two);other['models']['qwen38'][field]='2'*64
            value=compare.evaluate(self.one,self.two,left_binding=self.bundle(self.one),right_binding=other)
            self.assertIsNone(value['comparison']['jobs_per_s_ratio'],field)
        value=compare.evaluate(self.one,self.two,left_binding=self.bundle(self.one),right_binding=dict(self.bundle(self.two),report_sha256='2'*64))
        self.assertIsNone(value['comparison']['jobs_per_s_ratio'])
    def test_wrong_quality_never_promoted_and_different_request_refused(self):
        bad=compare.evaluate(self.one,self.bad,left_binding=self.bundle(self.one),right_binding=self.bundle(self.bad))
        self.assertFalse(bad['right']['quality_complete'])
        self.assertIsNone(bad['right']['quality_gated_jobs_per_s'])
        self.assertIsNone(bad['comparison']['jobs_per_s_ratio'])
        altered=copy.deepcopy(self.two);altered['results'][0]['report']['requested_settings']['temperature']=.99
        value=compare.evaluate(self.one,altered,left_binding=self.bundle(self.one),right_binding=self.bundle(altered))
        self.assertFalse(value['requested_workload_match'])
        self.assertIsNone(value['comparison']['jobs_per_s_ratio'])
    def test_legacy_cpu600_http200_wrong_answer_cannot_be_fast_success(self):
        legacy={'probe':'OLD_GATE_BASELINE','source_sha256':compare.HISTORICAL_MIMO_SOURCE,'case_fixture_sha256':probe._probe_case('fixed_percentage_chain_v1')[3],
             'actual_parent_cpu_percent':600,'formal_parent_cpu_percent':800,'generation_dispatch':'HTTP_RESPONSE_RECEIVED',
             'http_status':200,'fixed_answer_check_pass':False,'budget_not_clamped_observed':True,
             'fixed_profile_max_tokens':64,'fixed_profile_reasoning_budget_requested':32,
             'elapsed_s':3.0,'output_tokens':64,'backend_decode_ms':1000,
             'result':'NOT_PROVEN_NO_RETRY','weight_identity_status':'NOT_VERIFIED','actual_exclusive_window_proven':False}
        v=compare.evaluate(legacy,self.two)
        self.assertEqual(v['left']['cpu_observation'],'LEGACY_CPU600_NOT_FORMAL')
        self.assertFalse(v['left']['quality_complete'])
        self.assertIsNone(v['left']['quality_gated_jobs_per_s'])
        self.assertIsNone(v['comparison']['jobs_per_s_ratio'])
    def test_missing_metrics_never_manufactured(self):
        altered=copy.deepcopy(self.two)
        for job in altered['results']:
            job['report']['metrics']['backend_decode_ms']=None
            job['report']['metrics']['cached_prompt_tokens']=None
        value=compare.evaluate(self.one,altered)
        self.assertTrue(value['right']['quality_complete'])
        self.assertTrue(all(j['observed']['decode_tokens_per_s'] is None and j['observed']['cached_prompt_tokens'] is None for j in value['right']['jobs']))
        self.assertIsNone(value['right']['physical_kv_bytes'])
        missing=copy.deepcopy(self.two);missing['results'][0]['report']['metrics']['output_tokens']=None
        value=compare.evaluate(self.one,missing)
        self.assertFalse(value['right']['quality_complete'])
        self.assertIsNone(value['right']['quality_gated_output_tokens_per_s'])

    def test_reject_overrun_missing_request_and_changed_owner_fence(self):
        status=copy.deepcopy(self.two)
        status['results'][0]['report']['optimization_observation']={'status':'REPORTED_REASONING_OVERRUN'}
        v=compare.evaluate(self.one,status)
        self.assertFalse(v['right']['quality_complete'])
        out=copy.deepcopy(self.two);out['results'][0]['report'].pop('requested_settings')
        v=compare.evaluate(self.one,out)
        self.assertFalse(v['requested_workload_match']);self.assertFalse(v['right']['quality_complete'])
        binding=self.bundle(self.two);binding['owner_fence_receipt_sha256']='4'*64
        v=compare.evaluate(self.one,self.two,left_binding=self.bundle(self.one),right_binding=binding)
        self.assertIsNone(v['comparison']['jobs_per_s_ratio'])
        out=copy.deepcopy(self.two);out['parent_observation']['after']['swap_current']=1
        self.assertFalse(compare.evaluate(self.one,out)['right']['quality_complete'])

    def test_native_single_case_and_different_model_descriptive_only(self):
        a=self.one['results'][0]['report'];b=self.two['results'][0]['report']
        v=compare.evaluate(a,b)
        self.assertTrue(v['requested_workload_match']);self.assertTrue(v['left']['quality_complete'])
        self.assertIsNone(v['comparison']['jobs_per_s_ratio'])
        other=self.two['results'][1]['report'];v=compare.evaluate(a,other)
        self.assertFalse(v['requested_workload_match']);self.assertIsNone(v['comparison']['jobs_per_s_ratio'])
        self.assertTrue(v['left']['quality_complete']);self.assertTrue(v['right']['quality_complete'])

    def test_cpu_counter_consistency_and_duplicate_report(self):
        v=compare.evaluate(self.one,self.two)
        self.assertEqual(v['right']['parent_cpu_usage_usec_delta'],0)
        for field,value in (('cpu_usage_usec_delta',1),('cpu_usage_usec_delta',None)):
            bad=copy.deepcopy(self.two);bad['parent_observation'][field]=value
            v=compare.evaluate(self.one,bad);self.assertIsNone(v['right']['parent_cpu_usage_usec_delta'])
        v=compare.evaluate(self.one,self.one,left_binding=self.bundle(self.one),right_binding=self.bundle(self.one))
        self.assertIn("SAME_REPORT_NOT_INDEPENDENT_OBSERVATIONS",v['comparison']['reasons'])
        self.assertIsNone(v['comparison']['jobs_per_s_ratio'])
