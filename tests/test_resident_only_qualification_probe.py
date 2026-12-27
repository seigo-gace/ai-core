"""Existing authorized normal Gate probe against real loopback HTTP only."""
import hashlib,json,os,tempfile,unittest
from pathlib import Path
from http.server import BaseHTTPRequestHandler
from unittest.mock import patch
from scripts import host_uds_inference_probe as probe
from runtime import model_gate as gate
from runtime.personal_inference_profile import PERSONAL_IDENTITIES
import test_inference_support_gate as fixtures
MODEL='mimo9b'
ARGS=('--personal-native','stage1_measurement_locked','--max-tokens','64','--answer-reserve','32','--reasoning-tokens','32','--cache-prompt','off')
def fixed_body():
    question,_,_,_=probe._probe_case('fixed_percentage_chain_v1')
    return {'model':PERSONAL_IDENTITIES[MODEL][0],'max_tokens':64,'stream':False,'messages':[{'role':'user','content':question}],
      'ai_core_inference':{'schema':gate.INFERENCE_SUPPORT_SCHEMA,'purpose':'qualification','budget_mode':'explicit','answer_reserve_tokens':32},
      'temperature':0.4,'seed':1,'chat_template_kwargs':{'enable_thinking':True},'reasoning_budget_tokens':32,'cache_prompt':False}
def case_digest():
    return hashlib.sha256(json.dumps(fixed_body(),sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()).hexdigest()
class Cases(unittest.TestCase):
    setUp=fixtures.InferenceSupportGateTests.setUp
    tearDown=fixtures.InferenceSupportGateTests.tearDown
    configure=fixtures.InferenceSupportGateTests.configure
    def invoke(self, *, enabled=True, policy=True, source=None, case=None, changed_policy=False, missing_preflight=False, missing_generation=False, after_preflight_policy_drift=False, cold=False, auth=True, cpuset='0-7'):
        self.configure(MODEL,enabled)
        self.calls=[];self.slot_reads=[]
        if policy:self.coord.specs[MODEL]['resident_only_qualification']={'request_sha256':('f'*64 if changed_policy else case_digest()),'stream':False}
        if cold:self.coord.driver.loaded.clear()
        observed=self.fixture.backend_requests; slots=self.slot_reads
        class Backend(BaseHTTPRequestHandler):
            def log_message(self,*_):pass
            def do_GET(self):
                if self.path=='/slots':
                    slots.append(self.path);out=[{'is_processing':False}]
                else:out={'default_generation_settings':{'n_ctx':8192},'total_slots':1}
                self.reply(out)
            def reply(self,out):
                b=json.dumps(out).encode();self.send_response(200);self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(b)));self.end_headers();self.wfile.write(b)
            def do_POST(self):
                b=json.loads(self.rfile.read(int(self.headers['Content-Length'])));observed.append((self.path,b))
                if self.path=='/v1/chat/completions/input_tokens': self.reply({'input_tokens':3000})
                else:self.reply({'choices':[{'message':{'content':'60%'},'finish_reason':'stop'}],
                    'usage':{'prompt_tokens':3000,'completion_tokens':20,'total_tokens':3020,'prompt_tokens_details':{'cached_tokens':0},'completion_tokens_details':{'reasoning_tokens':10}},
                    'timings':{'prompt_ms':10.5,'predicted_ms':40.0,'cache_n':0,'prompt_n':3000,'predicted_n':20}})
        self.fixture.backend.RequestHandlerClass=Backend
        port=self.fixture.gate.server_address[1];model_id=PERSONAL_IDENTITIES[MODEL][0]
        expected_source=source if source is not None else hashlib.sha256(Path(gate.__file__).read_bytes()).hexdigest()
        owner_case=case or case_digest()
        def transport(base,path,**kwargs):
            self.calls.append((path,kwargs.get('resident_only',False)))
            code,headers,data=probe._personal_call(base,path,**kwargs)
            if path=='/v1/chat/completions/input_tokens':
                if missing_preflight:data.pop('ai_core_resident_only',None)
                if after_preflight_policy_drift:self.coord.specs[MODEL].pop('resident_only_qualification',None)
            if path=='/v1/chat/completions' and missing_generation:
                headers=dict(headers);headers.pop('X-AI-Core-Resident-Only',None)
            return code,headers,data
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            values={"memory.current":"1000","memory.high":"2000","memory.max":"3000","memory.swap.current":"0",
              "cpu.max":"600000 100000","cpu.stat":"usage_usec 12345\n","memory.events":"oom_kill 0\n","cpuset.cpus.effective":cpuset}
            for n,v in values.items():(root/n).write_text(v)
            reports=[]
            with patch('runtime.model_gate.parent_cgroup_folder',return_value=root),patch.dict(os.environ,{'AI_CORE_API_KEY':'EXISTING_TEST_KEY_12345','AI_CORE_PERSONAL_PROBE_AUTHORIZED':'1' if auth else '0'}),patch.dict(PERSONAL_IDENTITIES,{MODEL:(model_id,port)}):
                code=probe.personal_main([MODEL,*ARGS,'--resident-only','--resident-only-source-sha256',expected_source,'--resident-only-case-sha256',owner_case],call_fn=transport,emit_fn=lambda **v:reports.append(v))
        self.assertEqual(len(reports),1)
        self.assertEqual(self.coord.driver.ops,[])
        self.assertEqual(self.coord.active[MODEL],0)
        return code,reports[0]
    def test_real_ready_case_source_and_policy_preflight_and_generation_binding(self):
        code,r=self.invoke()
        self.assertEqual(code,0,r)
        self.assertTrue(r['resident_only']['source_and_case_verified'])
        self.assertTrue(r['resident_only']['generation_source_and_case_verified'])
        self.assertTrue(r['resident_only']['preflight_admission_verified'])
        self.assertTrue(r['resident_only']['generation_admission_verified'])
        self.assertEqual(r['resident_only']['external_exclusion'],'NOT_ATTESTED')
        self.assertFalse(r['formal_acceptance_claimed'])
        self.assertEqual(r['parent_resource_observation']['before']['cpuset_cpus_effective'],'0-7')
        self.assertEqual([x for x in self.calls if x[0]=='/internal/source/status'],[('/internal/source/status',False)]*2)
        self.assertEqual([x for x in self.calls if x[0].startswith('/v1/chat')],[('/v1/chat/completions/input_tokens',True),('/v1/chat/completions',True)])
        self.assertEqual([x[0] for x in self.fixture.backend_requests],['/v1/chat/completions/input_tokens','/v1/chat/completions/input_tokens','/v1/chat/completions'])
        self.assertEqual(len(self.slot_reads),2)
    def test_old_or_wrong_source_absent_or_wrong_policy_no_post(self):
        for opts in ({'source':'f'*64},{'policy':False},{'changed_policy':True},{'enabled':False,'policy':False}):
            with self.subTest(opts=opts):
                code,r=self.invoke(**opts)
                self.assertNotEqual(code,0);self.assertEqual(r['generation_dispatch'],'NOT_ATTEMPTED')
                self.assertEqual(r.get('error_code'),'RESIDENT_ONLY_SOURCE_OR_CASE_UNVERIFIED')
                self.assertFalse(any(p.startswith('/v1/chat') for p,_ in self.calls))
                self.assertEqual(self.fixture.backend_requests,[])
    def test_wrong_local_case_and_no_authorization_no_calls(self):
        for opts in ({'case':'f'*64},{'auth':False}):
            code,r=self.invoke(**opts);self.assertNotEqual(code,0);self.assertEqual(self.calls,[])
    def test_preflight_receipt_missing_or_cold_never_generation(self):
        for opts in ({'missing_preflight':True},{'cold':True}):
            code,r=self.invoke(**opts);self.assertNotEqual(code,0)
            self.assertEqual(r['generation_dispatch'],'NOT_ATTEMPTED')
            self.assertFalse(any(p=='/v1/chat/completions' for p,_ in self.calls))
    def test_policy_drift_after_preflight_denies_generation(self):
        code,r=self.invoke(after_preflight_policy_drift=True)
        self.assertNotEqual(code,0);self.assertTrue(r['resident_only']['preflight_admission_verified'])
        self.assertFalse(r['resident_only']['generation_source_and_case_verified'])
        self.assertEqual(r['generation_dispatch'],'NOT_ATTEMPTED')
        self.assertEqual([p for p,_ in self.fixture.backend_requests],['/v1/chat/completions/input_tokens'])
    def test_generation_receipt_missing_is_failure_never_retry(self):
        code,r=self.invoke(missing_generation=True)
        self.assertNotEqual(code,0);self.assertEqual(r['generation_dispatch'],'HTTP_RECEIPT_OBSERVED')
        self.assertFalse(r['resident_only']['generation_admission_verified'])
        self.assertEqual(r['error_code'],'RESIDENT_ONLY_GENERATION_RECEIPT_UNVERIFIED')
        self.assertEqual(sum(p=='/v1/chat/completions' for p,_ in self.calls),1)
    def test_cpuset_explicit_mismatch_retained_not_forged(self):
        code,r=self.invoke(cpuset='0-11')
        self.assertEqual(code,0,r)
        self.assertEqual(r['parent_resource_observation']['before']['cpuset_cpus_effective'],'0-11')
        self.assertEqual(r['parent_resource_observation']['after']['cpuset_cpus_effective'],'0-11')
if __name__=='__main__':unittest.main()
