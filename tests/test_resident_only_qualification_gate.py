"""Actual loopback Gate and native /slots/count/generation fixture, no models."""
import hashlib,json,tempfile,unittest
from pathlib import Path
from runtime.model_gate import load_policy,model_specs_from_compose,AdmissionError
from test_inference_support_gate import InferenceSupportGateTests
import yaml
class Cases(unittest.TestCase):
    setUp=InferenceSupportGateTests.setUp
    tearDown=InferenceSupportGateTests.tearDown
    configure=InferenceSupportGateTests.configure
    body=InferenceSupportGateTests.body
    call=InferenceSupportGateTests.call
    def arm(self,model='mimo9b',stream=True):
        self.configure(model)
        self.driver=self.coord.driver;self.slot_reads=[];self.slot_value=[{"is_processing":False}]
        old=self.fixture.backend.RequestHandlerClass
        case=self
        class Backend(old):
            def do_GET(self):
                if self.path!='/slots':return super().do_GET()
                case.slot_reads.append('/slots')
                b=json.dumps(case.slot_value).encode()
                self.send_response(200);self.send_header('Content-Length',str(len(b)));self.end_headers();self.wfile.write(b)
        self.fixture.backend.RequestHandlerClass=Backend
        self.request=self.body(ai_core_inference={'schema':'gace.ai-core.inference-support/v1','purpose':'qualification','budget_mode':'explicit','answer_reserve_tokens':256},reasoning_budget_tokens=128)
        digest=hashlib.sha256(json.dumps(dict(self.request,stream=False),sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()).hexdigest()
        self.coord.specs[model]['resident_only_qualification']={'request_sha256':digest,'stream':stream}
        self.digest=digest
        return {'X-AI-Core-Resident-Only':'1'}
    def invoke(self,route,body=None,**headers):
        return self.call(route,self.request if body is None else body,**({'X-AI-Core-Resident-Only':'1',**headers}))
    def assert_denied(self,route,expected,body=None,**headers):
        self.fixture.backend_requests.clear()
        status,_,raw=self.invoke(route,body,**headers)
        self.assertIn(status,(401,403,422,429,503),raw)
        self.assertEqual(json.loads(raw)['error']['code'],expected)
        self.assertEqual(self.fixture.backend_requests,[])
        self.assertEqual(self.driver.ops,[])
        self.assertEqual(self.coord.active[self.model],0)
    def test_ready_preflight_stream_generation_admission_only(self):
        self.arm()
        status,_,raw=self.invoke('/v1/chat/completions/input_tokens')
        self.assertEqual(status,200,raw)
        receipt=json.loads(raw)['ai_core_resident_only']
        self.assertEqual(receipt['request_sha256'],self.digest)
        self.assertEqual(receipt['external_exclusion'],'NOT_ATTESTED')
        self.assertEqual(receipt['weight_identity'],'NOT_VERIFIED')
        self.assertEqual(self.coord.active[self.model],0)
        status,headers,raw=self.invoke('/v1/chat/completions',dict(self.request,stream=True))
        self.assertEqual(status,200,raw)
        self.assertEqual(json.loads(headers['X-AI-Core-Resident-Only']),receipt)
        self.assertIn(b'[DONE]',raw)
        self.assertEqual(self.slot_reads,['/slots','/slots'])
        self.assertEqual([x[0] for x in self.fixture.backend_requests],
            ['/v1/chat/completions/input_tokens','/v1/chat/completions/input_tokens','/v1/chat/completions'])
        self.assertEqual(self.driver.ops,[]);self.assertEqual(self.coord.active[self.model],0)
        self.assertFalse(self.coord.resource_leases)
    def test_missing_model_never_loads_or_evicts(self):
        self.arm()
        for route in ('/v1/chat/completions/input_tokens','/v1/chat/completions'):
            self.driver.loaded.clear()
            b=dict(self.request,stream=route.endswith('completions'))
            self.assert_denied(route,'RESIDENT_ONLY_MODEL_NOT_READY',b)
        self.assertEqual(self.slot_reads,[])
    def test_preflight_does_not_authorize_later_cold_generation(self):
        self.arm()
        status,_,raw=self.invoke('/v1/chat/completions/input_tokens')
        self.assertEqual(status,200,raw)
        self.driver.loaded.clear()
        self.assert_denied('/v1/chat/completions','RESIDENT_ONLY_MODEL_NOT_READY',dict(self.request,stream=True))
        self.assertEqual(self.slot_reads,['/slots'])
    def test_unhealthy_and_uncertain_ready_no_dispatch(self):
        self.arm()
        self.driver.ready=False
        self.assert_denied('/v1/chat/completions/input_tokens','BACKEND_HEALTH_UNVERIFIED')
        self.driver.ready=None
        self.assert_denied('/v1/chat/completions/input_tokens','BACKEND_HEALTH_UNVERIFIED')
        self.driver.ready=True
        self.driver.running_for_admission=lambda spec:None
        self.assert_denied('/v1/chat/completions/input_tokens','RESIDENT_ONLY_MODEL_NOT_READY')
    def test_native_slot_busy_malformed_no_dispatch(self):
        self.arm()
        for value in ([{'is_processing':True}],[{'is_processing':0}],{},[]):
            self.slot_value=value
            self.assert_denied('/v1/chat/completions/input_tokens','RESIDENT_ONLY_SLOTS_UNVERIFIED')
        self.assertEqual(len(self.slot_reads),4)
    def test_global_transition_orphan_handoff_and_queue_no_dispatch(self):
        self.arm()
        for state in ('transitioning','orphaned','waiter_inflight'):
            getattr(self.coord,state).add('other')
            self.assert_denied('/v1/chat/completions/input_tokens','RESIDENT_ONLY_STATE_BUSY_OR_UNKNOWN')
            getattr(self.coord,state).clear()
        self.coord.handoff={}
        self.assert_denied('/v1/chat/completions/input_tokens','RESIDENT_ONLY_STATE_BUSY_OR_UNKNOWN')
        self.coord.handoff=None
    def test_wrong_case_client_scope_wait_stream_and_auth_refused(self):
        self.arm()
        self.assert_denied('/v1/chat/completions/input_tokens','RESIDENT_ONLY_CASE_NOT_ADMITTED',dict(self.request,max_tokens=513))
        self.assert_denied('/v1/chat/completions/input_tokens','RESIDENT_ONLY_QUALIFICATION_NOT_ADMITTED',**{'X-AI-Core-Client':'mimo-harness'})
        self.assert_denied('/v1/chat/completions/input_tokens','UNAUTHORIZED',**{'Authorization':'Bearer wrong'})
        self.assert_denied('/v1/chat/completions/input_tokens','RESIDENT_ONLY_WAIT_FORBIDDEN',**{'X-AI-Core-Wait-Ms':'1'})
        self.assert_denied('/v1/chat/completions','RESIDENT_ONLY_STREAM_MISMATCH',self.request)
        self.assert_denied('/v1/chat/completions/input_tokens','RESIDENT_ONLY_HEADER_INVALID',**{'X-AI-Core-Resident-Only':'0'})
        self.coord.specs[self.model].pop('resident_only_qualification')
        self.assert_denied('/v1/chat/completions/input_tokens','RESIDENT_ONLY_QUALIFICATION_NOT_ADMITTED')
    def test_ordinary_request_unchanged_no_receipt_even_when_opt_in_configured(self):
        self.arm()
        status,headers,raw=self.call('/v1/chat/completions',self.request)
        self.assertEqual(status,200,raw)
        self.assertNotIn('X-AI-Core-Resident-Only',headers)
        self.assertEqual(self.slot_reads,[])
        self.assertEqual(self.coord.active[self.model],0)
    def test_nonstream_owner_qualification(self):
        self.arm(stream=False)
        status,headers,raw=self.invoke('/v1/chat/completions')
        self.assertEqual(status,200,raw)
        self.assertEqual(json.loads(headers['X-AI-Core-Resident-Only'])['request_sha256'],self.digest)
        self.assertEqual(self.driver.ops,[]);self.assertEqual(self.coord.active[self.model],0)
    def test_policy_pins_exact_case_and_native_route(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);p=root/'policy.yml';c=root/'compose.yml'
            policy={"schema":"ai-core/model-policy/v1","models":{"mimo9b":{"warm":True,"gate_port":18189,"native_direct_api":True,"resident_only_qualification":{"request_sha256":"a"*64,"stream":True}}},"max_active":1,"max_resident":1,"idle_seconds":120}
            compose={"services":{"mimo9b":{"command":["-m","/models/mimo9b.gguf","--cache-ram","1024"],"ports":["127.0.0.1:19001:8080"],"mem_limit":"9g","cpus":3}}}
            c.write_text(yaml.safe_dump(compose));p.write_text(yaml.safe_dump(policy))
            item=policy['models']['mimo9b']
            self.assertEqual(model_specs_from_compose(c,load_policy(p))['mimo9b']['resident_only_qualification'],item['resident_only_qualification'])
            for value in (True,None,{'request_sha256':'z'*64,'stream':True},{'request_sha256':'a'*64,'stream':1},{'request_sha256':'a'*64,'stream':True,'extra':1}):
                item['resident_only_qualification']=value;p.write_text(yaml.safe_dump(policy))
                with self.assertRaisesRegex(ValueError,'INVALID_RESIDENT_ONLY_QUALIFICATION_POLICY'):load_policy(p)
            item['resident_only_qualification']={'request_sha256':'a'*64,'stream':True};item['native_direct_api']=False;p.write_text(yaml.safe_dump(policy))
            with self.assertRaisesRegex(ValueError,'INVALID_RESIDENT_ONLY_QUALIFICATION_POLICY'):load_policy(p)
if __name__=='__main__':unittest.main()
