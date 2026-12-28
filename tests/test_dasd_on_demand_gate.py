"""Real loopback HTTP for personal DASD on-demand admission; FakeDriver only."""
import json
from pathlib import Path
import tempfile
import unittest
from urllib import request
import yaml

from runtime.model_gate import AdmissionError, Coordinator, load_policy, make_handler
from runtime.personal_inference_profile import PERSONAL_IDENTITIES
import test_model_gate as basefixtures
import test_personal_native_gate as nativefixtures


class DasdOnDemandGateTests(unittest.TestCase):
    setUp = nativefixtures.NativeDirectApiTests.setUp
    tearDown = nativefixtures.NativeDirectApiTests.tearDown
    call = nativefixtures.NativeDirectApiTests.call

    def configure(self, enabled=True, warm=False):
        model='dasd4b'
        model_id,port=PERSONAL_IDENTITIES[model]
        item=dict(basefixtures.specs()['coder'], service=model,model_id=model_id,gate_port=port,
                  warm=warm,backend_port=self.fixture.backend.server_address[1])
        if enabled:
            item['native_direct_api']=True
            item['native_inference_defaults']={'temperature':1.0,'top_p':1.0,'enable_thinking':True}
        self.driver=basefixtures.FakeDriver()
        self.coord=Coordinator({model:item},self.driver,max_loaded=1,max_active=1,
                               personal_model_resource_profile=True,restore_warm=True)
        self.fixture.gate.RequestHandlerClass=make_handler(self.coord,model,'EXISTING_TEST_KEY_12345')
        self.fixture.backend_requests.clear()
        return item

    def body(self,purpose='advisory'):
        body={'model':PERSONAL_IDENTITIES['dasd4b'][0],'messages':[{'role':'user','content':'Compare grounded conflicting findings'}],
              'max_tokens':512,'stream':False,'reasoning_budget_tokens':128}
        if purpose is not None:
            body['ai_core_inference']={'schema':'gace.ai-core.inference-support/v1','purpose':purpose,
                    'budget_mode':'explicit','answer_reserve_tokens':256}
        return body

    def test_default_or_routine_route_never_acquires_cold_model(self):
        self.configure()
        # GET list/health are actual existing no-generation status routes.
        for path in ('/health','/v1/models'):
            req=request.Request(self.fixture.base+path,headers={'Authorization':'Bearer EXISTING_TEST_KEY_12345'})
            with request.urlopen(req,timeout=3) as resp:self.assertEqual(resp.status,200)
        self.coord.reap()
        cases=[(self.body(None),{},403),
               (self.body('chat'),{},403),
               (self.body('command'),{},403),
               (self.body('diagnoser'),{},403),
               (self.body(),{'X-AI-Core-Client':'default'},403),
               (self.body(),{'X-AI-Core-Client':'untrusted-tool'},403),
               (self.body(),{'Authorization':'Bearer wrong'},401)]
        for body,headers,expected in cases:
            for path in ('/v1/chat/completions/input_tokens','/v1/chat/completions'):
                with self.subTest(path=path,headers=headers,purpose=body.get('ai_core_inference',{}).get('purpose')):
                    status,_,raw=self.call(path,body,**headers)
                    self.assertEqual(status,expected,raw)
                    if expected==403:
                        self.assertIn(json.loads(raw)['error']['code'],('DASD_ON_DEMAND_ADVISORY_REQUIRED','NATIVE_DIRECT_API_NOT_ADMITTED'))
                    self.assertEqual(self.driver.ops,[])
                    self.assertEqual(self.fixture.backend_requests,[])
                    self.assertEqual(self.coord.active['dasd4b'],0)
        self.configure(False)
        for path in ('/v1/chat/completions/input_tokens','/v1/chat/completions'):
            status,_,_=self.call(path,self.body())
            self.assertEqual(status,403)
        self.assertEqual(self.driver.ops,[])

    def test_exact_advisory_and_existing_owner_qualification_can_use_same_native_lease(self):
        for purpose in ('advisory','qualification'):
            with self.subTest(purpose=purpose):
                self.configure()
                body=self.body(purpose)
                status,_,raw=self.call('/v1/chat/completions/input_tokens',body)
                self.assertEqual(status,200,raw)
                planned=json.loads(raw)['ai_core_inference'];self.assertEqual(planned['purpose'],purpose)
                self.assertEqual(self.driver.ops,[('start','dasd4b')])
                status,headers,raw=self.call('/v1/chat/completions',dict(body,stream=True))
                self.assertEqual(status,200,raw);self.assertIn(b'[DONE]',raw)
                receipt=json.loads(headers['X-AI-Core-Inference-Support'])
                self.assertEqual(planned,receipt);self.assertEqual(receipt['weight_identity_status'],'NOT_VERIFIED')
                self.assertEqual(receipt['settings_application_status'],'UNCONFIRMED')
                paths=[p for p,_ in self.fixture.backend_requests]
                self.assertEqual(paths.count('/v1/chat/completions'),1)
                self.assertEqual(self.coord.active['dasd4b'],0)
                self.assertEqual(self.driver.ops,[('start','dasd4b')])
                # Reuse the existing idle reaper, not a second scheduler.
                self.coord.used['dasd4b']=self.coord.clock()-self.coord.idle_seconds-1
                self.coord.reap();self.assertEqual(self.driver.ops,[('start','dasd4b'),('stop','dasd4b')])
                self.coord.reap();self.assertEqual(self.driver.ops,[('start','dasd4b'),('stop','dasd4b')])

    def test_cold_preflight_waits_for_the_same_docker_admission_health(self):
        self.configure()
        class StartingThenHealthy(basefixtures.FakeDriver):
            admission_observations = 0
            def running_for_admission(self, spec):
                if not self.running(spec):
                    return False
                self.admission_observations += 1
                if self.admission_observations < 3:
                    raise AdmissionError(503, "BACKEND_HEALTH_STARTING")
                return True
        self.driver = self.coord.driver = StartingThenHealthy()
        body = self.body("qualification")
        status, _, raw = self.call("/v1/chat/completions/input_tokens", body)
        self.assertEqual(status, 200, raw)
        # The private HTTP health is already true during Docker's STARTING interval.
        self.assertGreaterEqual(self.driver.admission_observations, 3)
        status, _, raw = self.call("/v1/chat/completions", body)
        self.assertEqual(status, 200, raw)
        self.assertEqual(sum(p == "/v1/chat/completions" for p, _ in self.fixture.backend_requests), 1)
        self.assertEqual(self.driver.ops, [("start", "dasd4b")])
        self.assertEqual(self.coord.active["dasd4b"], 0)

    def test_cold_unhealthy_docker_never_reaches_tokenizer_or_generation(self):
        self.configure()
        class Unhealthy(basefixtures.FakeDriver):
            def running_for_admission(self, spec):
                if not self.running(spec):
                    return False
                raise AdmissionError(503, "BACKEND_UNHEALTHY")
        self.driver = self.coord.driver = Unhealthy()
        status, _, raw = self.call("/v1/chat/completions/input_tokens", self.body("qualification"))
        self.assertEqual(status, 503, raw)
        self.assertEqual(json.loads(raw)["error"]["code"], "BACKEND_UNHEALTHY")
        self.assertEqual(self.fixture.backend_requests, [])
        self.assertEqual(self.coord.active["dasd4b"], 0)
        self.assertFalse(self.coord.transitioning)

    def test_on_demand_policy_prohibits_warm_and_handoff(self):
        _,port=PERSONAL_IDENTITIES['dasd4b']
        policy={'schema':'ai-core/model-policy/v1','models':{'dasd4b':{'warm':True,'gate_port':port,'native_direct_api':True}},
                'max_active':1,'max_resident':1,'idle_seconds':120,'personal_model_resource_profile':True,'restore_warm':True}
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'policy.yaml';path.write_text(yaml.safe_dump(policy))
            with self.assertRaisesRegex(ValueError,'DASD_ON_DEMAND_WARM_FORBIDDEN'):load_policy(path)
        with self.assertRaisesRegex(ValueError,'DASD_ON_DEMAND_WARM_FORBIDDEN'):self.configure(warm=True)
        dasd=self.configure()
        deep_id,deep_port=PERSONAL_IDENTITIES['deepseek4b']
        deep=dict(dasd,service='deepseek4b',model_id=deep_id,gate_port=deep_port,warm=True)
        driver=basefixtures.FakeDriver(('deepseek4b',))
        coord=Coordinator({'dasd4b':dasd,'deepseek4b':deep},driver,max_loaded=2,max_active=2,
                          personal_model_resource_profile=True,restore_warm=True,
                          handoff_budget_check=lambda:{'selected_memory_ceiling':1,'selected_cpu_ceiling':1})
        with self.assertRaisesRegex(AdmissionError,'DASD_ON_DEMAND_ADVISORY_REQUIRED'):
            coord.handoff_begin('deepseek4b','dasd4b','fixture')
        self.assertEqual(driver.ops,[]);self.assertFalse(coord.handoff)
