"""Actual localhost fixture coverage for opt-in specialist API (no live models)."""
import json
from pathlib import Path
import tempfile
import unittest
from urllib import error, request

from runtime.model_gate import Coordinator, load_policy, make_handler, model_specs_from_compose
from test_model_gate import FakeDriver, GateHttpTests, specs


class NativeDirectApiTests(unittest.TestCase):
    def setUp(self):
        self.fixture=GateHttpTests('test_unauthorized')
        self.fixture.setUp()

    def tearDown(self):
        self.fixture.tearDown()

    def configure(self, model, enabled=True):
        item=dict(specs()['coder'], service=model, model_id='/models/'+model+'.gguf',
                  backend_port=self.fixture.backend.server_address[1])
        if enabled:
            item['native_direct_api']=True
        self.coord=Coordinator({model:item},FakeDriver((model,)),max_loaded=1,max_active=1)
        self.fixture.gate.RequestHandlerClass=make_handler(self.coord,model,'EXISTING_TEST_KEY_12345')
        self.model=model
        self.fixture.backend_requests.clear()

    def body(self, **kwargs):
        return {"model":"/models/"+self.model+".gguf", "messages":[{"role":"user","content":"native-count"}],
                "max_tokens":512,"stream":False,**kwargs}

    def call(self, path, body, **headers):
        req=request.Request(self.fixture.base+path,data=json.dumps(body).encode(),
            headers={"Authorization":"Bearer EXISTING_TEST_KEY_12345","Content-Type":"application/json",
                     "X-AI-Core-Client":"debug-ai",**headers})
        try:
            with request.urlopen(req,timeout=3) as response:
                return response.status,dict(response.headers),response.read()
        except error.HTTPError as ex:
            return ex.code,dict(ex.headers),ex.read()

    def test_explicit_policy_registration_and_validation(self):
        import yaml
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            policy={"schema":"ai-core/model-policy/v1","models":{"dasd4b":{"warm":False,"gate_port":18190,
                     "native_direct_api":True}},"max_active":1,"max_resident":1,"idle_seconds":120}
            compose={"services":{"dasd4b":{"command":["-m","/models/dasd4b.gguf","--cache-ram","1024"],
                      "ports":["127.0.0.1:19001:8080"],"mem_limit":"9g","cpus":3}}}
            (root/'compose.yml').write_text(yaml.safe_dump(compose))
            p=root/'policy.yml'
            p.write_text(yaml.safe_dump(policy))
            item=model_specs_from_compose(root/'compose.yml',load_policy(p))['dasd4b']
            self.assertIs(item.get('native_direct_api'),True)
            for value in ('true',1,None):
                policy['models']['dasd4b']['native_direct_api']=value
                p.write_text(yaml.safe_dump(policy))
                with self.assertRaisesRegex(ValueError,'INVALID_NATIVE_DIRECT_POLICY'):
                    load_policy(p)
            policy['models']={'coder':{'warm':False,'gate_port':18184,'native_direct_api':True}}
            p.write_text(yaml.safe_dump(policy))
            with self.assertRaisesRegex(ValueError,'INVALID_NATIVE_DIRECT_POLICY'):
                load_policy(p)

    def test_opt_in_uses_same_native_count_and_bound_generation(self):
        for model in ('deepseek4b','qwen38','dasd4b'):
            with self.subTest(model=model):
                self.configure(model)
                reasoning={"reasoning_budget_tokens":128} if model=='dasd4b' else {}
                headers={"X-AI-Core-Answer-Reserve-Tokens":"256"} if reasoning else {}
                body=self.body(**reasoning)
                status,_,raw=self.call('/v1/chat/completions/input_tokens',body,**headers)
                self.assertEqual(status,200)
                count=json.loads(raw)
                self.assertEqual(count['input_tokens'],3000)
                self.assertEqual(count['model'],body['model'])
                self.assertEqual(count['effective_max_tokens'],512)
                status,receipt,stream=self.call('/v1/chat/completions',dict(body,stream=True),**headers)
                self.assertEqual(status,200)
                self.assertEqual(json.loads(receipt['X-AI-Core-Local-Token-Budget']),
                                 {"context_tokens":8192,"effective_max_tokens":512})
                self.assertEqual(json.loads(receipt['X-AI-Core-Weight-Identity'])['status'],'NOT_VERIFIED')
                self.assertIn(b'[DONE]',stream)
                paths=[path for path,_ in self.fixture.backend_requests]
                self.assertEqual(paths,['/v1/chat/completions/input_tokens','/v1/chat/completions/input_tokens',
                                        '/v1/chat/completions'])
                self.assertEqual(self.fixture.backend_requests[-1][1],dict(body,stream=True))
                self.assertEqual(self.coord.active[model],0)

    def test_specialist_bare_native_rejects_untyped_thinking_before_dispatch(self):
        for model in ('deepseek4b','qwen38','dasd4b'):
            self.configure(model)
            for template in (None, [], {'enable_thinking':'false'}, {'enable_thinking':0}):
                for route in ('/v1/chat/completions/input_tokens','/v1/chat/completions'):
                    with self.subTest(model=model,template=template,route=route):
                        status,_,raw=self.call(route,self.body(reasoning_budget_tokens=128,chat_template_kwargs=template),
                            **{'X-AI-Core-Answer-Reserve-Tokens':'256'})
                        self.assertEqual(status,422,raw)
                        self.assertEqual(json.loads(raw)['error']['code'],'PERSONAL_PROFILE_THINKING_INVALID')
            self.assertEqual(self.fixture.backend_requests,[])
            self.assertEqual(self.coord.active[model],0)

    def test_specialist_bare_native_preserves_explicit_valid_thinking_wire(self):
        for model in ('deepseek4b','qwen38','dasd4b'):
            self.configure(model)
            for thinking,budget in ((True,128),(False,0)) if model!='dasd4b' else ((True,128),):
                with self.subTest(model=model,thinking=thinking):
                    self.fixture.backend_requests.clear()
                    body=self.body(reasoning_budget_tokens=budget,chat_template_kwargs={'enable_thinking':thinking})
                    headers={'X-AI-Core-Answer-Reserve-Tokens':'256'}
                    status,_,raw=self.call('/v1/chat/completions/input_tokens',body,**headers)
                    self.assertEqual(status,200,raw)
                    status,_,raw=self.call('/v1/chat/completions',body,**headers)
                    self.assertEqual(status,200,raw)
                    self.assertEqual([p for p,_ in self.fixture.backend_requests],
                        ['/v1/chat/completions/input_tokens','/v1/chat/completions/input_tokens','/v1/chat/completions'])
                    self.assertEqual(self.fixture.backend_requests[-1][1],body)
                    self.assertEqual(self.coord.active[model],0)

    def test_default_off_and_wrong_client_never_admit_specialist_preflight(self):
        self.configure('deepseek4b',False)
        status,_,_=self.call('/v1/chat/completions/input_tokens',self.body())
        self.assertEqual(status,403)
        self.configure('deepseek4b',True)
        for headers in ({'X-AI-Core-Client':'mimo-harness'},{'X-AI-Core-Client':'untrusted-tool'},
                        {'Authorization':'Bearer wrong'}):
            with self.subTest(headers=headers):
                status,_,_=self.call('/v1/chat/completions/input_tokens',self.body(),**headers)
                self.assertIn(status,(401,403))
        self.assertEqual(self.fixture.backend_requests,[])

    def test_mimo_existing_client_rechecks_actual_generation_lease_without_clamp(self):
        self.configure('mimo9b',False)
        headers={'X-AI-Core-Client':'mimo-harness'}
        body=self.body(reasoning_budget_tokens=128)
        status,_,raw=self.call('/v1/chat/completions/input_tokens',body,**headers)
        self.assertEqual(status,200)
        self.assertEqual(json.loads(raw)['effective_max_tokens'],512)
        status,receipt,raw=self.call('/v1/chat/completions',dict(body,stream=True),**headers)
        self.assertEqual(status,200)
        self.assertEqual(json.loads(receipt['X-AI-Core-Local-Token-Budget'])['effective_max_tokens'],512)
        self.assertIn(b'[DONE]',raw)
        self.assertEqual([path for path,_ in self.fixture.backend_requests],
                         ['/v1/chat/completions/input_tokens','/v1/chat/completions/input_tokens','/v1/chat/completions'])
        self.fixture.backend_requests.clear()
        status,_,raw=self.call('/v1/chat/completions',dict(body,max_tokens=8192),**headers)
        self.assertEqual(status,422)
        self.assertEqual(json.loads(raw)['error']['code'],'LOCAL_CHAT_CONTEXT_INSUFFICIENT')
        self.assertEqual([path for path,_ in self.fixture.backend_requests],['/v1/chat/completions/input_tokens'])
        self.assertEqual(self.coord.active['mimo9b'],0)

    def test_partial_budget_rejected_under_generation_lease_without_dispatch(self):
        self.configure('qwen38')
        status,_,raw=self.call('/v1/chat/completions',self.body(max_tokens=8192,stream=True))
        self.assertEqual(status,422)
        value=json.loads(raw)
        self.assertEqual(value['error']['code'],'LOCAL_CHAT_CONTEXT_INSUFFICIENT')
        self.assertEqual(value['token_budget']['effective_max_tokens'],5160)
        self.assertEqual([path for path,_ in self.fixture.backend_requests],['/v1/chat/completions/input_tokens'])
        self.assertEqual(self.coord.active['qwen38'],0)

    def test_dasd_requires_valid_answer_reserve_and_rejects_tools(self):
        self.configure('dasd4b')
        cases=[(self.body(reasoning_budget_tokens=300),{},'NATIVE_DIRECT_ANSWER_RESERVE_INVALID'),
               (self.body(reasoning_budget_tokens=300),{'X-AI-Core-Answer-Reserve-Tokens':'256'},'NATIVE_DIRECT_ANSWER_RESERVE_INVALID'),
               (self.body(reasoning_budget_tokens=128,thinking_budget_tokens=128),{'X-AI-Core-Answer-Reserve-Tokens':'256'},'NATIVE_DIRECT_REASONING_BUDGET_INVALID'),
               (self.body(reasoning_budget_tokens=128,tools=[{'type':'function'}]),{'X-AI-Core-Answer-Reserve-Tokens':'256'},'NATIVE_DIRECT_TOOLS_NOT_SUPPORTED')]
        for body,headers,code in cases:
            for path in ('/v1/chat/completions/input_tokens','/v1/chat/completions'):
                with self.subTest(code=code,path=path):
                    status,_,raw=self.call(path,body,**headers)
                    self.assertEqual(status,422)
                    self.assertEqual(json.loads(raw)['error']['code'],code)
        self.assertEqual(self.fixture.backend_requests,[])
        self.assertEqual(self.coord.active['dasd4b'],0)

class FormalSpecialistRouteParityTests(unittest.TestCase):
    setUp=NativeDirectApiTests.setUp
    tearDown=NativeDirectApiTests.tearDown
    call=NativeDirectApiTests.call

    def configure(self,model,enabled=True,formal=True):
        from runtime.personal_inference_profile import PERSONAL_IDENTITIES
        item=dict(specs()['coder'],service=model,model_id=PERSONAL_IDENTITIES[model][0],
                  gate_port=PERSONAL_IDENTITIES[model][1],warm=False,
                  backend_port=self.fixture.backend.server_address[1])
        if enabled:item['native_direct_api']=True
        self.driver=FakeDriver()
        self.coord=Coordinator({model:item},self.driver,max_loaded=1,max_active=1,personal_model_resource_profile=formal)
        self.fixture.gate.RequestHandlerClass=make_handler(self.coord,model,'EXISTING_TEST_KEY_12345')
        self.fixture.backend_requests.clear()
        return {'model':item['model_id'],'messages':[{'role':'user','content':'native-count'}],
                'max_tokens':512,'stream':False}

    def test_formal_specialist_generation_cannot_bypass_native_preflight_route(self):
        for model in ('deepseek4b','qwen38'):
            for enabled,client in ((True,'default'),(True,'mimo-harness'),(True,'untrusted-tool'),(False,'debug-ai')):
                with self.subTest(model=model,enabled=enabled,client=client):
                    body=self.configure(model,enabled)
                    for route in ('/v1/chat/completions/input_tokens','/v1/chat/completions'):
                        status,_,raw=self.call(route,body,**{'X-AI-Core-Client':client})
                        self.assertEqual(status,403,raw)
                        self.assertEqual(json.loads(raw),{'error':{'code':'NATIVE_DIRECT_API_NOT_ADMITTED'}})
                    self.assertEqual(self.fixture.backend_requests,[])
                    self.assertEqual(self.driver.ops,[])
                    self.assertEqual(self.coord.active[model],0)

    def test_formal_specialist_existing_debug_ai_and_legacy_nonpersonal_unchanged(self):
        for model in ('deepseek4b','qwen38'):
            with self.subTest(model=model):
                body=self.configure(model)
                status,_,raw=self.call('/v1/chat/completions/input_tokens',body)
                self.assertEqual(status,200,raw)
                status,h,raw=self.call('/v1/chat/completions',body)
                self.assertEqual(status,200,raw)
                self.assertEqual(json.loads(h['X-AI-Core-Local-Token-Budget'])['effective_max_tokens'],512)
                self.assertEqual(json.loads(h['X-AI-Core-Weight-Identity'])['status'],'NOT_VERIFIED')
                self.assertEqual([p for p,_ in self.fixture.backend_requests],['/v1/chat/completions/input_tokens']*2+['/v1/chat/completions'])
                self.assertEqual(self.coord.active[model],0)
                body=self.configure(model,formal=False)
                status,h,raw=self.call('/v1/chat/completions',body,**{'X-AI-Core-Client':'default'})
                self.assertEqual(status,200,raw)
                self.assertNotIn('X-AI-Core-Local-Token-Budget',h)
                self.assertEqual([p for p,_ in self.fixture.backend_requests],['/v1/chat/completions'])

    def test_formal_specialist_missing_client_header_rejected_before_lease(self):
        for model in ('deepseek4b','qwen38'):
            with self.subTest(model=model):
                body=self.configure(model)
                for route in ('/v1/chat/completions/input_tokens','/v1/chat/completions'):
                    req=request.Request(self.fixture.base+route,data=json.dumps(body).encode(),
                       headers={'Authorization':'Bearer EXISTING_TEST_KEY_12345','Content-Type':'application/json'})
                    with self.assertRaises(error.HTTPError) as caught:
                        request.urlopen(req,timeout=3)
                    self.assertEqual(caught.exception.code,403)
                    self.assertEqual(json.loads(caught.exception.read()),{'error':{'code':'NATIVE_DIRECT_API_NOT_ADMITTED'}})
                self.assertEqual(self.fixture.backend_requests,[])
                self.assertEqual(self.driver.ops,[])
                self.assertEqual(self.coord.active[model],0)

