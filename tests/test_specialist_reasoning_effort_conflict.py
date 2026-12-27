"""Exact b13409 top-level off overrides template enable_thinking; local HTTP only."""
import json,unittest
import test_inference_support_gate as fixtures
from runtime.model_gate import Coordinator,make_handler
from test_model_gate import FakeDriver
from runtime.personal_inference_profile import PERSONAL_IDENTITIES
class Tests(unittest.TestCase):
 setUp=fixtures.InferenceSupportGateTests.setUp
 tearDown=fixtures.InferenceSupportGateTests.tearDown
 configure=fixtures.InferenceSupportGateTests.configure
 body=fixtures.InferenceSupportGateTests.body
 support=fixtures.InferenceSupportGateTests.support
 call=fixtures.InferenceSupportGateTests.call
 def denied(self,body,headers=None):
  for route in ('/v1/chat/completions/input_tokens','/v1/chat/completions'):
   self.fixture.backend_requests.clear();code,_,raw=self.call(route,body,**(headers or {}))
   self.assertEqual(code,422,raw);self.assertEqual(json.loads(raw)['error']['code'],'PERSONAL_PROFILE_THINKING_CONFLICT')
   self.assertEqual(self.fixture.backend_requests,[]);self.assertEqual(self.coord.active[self.model],0)
 def cold(self):
  item=dict(self.coord.specs[self.model],warm=False,gate_port=PERSONAL_IDENTITIES[self.model][1]);driver=FakeDriver()
  self.coord=Coordinator({self.model:item},driver,max_loaded=1,max_active=1,personal_model_resource_profile=True)
  self.fixture.gate.RequestHandlerClass=make_handler(self.coord,self.model,'EXISTING_TEST_KEY_12345')
  return driver
 def test_dasd_explicit_and_native_ceiling_cannot_disable_thinking(self):
  for effort in ('none','off'):
   self.configure('dasd4b');self.coord.specs[self.model]['native_inference_defaults']={'temperature':1.0,'top_p':1.0,'enable_thinking':True};driver=self.cold()
   self.denied(self.body(ai_core_inference=self.support(),reasoning_budget_tokens=128,reasoning_effort=effort))
   self.denied(self.body(max_tokens=1024,ai_core_inference=self.support('native_ceiling',768),reasoning_effort=effort))
   self.assertEqual(driver.ops,[])
 def test_dasd_zero_native_reasoning_forces_immediate_end_and_must_not_be_admitted(self):
  # b13409 budget=0 forces the reasoning end when tags apply. The native
  # DASD thinking-only owner contract cannot admit this contradictory intent.
  # Actual application is not claimed by this scripted provider fixture.
  for field in ('reasoning_budget_tokens','thinking_budget_tokens'):
   for formal in (True,False):
    with self.subTest(field=field,formal=formal):
     self.configure('dasd4b');self.coord.specs[self.model]['native_inference_defaults']={'temperature':1.0,'top_p':1.0,'enable_thinking':True}
     if formal:
      driver=self.cold();options={'ai_core_inference':self.support()};headers={}
     else:
      options={'temperature':1.0,'top_p':1.0,'chat_template_kwargs':{'enable_thinking':True}};headers={'X-AI-Core-Answer-Reserve-Tokens':'256'}
     for route in ('/v1/chat/completions/input_tokens','/v1/chat/completions'):
      with self.subTest(route=route):
       self.fixture.backend_requests.clear();status,_,raw=self.call(route,self.body(**options,**{field:0}),**headers)
       self.assertEqual(status,422,raw);self.assertEqual(json.loads(raw)['error']['code'],'PERSONAL_PROFILE_DASD_THINKING_REQUIRED')
       self.assertEqual(self.fixture.backend_requests,[]);self.assertEqual(self.coord.active[self.model],0)
     if formal:self.assertEqual(driver.ops,[])
 def test_dasd_positive_native_reasoning_and_explicit_zero_for_other_models_remain(self):
  for field in ('reasoning_budget_tokens','thinking_budget_tokens'):
   self.configure('dasd4b');self.coord.specs[self.model]['native_inference_defaults']={'temperature':1.0,'top_p':1.0,'enable_thinking':True}
   for body in (self.body(ai_core_inference=self.support(),**{field:1}),self.body(max_tokens=1024,ai_core_inference=self.support('native_ceiling',768))):
    for route in ('/v1/chat/completions/input_tokens','/v1/chat/completions'):
     status,_,raw=self.call(route,body);self.assertEqual(status,200,raw)
    self.assertEqual(self.fixture.backend_requests[-1][1]['reasoning_budget_tokens'],1 if field in body else 256)
   self.configure('dasd4b',False)
   body=self.body(**{field:0});status,_,raw=self.call('/v1/chat/completions',body,**{'X-AI-Core-Client':'default'})
   self.assertEqual(status,200,raw);self.assertEqual(self.fixture.backend_requests[-1][1],body)
  for model in ('deepseek4b','qwen38','mimo9b'):
   self.configure(model)
   body=self.body(ai_core_inference=self.support(),reasoning_budget_tokens=0,chat_template_kwargs={'enable_thinking':False})
   for route in ('/v1/chat/completions/input_tokens','/v1/chat/completions'):
    status,_,raw=self.call(route,body);self.assertEqual(status,200,raw)
   self.assertEqual(self.fixture.backend_requests[-1][1]['reasoning_budget_tokens'],0)
 def test_other_specialists_true_or_positive_reasoning_cannot_be_overridden(self):
  for model in ('deepseek4b','qwen38'):
   for effort in ('none','off'):
    self.configure(model);driver=self.cold()
    self.denied(self.body(ai_core_inference=self.support(),reasoning_budget_tokens=128,reasoning_effort=effort))
    self.denied(self.body(ai_core_inference=self.support(),chat_template_kwargs={'enable_thinking':True},reasoning_effort=effort))
    self.denied(self.body(reasoning_budget_tokens=128,reasoning_effort=effort),{'X-AI-Core-Answer-Reserve-Tokens':'256'})
    self.assertEqual(driver.ops,[])
 def test_mimo_opt_in_auto_or_explicit_positive_cannot_be_overridden(self):
  for effort in ('none','off'):
   self.configure('mimo9b');driver=self.cold()
   self.denied(self.body(max_tokens=1024,ai_core_inference=self.support('auto'),reasoning_effort=effort))
   self.denied(self.body(ai_core_inference=self.support(),reasoning_budget_tokens=128,reasoning_effort=effort))
   self.denied(self.body(ai_core_inference=self.support(),chat_template_kwargs={'enable_thinking':True},reasoning_effort=effort))
   self.assertEqual(driver.ops,[])
 def test_mimo_explicit_no_thinking_and_bare_legacy_remain(self):
  self.configure('mimo9b')
  body=self.body(ai_core_inference=self.support(),chat_template_kwargs={'enable_thinking':False},reasoning_budget_tokens=0,reasoning_effort='none')
  for route in ('/v1/chat/completions/input_tokens','/v1/chat/completions'):
   code,_,raw=self.call(route,body);self.assertEqual(code,200,raw)
  self.assertEqual(self.fixture.backend_requests[-1][1]['reasoning_effort'],'none')
  self.configure('mimo9b',False)
  body=self.body(reasoning_budget_tokens=0,chat_template_kwargs={'enable_thinking':False},reasoning_effort='off')
  for route in ('/v1/chat/completions/input_tokens','/v1/chat/completions'):
   code,_,raw=self.call(route,body,**{'X-AI-Core-Client':'mimo-harness'});self.assertEqual(code,200,raw)
  self.assertTrue(all(payload==body for _,payload in self.fixture.backend_requests))
 def test_noncontradictory_native_intent_and_legacy_preserved(self):
  for model in ('deepseek4b','qwen38'):
   self.configure(model)
   for reasoning,thinking,effort in ((0,False,'none'),(128,True,'medium')):
    body=self.body(ai_core_inference=self.support(),reasoning_budget_tokens=reasoning,chat_template_kwargs={'enable_thinking':thinking},reasoning_effort=effort)
    for route in ('/v1/chat/completions/input_tokens','/v1/chat/completions'):
     code,_,raw=self.call(route,body);self.assertEqual(code,200,raw)
    self.assertEqual(self.fixture.backend_requests[-1][1]['reasoning_effort'],effort)
    self.assertEqual(self.fixture.backend_requests[-1][1]['reasoning_budget_tokens'],reasoning)
   self.configure(model,False)
   body=self.body(reasoning_budget_tokens=128,reasoning_effort='none')
   code,h,raw=self.call('/v1/chat/completions',body,**{'X-AI-Core-Client':'default'});self.assertEqual(code,200,raw)
   self.assertNotIn('X-AI-Core-Local-Token-Budget',h);self.assertEqual(self.fixture.backend_requests[-1][1],body)
if __name__=='__main__':unittest.main()
