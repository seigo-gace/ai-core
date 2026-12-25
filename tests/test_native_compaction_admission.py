"""Actual local HTTP common Gate, pinned public projection, synthetic token oracle.
No trained model, no physical latency claim. Generation still remeasures.
"""
import copy, hashlib, json, tempfile, unittest
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from runtime.mimo_harness import (HarnessError, _admit_local_compaction_projection,
    _commit_admitted_local_compaction, _local_compaction_fallback_allowed,
    _mimocode_local_compaction_projection, _archive_index_message, preflight_budget)
import test_personal_native_gate as fixture

KEY='EXISTING_TEST_KEY_12345'
class Agent:
    def __init__(self,messages):self.messages=messages;self._compact_count=0;self.logged=[]
    def add_message(self,role,content):
        self.messages.append({'role':role,'content':content});self.logged.append((role,content))

class ExactLocalCompactionTests(unittest.TestCase):
    def setUp(self):
        self.f=fixture.NativeDirectApiTests('test_default_off_and_wrong_client_never_admit_specialist_preflight')
        self.f.setUp();self.f.configure('mimo9b',False)
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        self.original=[{'role':'system','content':'system'}, {'role':'user','content':'Return only 60%.'},
            {'role':'assistant','content':'old work'*500}, {'role':'user','content':'Keep exact evidence.'}]
        raw=b'exact prior observation';p=self.root/'retained.txt';p.write_bytes(raw)
        self.records=[{'source':'read','sha256':hashlib.sha256(raw).hexdigest(),'bytes':len(raw),'archive_path':str(p)}]
        self.agent=Agent(copy.deepcopy(self.original));self.indexes={};self.fixture_fault=False;self.no_fit=False
        self.provider()
    def tearDown(self):self.f.tearDown();self.temp.cleanup()
    def provider(self):
        outer=self;observed=self.f.fixture.backend_requests
        class Backend(BaseHTTPRequestHandler):
            def log_message(self,*_):pass
            def do_GET(self):self.reply(200,{'default_generation_settings':{'n_ctx':8192},'total_slots':1})
            def do_POST(self):
                obj=json.loads(self.rfile.read(int(self.headers['Content-Length'])));observed.append((self.path,obj))
                has_anchor=any(m.get('content','').startswith('[retained source observation index]') for m in obj['messages'])
                # Stable synthetic *wire-observable* token oracle; anchor moves count.
                count=300+(37 if has_anchor else 0)
                if outer.no_fit and has_anchor:count=8000
                if self.path=='/v1/chat/completions/input_tokens':
                    if outer.fixture_fault:self.reply(503,{'error':'unavailable'});return
                    self.reply(200,{'input_tokens':count})
                elif self.path=='/v1/chat/completions':
                    self.reply(200,{'choices':[{'message':{'content':'60%'},'finish_reason':'stop'}],
                                    'usage':{'prompt_tokens':count,'completion_tokens':2}})
                else:raise AssertionError(self.path)
            def reply(self,status,data):
                raw=json.dumps(data).encode();self.send_response(status);self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(raw)));self.end_headers();self.wfile.write(raw)
        self.f.fixture.backend.RequestHandlerClass=Backend
    def admit(self,messages):
        return preflight_budget(base_url=self.f.fixture.base+'/v1',api_key=KEY,
            model=self.f.coord.specs['mimo9b']['model_id'],messages=messages,
            request_kwargs={'max_tokens':512,'temperature':0.4,'cache_prompt':False},
            expected_context_window=8192,timeout=3,wait_ms=0)
    def prepare(self,records):return _admit_local_compaction_projection(self.agent.messages,records,self.root,self.admit,max_user_tokens=4096)
    def test_exact_anchored_body_native_once_then_generation_remeasures_same_body(self):
        prepared=self.prepare(self.records)
        self.assertEqual(self.agent.messages,self.original);self.assertEqual(self.agent._compact_count,0);self.assertEqual(self.indexes,{})
        self.assertEqual(prepared[1]['input_tokens'],337)
        result,receipt=_commit_admitted_local_compaction(self.agent,prepared,self.indexes)
        self.assertEqual(self.agent._compact_count,1);self.assertEqual(len(self.agent.logged),1)
        self.assertEqual(len(self.indexes),1);self.assertEqual(result['input_tokens'],337);self.assertFalse(receipt['generative'])
        self.assertEqual(self.agent.messages,prepared[0]);self.assertIn('Return only 60%.',[m.get('content') for m in self.agent.messages])
        body=self.f.body(messages=self.agent.messages,temperature=0.4,cache_prompt=False)
        status,_,raw=self.f.call('/v1/chat/completions',body,**{'X-AI-Core-Client':'mimo-harness'})
        self.assertEqual(status,200,raw);self.assertEqual(json.loads(raw)['choices'][0]['message']['content'],'60%')
        calls=self.f.fixture.backend_requests;self.assertEqual([p for p,_ in calls],['/v1/chat/completions/input_tokens','/v1/chat/completions/input_tokens','/v1/chat/completions'])
        self.assertEqual(calls[0][1],calls[1][1]);self.assertEqual(calls[1][1],calls[2][1]);self.assertEqual(self.f.coord.active['mimo9b'],0)
    def test_previous_admission_before_anchor_observed_smaller_wrong_count(self):
        # Reproduce exact prior two-step ordering under the real local Gate.
        projected,_=_mimocode_local_compaction_projection(self.original)
        prior=self.admit(projected);anchor=_archive_index_message(self.records,self.root)
        final=[*projected,{'role':'user','content':anchor}];again=self.admit(final)
        self.assertEqual(prior['input_tokens'],300);self.assertEqual(again['input_tokens'],337)
        self.assertEqual(len(self.f.fixture.backend_requests),2)
        self.assertNotEqual(self.f.fixture.backend_requests[0][1]['messages'],self.f.fixture.backend_requests[1][1]['messages'])
    def test_anchor_capacity_rejects_before_generation_and_no_commit(self):
        self.no_fit=True
        with self.assertRaises(HarnessError) as ex:self.prepare(self.records)
        self.assertTrue(_local_compaction_fallback_allowed(ex.exception));self.assertEqual(self.agent.messages,self.original);self.assertEqual(self.agent._compact_count,0);self.assertEqual(self.indexes,{})
        self.assertEqual([p for p,_ in self.f.fixture.backend_requests],['/v1/chat/completions/input_tokens']);self.assertEqual(self.f.coord.active['mimo9b'],0)
    def test_unknown_token_transport_does_not_authorize_summary_fallback(self):
        self.fixture_fault=True
        with self.assertRaises(HarnessError) as ex:self.prepare(self.records)
        self.assertFalse(_local_compaction_fallback_allowed(ex.exception));self.assertEqual(self.agent.messages,self.original);self.assertEqual(self.agent._compact_count,0);self.assertEqual(self.indexes,{})
        self.assertEqual([p for p,_ in self.f.fixture.backend_requests],['/v1/chat/completions/input_tokens'])
    def test_public_add_message_body_change_is_not_committed(self):
        prepared=self.prepare(self.records)
        def changed(role,content):self.agent.messages.append({'role':role,'content':content+' unexpected'})
        self.agent.add_message=changed
        with self.assertRaisesRegex(HarnessError,'MIMO_LOCAL_COMPACTION_BODY_CHANGED'):_commit_admitted_local_compaction(self.agent,prepared,self.indexes)
        self.assertEqual(self.agent.messages,self.original);self.assertEqual(self.agent._compact_count,0);self.assertEqual(self.indexes,{})
    def test_non_reduction_keeps_original_counter_and_indexes_without_second_preflight(self):
        prepared=self.prepare(self.records)
        self.assertIsNone(_commit_admitted_local_compaction(self.agent,prepared,self.indexes,require_reduction_from=337))
        self.assertEqual(self.agent.messages,self.original);self.assertEqual(self.agent._compact_count,0);self.assertEqual(self.indexes,{})
        self.assertEqual(self.agent.logged,[]);self.assertEqual(len(self.f.fixture.backend_requests),1)
    def test_no_anchor_still_native_admits_once_without_commit(self):
        prepared=self.prepare([]);self.assertEqual(prepared[1]['input_tokens'],300);self.assertEqual(len(self.f.fixture.backend_requests),1)
        self.assertEqual(self.agent.messages,self.original);self.assertEqual(self.agent._compact_count,0);self.assertEqual(self.indexes,{})
        _commit_admitted_local_compaction(self.agent,prepared,self.indexes)
        self.assertEqual(self.agent.messages,prepared[0]);self.assertEqual(self.agent.logged,[]);self.assertEqual(len(self.f.fixture.backend_requests),1)
if __name__=='__main__':unittest.main()
