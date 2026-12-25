"""Legacy two-client single-model smoke, never E09/physical evidence."""
import contextlib
import io
import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
with patch.dict(os.environ,{'AI_CORE_API_KEY':'LOCAL_FIXTURE_ONLY_KEY'}):
    import host_shared_admission_metrics_acceptance as probe
MODEL='/models/granite-4.2-8b-Q4_K_M.gguf'

class Response(io.BytesIO):
    status=200
    def __enter__(self):return self
    def __exit__(self,*args):self.close()

def response(value):
    return Response(json.dumps(value).encode())

def metrics(n,s,f,*,other=0):
    return {'persistence':'READY','window_capacity':256,'window_completed':n+other,
        'model_metrics':{'granite':{'completed':n,'success':s,'failed':f,
           'stream_first_token_ms_p50':4,'latency_ms_p95':7},
           'coder':{'completed':other,'success':other,'failed':0}}}

def state():
    return {'resident':['granite'],'active':{'granite':0,'coder':0},'handoff':None,'recovery_pending':[]}

def resources():
    return {'active':{'granite':0,'coder':0},'queued':0,'admission_inflight':0,'transitioning':[],'recovery_pending':[]}

class LegacyAdmissionEvidenceTests(unittest.TestCase):
    def invoke(self,before,after,*,model=MODEL,initial=None,final=None,initial_resources=None,final_resources=None,
               responses=None):
        observations=[initial or state(),final or state()]
        res=[initial_resources or resources(),final_resources or resources()]
        def query(base,path,*args,**kwargs):
            if path=='/v1/models':return response({'data':[{'id':model}]})
            if path=='/internal/handoff/status':return response(observations.pop(0))
            if path=='/internal/resources/status':return response(res.pop(0))
            if path=='/health':return response({'status':'ok','gate_model':'granite'})
            raise AssertionError(path)
        def generation(client,model,stream):
            return {'ok':True,'client':client,'stream':stream,'tokens':None,'elapsed_ms':100} if responses is None else responses[stream]
        stdout=io.StringIO()
        with patch.object(probe,'query',side_effect=query),patch.object(probe,'snapshot',side_effect=[before,after]),patch.object(probe,'run_one',side_effect=generation) as run,contextlib.redirect_stdout(stdout):
            rc=probe.main()
        return rc,json.loads(stdout.getvalue()),run.call_count

    def test_serial_two_client_success_cannot_claim_physical_or_e09(self):
        rc,value,n=self.invoke(metrics(3,3,0),metrics(5,5,0))
        self.assertEqual((rc,n),(0,2));self.assertEqual(value['result'],'PASS')
        self.assertEqual(value['acceptance_scope'],'LEGACY_SINGLE_MODEL_TWO_CLIENT_COMPLETION')
        self.assertEqual(value['offered_requests'],2)
        self.assertEqual(value['distinct_model_count'],1)
        self.assertEqual(value['physical_overlap_status'],'NOT_MEASURED')
        self.assertEqual(value['e09_status'],'NOT_EVALUATED')
        self.assertIs(value['formal_acceptance_claimed'],False)
        self.assertEqual(value['metrics_attribution'],'WINDOW_AGGREGATES_ONLY')

    def test_prior_success_or_other_model_delta_does_not_pass(self):
        for after in (metrics(3,3,0,other=2),metrics(5,3,2),metrics(6,6,0),metrics(5,5,0,other=1)):
            with self.subTest(after=after):
                rc,value,_=self.invoke(metrics(3,3,0),after)
                self.assertEqual(rc,2);self.assertEqual(value['result'],'FAIL')
                self.assertEqual(value['e09_status'],'NOT_EVALUATED')

    def test_unrelated_model_or_queued_before_no_dispatch(self):
        for kwargs in ({'model':'/models/unrelated.gguf'}, {'initial_resources':dict(resources(),queued=1)},
                       {'initial':dict(state(),active={'granite':1,'coder':0})}):
            with self.subTest(kwargs=kwargs):
                rc,value,n=self.invoke(metrics(3,3,0),metrics(5,5,0),**kwargs)
                self.assertNotEqual(rc,0);self.assertEqual(n,0)
                self.assertEqual(value['offered_requests'],0)
                self.assertEqual(value['e09_status'],'NOT_EVALUATED')

    def test_real_http_serial_provider_remains_smoke_only(self):
        # Single-threaded HTTP backend: two offered client requests cannot
        # overlap their generation handlers. Exercise real urllib + script
        # main, not a mocked run_one or a physical model.
        events=[];completed=0
        class Handler(BaseHTTPRequestHandler):
            def log_message(self,*_):pass
            def send(self,obj,ctype='application/json'):
                raw=obj if isinstance(obj,bytes) else json.dumps(obj).encode()
                self.send_response(200);self.send_header('Content-Type',ctype)
                self.send_header('Content-Length',str(len(raw)));self.end_headers();self.wfile.write(raw)
            def do_GET(self):
                values={'/health':{'status':'ok','gate_model':'granite'},
                  '/v1/models':{'data':[{'id':MODEL}]},
                  '/internal/handoff/status':state(),'/internal/resources/status':resources(),
                  '/internal/metrics/status':metrics(completed,completed,0)}
                self.send(values[self.path])
            def do_POST(self):
                nonlocal completed
                body=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                events.append(('start',body['stream']))
                if body['stream']:
                    result=b'data: {"choices":[{"delta":{"content":"4"},"finish_reason":null}]}\n\ndata: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n'
                    self.send(result,'text/event-stream')
                else:
                    self.send({'choices':[{'message':{'content':'4'},'finish_reason':'stop'}],'usage':{'completion_tokens':1}})
                completed+=1;events.append(('end',body['stream']))
        server=HTTPServer(('127.0.0.1',0),Handler)
        thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        root='http://127.0.0.1:'+str(server.server_address[1]);stdout=io.StringIO()
        try:
            with patch.object(probe,'ROOT',root),patch.object(probe,'METRICS_ROOT',root),contextlib.redirect_stdout(stdout):
                self.assertEqual(probe.main(),0)
            value=json.loads(stdout.getvalue())
            self.assertEqual([event for event,_ in events],['start','end','start','end'])
            self.assertEqual(value['offered_requests'],2)
            self.assertEqual(value['physical_overlap_status'],'NOT_MEASURED')
            self.assertEqual(value['e09_status'],'NOT_EVALUATED')
            self.assertIs(value['formal_acceptance_claimed'],False)
        finally:
            server.shutdown();server.server_close();thread.join(2)

    def test_generation_content_must_match_visible_fixed_oracle(self):
        wrong=response({'choices':[{'message':{'content':'5'},'finish_reason':'stop'}],'usage':{'completion_tokens':1}})
        with patch.object(probe,'query',return_value=wrong):
            self.assertFalse(probe.run_one('test',MODEL,False)['ok'])
        right=Response(b'data: {"choices":[{"delta":{"content":"4"},"finish_reason":null}]}\n\ndata: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n')
        with patch.object(probe,'query',return_value=right):
            self.assertTrue(probe.run_one('test',MODEL,True)['ok'])
        wrong=Response(b'data: {"choices":[{"delta":{"content":"5"},"finish_reason":null}]}\n\ndata: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n')
        with patch.object(probe,'query',return_value=wrong):
            self.assertFalse(probe.run_one('test',MODEL,True)['ok'])
