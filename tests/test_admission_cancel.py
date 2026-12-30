"""Admission cancellation: real local Gate HTTP, fake backend/driver, no model."""
import errno
import hashlib
import os
import http.client
import json
import secrets
import socket
import struct
import threading
import time
import unittest
from pathlib import Path
import sys
from http.server import ThreadingHTTPServer
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from runtime import model_gate as gate

class Driver:
    def __init__(self, names=()):
        self.loaded=set(names)
        self.ops=[]
        self.start_entered=threading.Event()
        self.start_release=None
    def running(self,spec): return spec['service'] in self.loaded
    def healthy(self,spec): return True
    def start(self,spec):
        self.ops.append(('start',spec['service']))
        self.start_entered.set()
        if self.start_release is not None:
            if not self.start_release.wait(5): raise RuntimeError('test timeout')
        self.loaded.add(spec['service'])
    def stop(self,spec):
        self.ops.append(('stop',spec['service']))
        self.loaded.remove(spec['service'])

def specs():
    return {n:{'service':n,'model_id':'/models/'+n+'.gguf','backend_port':20000+i,
               'gate_port':21000+i,'warm':False,'memory_limit_bytes':9216000000,'cpu_limit':3.0}
            for i,n in enumerate(('granite','qwen3','mimo9b'))}

class FakeBackend:
    def __init__(self, *, block=False, error=False):
        self.calls=[]
        self.entered=threading.Event()
        self.resume=threading.Event()
        self.block=block
        self.error=error
    def request(self, method, path, body=None, headers=None):
        self.calls.append((method,path))
        self.entered.set()
        if self.block and not self.resume.wait(5): raise RuntimeError('fixture timeout')
        if self.error: raise TimeoutError('fixture dispatch failure')
    def getresponse(self):
        body=json.dumps({'model':'/models/granite.gguf','choices':[{'finish_reason':'stop','message':{'content':'synthetic'}}],
                         'usage':{'prompt_tokens':1,'completion_tokens':1,'total_tokens':2}}).encode()
        class Response:
            status=200
            def getheader(self,k,default=None):return {'content-type':'application/json','content-length':str(len(body))}.get(k.lower(),default)
            def getheaders(self):return [('Content-Type','application/json'),('Content-Length',str(len(body)))]
            def read(self,*args):return body
        return Response()
    def close(self):pass

class AdmissionCancelTests(unittest.TestCase):
    def setUp(self):
        self.driver=Driver(('granite','qwen3','mimo9b'))
        self.c=gate.Coordinator(specs(),self.driver,max_loaded=3,max_active=1)
        self.backend=FakeBackend()
        self.servers=[]
        self.threads=[]
        self.key='fixture-owner-bearer'
        self.port=self.start_gate('granite')
        self.other_port=self.start_gate('qwen3')
        self.native_port=self.start_gate('mimo9b')
        self.patcher=patch.object(gate,'backend_http_connection',side_effect=lambda *a,**k:self.backend)
        self.patcher.start()
        self.addCleanup(self.patcher.stop)
    def start_gate(self,model):
        s=ThreadingHTTPServer(('127.0.0.1',0),gate.make_handler(self.c,model,self.key))
        s.daemon_threads=True
        th=threading.Thread(target=s.serve_forever,daemon=True)
        th.start()
        self.servers.append((s,th))
        self.addCleanup(s.server_close)
        self.addCleanup(s.shutdown)
        return s.server_address[1]
    def wire(self,port,path,body=None,*,headers=None,key=None):
        c=http.client.HTTPConnection('127.0.0.1',port,timeout=6)
        h={'Authorization':'Bearer '+(self.key if key is None else key),'Content-Type':'application/json'}
        h.update(headers or {})
        try:
            c.request('GET' if body is None else 'POST',path,None if body is None else json.dumps(body),h)
            r=c.getresponse()
            return r.status,json.loads(r.read())
        finally:c.close()
    def ticket(self):
        v=self.c.admission_cancel_challenge()
        return f"{v['epoch']}:{v['issued_at']}:{secrets.token_hex(16)}",secrets.token_hex(32)
    def headers(self,ticket,client='client-a',wait=3000):
        i,k=ticket
        return {'X-AI-Core-Client':client,'X-AI-Core-Wait-Ms':str(wait),'X-AI-Core-Admission-ID':i,
                'X-AI-Core-Cancel-Capability':k}
    def generate(self,ticket=None,*,port=None,model='granite',client='client-a',wait=3000,stream=False):
        headers=self.headers(ticket,client,wait) if ticket else {'X-AI-Core-Client':client,'X-AI-Core-Wait-Ms':str(wait)}
        return self.wire(port or self.port,'/v1/chat/completions',
            {'model':'/models/'+model+'.gguf','messages':[{'role':'user','content':'synthetic'}],'max_tokens':16,'stream':stream},headers=headers)
    def cancel(self,ticket,*,port=None,client='client-a',key=None,capability=None):
        i,k=ticket
        return self.wire(port or self.port,'/internal/admission/cancel',
                         {'admission_id':i,'cancel_capability':k if capability is None else capability},
                         headers={'X-AI-Core-Client':client},key=key)
    def fork(self,fn):
        result=[]
        def run():
            try:result.append(fn())
            except BaseException as e:result.append(e)
        t=threading.Thread(target=run,daemon=True);t.start()
        self.threads.append(t)
        return t,result
    def wait_for(self,predicate,seconds=4):
        end=time.monotonic()+seconds
        while not predicate():
            if time.monotonic()>end:self.fail('fixture predicate deadline')
            time.sleep(.01)
    def done(self,t,r):
        t.join(5);self.assertFalse(t.is_alive());self.assertEqual(len(r),1)
        if isinstance(r[0],BaseException):raise r[0]
        return r[0]
    def assert_idle(self):
        self.assertEqual(sum(self.c.active.values()),0)
        self.assertEqual(self.c.waiters,[])
        self.assertEqual(self.c.waiter_clients,{})
        self.assertEqual(self.c.waiter_models,{})
        self.assertEqual(self.c.waiter_admissions,{})
        self.assertEqual(self.c.waiter_inflight,set())
    def test_queue_cancel_exact_capability_wrong_auth_caller_model_and_no_post(self):
        ticket=self.ticket()
        self.c.acquire('qwen3')
        try:
            t,r=self.fork(lambda:self.generate(ticket))
            self.wait_for(lambda:len(self.c.waiters)==1)
            self.assertEqual(self.cancel(ticket,key='wrong')[0],401)
            self.assertEqual(self.cancel(ticket,capability=secrets.token_hex(32))[0],404)
            self.assertEqual(self.cancel(ticket,client='client-b')[0],404)
            self.assertEqual(self.cancel(ticket,port=self.other_port)[0],404)
            status,receipt=self.cancel(ticket)
            self.assertEqual(status,200)
            self.assertEqual(receipt['dispatch_status'],'NOT_STARTED')
            self.assertEqual(receipt['lease_release'],'PENDING')
            self.assertNotIn(ticket[1],json.dumps(receipt))
            status,body=self.done(t,r)
            self.assertEqual((status,body['error']['code'],body['generation_outcome']),
                             (409,'ADMISSION_CANCELLED_BEFORE_DISPATCH','NOT_EXECUTED'))
            self.assertEqual(self.backend.calls,[])
            self.assertEqual(self.c.active['qwen3'],1)
            self.assertEqual(self.c.waiters,[])
            self.assertEqual(self.cancel(ticket)[1]['status'],'CANCELLATION_CONFIRMED_NOT_STARTED')
            self.assertEqual(self.generate(ticket)[1]['error']['code'],'ADMISSION_ID_ALREADY_USED')
        finally:self.c.release('qwen3')
        self.assert_idle()
    def test_cancel_before_registration_does_not_apply(self):
        ticket=self.ticket()
        self.assertEqual(self.cancel(ticket)[0],404)
        self.assertEqual(self.generate(ticket)[0],200)
        self.assertEqual(len(self.backend.calls),1)
        self.assertEqual(self.cancel(ticket)[1]['error']['code'],'ADMISSION_DISPATCH_STARTED')
        self.assert_idle()
    def test_cancel_while_cold_load_releases_only_own_slot(self):
        self.driver.loaded.remove('granite')
        self.driver.start_release=threading.Event()
        ticket=self.ticket()
        t,r=self.fork(lambda:self.generate(ticket))
        self.assertTrue(self.driver.start_entered.wait(4))
        try:
            self.assertEqual(self.cancel(ticket)[0],200)
            self.assertEqual(self.backend.calls,[])
        finally:self.driver.start_release.set()
        self.assertEqual(self.done(t,r)[1]['error']['code'],'ADMISSION_CANCELLED_BEFORE_DISPATCH')
        self.assertEqual(self.driver.ops,[('start','granite')])
        self.assertIn('granite',self.driver.loaded)
        self.assert_idle()
    def test_cancel_after_dispatch_mark_too_late_and_one_post(self):
        self.backend.block=True
        ticket=self.ticket()
        t,r=self.fork(lambda:self.generate(ticket))
        self.assertTrue(self.backend.entered.wait(4))
        try:
            self.assertEqual(self.cancel(ticket)[1]['error']['code'],'ADMISSION_DISPATCH_STARTED')
            self.assertEqual(self.c.active['granite'],1)
        finally:self.backend.resume.set()
        self.assertEqual(self.done(t,r)[0],200)
        self.assertEqual(self.backend.calls,[('POST','/v1/chat/completions')])
        self.assert_idle()
    def test_native_post_failure_preserves_unknown_and_orphan_after_cancel(self):
        self.backend.block=True;self.backend.error=True
        ticket=self.ticket()
        with patch.object(gate,'local_chat_token_budget',return_value=(14336,16)):
            t,r=self.fork(lambda:self.generate(ticket,port=self.native_port,model='mimo9b',client='mimo-harness'))
            self.assertTrue(self.backend.entered.wait(4))
            try:self.assertEqual(self.cancel(ticket,port=self.native_port,client='mimo-harness')[1]['error']['code'],'ADMISSION_DISPATCH_STARTED')
            finally:self.backend.resume.set()
            status,body=self.done(t,r)
        self.assertEqual(status,503)
        self.assertEqual((body['generation_outcome'],body['backend_slot_status']),('UNKNOWN','RECOVERY_PENDING'))
        self.assertEqual(self.c.orphaned,{'mimo9b'})
        self.assertEqual(self.backend.calls,[('POST','/v1/chat/completions')])
        self.assert_idle()
    def test_queue_order_deadline_and_failfast_still_preserved(self):
        self.c.acquire('qwen3')
        first,second=self.ticket(),self.ticket()
        try:
            one,a=self.fork(lambda:self.generate(first,wait=3000))
            self.wait_for(lambda:len(self.c.waiters)==1)
            two,b=self.fork(lambda:self.generate(second,client='client-b',wait=3000))
            self.wait_for(lambda:len(self.c.waiters)==2)
            self.assertEqual(self.generate(wait=0)[1]['error']['code'],'ADMISSION_QUEUE_BUSY')
            expired=self.ticket()
            three,d=self.fork(lambda:self.generate(expired,client='client-c',wait=70))
            self.assertEqual(self.done(three,d)[1]['error']['code'],'ADMISSION_DEADLINE_EXPIRED')
            self.assertEqual(self.cancel(first)[0],200)
            self.assertEqual(self.done(one,a)[1]['error']['code'],'ADMISSION_CANCELLED_BEFORE_DISPATCH')
            self.assertEqual(len(self.c.waiters),1)
        finally:self.c.release('qwen3')
        self.assertEqual(self.done(two,b)[0],200)
        self.assertEqual(self.backend.calls,[('POST','/v1/chat/completions')])
        self.assert_idle()
    def test_stale_duplicate_capability_and_restart_epoch(self):
        ticket=self.ticket();rid,cap=ticket
        a=self.c.register_admission('granite','client-a',rid,cap)
        self.assertRaisesRegex(gate.AdmissionError,'ADMISSION_ID_ALREADY_USED',self.c.register_admission,'granite','client-a',rid,secrets.token_hex(32))
        self.assertRaisesRegex(gate.AdmissionError,'ADMISSION_CAPABILITY_ALREADY_USED',self.c.register_admission,'granite','client-a',self.ticket()[0],cap)
        self.c.finish_admission(a)
        self.c.admission_epoch_wall+=gate.ADMISSION_ISSUE_SECONDS+10
        self.assertRaisesRegex(gate.AdmissionError,'ADMISSION_ID_EXPIRED',self.c.register_admission,'granite','client-a',rid,cap)
        self.assertNotIn(rid,self.c.admission_attempts)
        c2=gate.Coordinator(specs(),self.driver,max_loaded=3,max_active=1)
        self.assertRaisesRegex(gate.AdmissionError,'INVALID_ADMISSION_ID',c2.register_admission,'granite','client-a',rid,cap)
    def test_tracking_bound_no_new_registration_or_expired_replay(self):
        with patch.object(gate,'ADMISSION_TRACK_LIMIT',2):
            for _ in range(2):
                i,k=self.ticket();a=self.c.register_admission('granite','client-a',i,k);self.c.finish_admission(a)
            i,k=self.ticket()
            self.assertRaisesRegex(gate.AdmissionError,'ADMISSION_TRACKING_FULL',self.c.register_admission,'granite','client-a',i,k)
            self.assertEqual(self.generate()[0],200) # non-opt-in compatibility
            self.c.admission_epoch_wall+=gate.ADMISSION_ISSUE_SECONDS+10
            i,k=self.ticket();a=self.c.register_admission('granite','client-a',i,k)
            self.assertEqual(len(self.c.admission_attempts),1)
            self.c.finish_admission(a)
    def test_half_close_is_not_cancel_and_confirmed_reset_is(self):
        a,b=socket.socketpair()
        try:
            a.shutdown(socket.SHUT_WR)
            self.assertFalse(gate.confirmed_client_transport_lost(b))
        finally:a.close();b.close()
        s=socket.socket();s.bind(('127.0.0.1',0));s.listen(1)
        peer=socket.create_connection(s.getsockname());conn,_=s.accept()
        try:
            peer.setsockopt(socket.SOL_SOCKET,socket.SO_LINGER,struct.pack('ii',1,0));peer.close()
            self.wait_for(lambda:gate.confirmed_client_transport_lost(conn))
        finally:conn.close();s.close()
    def test_challenge_opt_in_and_duplicate_partial_headers(self):
        self.assertNotIn('admission_cancel',self.wire(self.port,'/internal/source/status')[1])
        status,x=self.wire(self.port,'/internal/source/status',headers={'X-AI-Core-Admission-Cancel':'v1'})
        self.assertEqual(status,200)
        self.assertEqual(x['admission_cancel']['epoch'],self.c.admission_epoch)
        status,body=self.wire(self.port,'/v1/chat/completions',{'model':'/models/granite.gguf','messages':[],'max_tokens':16},headers={'X-AI-Core-Client':'client-a','X-AI-Core-Admission-ID':self.ticket()[0]})
        self.assertEqual(status,422)
        self.assertEqual(body['error']['code'],'INVALID_ADMISSION_CAPABILITY')
        self.assertEqual(self.backend.calls,[])

    @unittest.skipUnless(hasattr(os,'memfd_create'),'Linux isolated source-drift fixture')
    def test_opt_in_source_file_drift_cannot_requalify_new_pin(self):
        ticket=self.ticket()
        self.assertEqual(self.wire(self.port,'/internal/source/status',headers={'X-AI-Core-Admission-Cancel':'v1'})[0],200)
        fd=os.memfd_create('changed-gate-source')
        self.addCleanup(os.close,fd)
        changed=b'mutated file after module execution'
        os.write(fd,changed)
        with patch.object(gate,'__file__','/proc/self/fd/'+str(fd)):
            status,body=self.wire(self.port,'/internal/source/status')
            self.assertEqual((status,body['source_sha256']),(200,hashlib.sha256(changed).hexdigest()))
            status,body=self.wire(self.port,'/internal/source/status',headers={'X-AI-Core-Admission-Cancel':'v1'})
            self.assertEqual((status,body['error']['code']),(503,'ADMISSION_SOURCE_DRIFT'))
            status,body=self.generate(ticket)
            self.assertEqual((status,body['error']['code']),(503,'ADMISSION_SOURCE_DRIFT'))
            self.assertEqual(self.backend.calls,[])
            self.assertEqual(self.c.admission_attempts,{})
            self.assertEqual(self.generate()[0],200) # legacy route unchanged
        # A previously admitted attempt keeps its cancellation boundary even
        # if the source file subsequently drifts. Do not block a safe cancel.
        prior=self.ticket()
        entry=self.c.register_admission('granite','client-a',*prior)
        try:
            with patch.object(gate,'__file__','/proc/self/fd/'+str(fd)):
                status,body=self.cancel(prior)
                self.assertEqual((status,body['dispatch_status']),(200,'NOT_STARTED'))
        finally:self.c.finish_admission(entry)
        self.assertEqual(len(self.backend.calls),1)
        self.assert_idle()
    def raw_request(self,port,path,headers,body):
        raw=('POST '+path+' HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n'+
             ''.join(k+': '+v+'\r\n' for k,v in headers)+'\r\n').encode()+body
        with socket.create_connection(('127.0.0.1',port),timeout=5) as peer:
            peer.settimeout(5);peer.sendall(raw);peer.shutdown(socket.SHUT_WR)
            response=http.client.HTTPResponse(peer);response.begin()
            return response.status,response.read()
    def test_opted_in_http_framing_and_secrets_never_admitted(self):
        ticket=self.ticket()
        for port,path,client,body in (
            (self.port,'/internal/admission/cancel','client-a',
             json.dumps({'admission_id':ticket[0],'cancel_capability':ticket[1]}).encode()),
            (self.port,'/v1/chat/completions','client-a',
             b'{"model":"/models/granite.gguf","messages":[{"role":"user","content":"synthetic"}],"max_tokens":16}'),
            (self.native_port,'/v1/chat/completions/input_tokens','mimo-harness',
             b'{"model":"/models/mimo9b.gguf","messages":[{"role":"user","content":"synthetic"}],"max_tokens":16}')):
            opts=[] if path.endswith('/cancel') else list(self.headers(ticket,client).items())
            common=[('Authorization','Bearer '+self.key),('Content-Type','application/json'),('Content-Length',str(len(body)))]
            if path.endswith('/cancel'):common.append(('X-AI-Core-Client',client))
            for extra in ((('Content-Length',str(len(body))),),
                          (('Content-Length','1'),),
                          (('Transfer-Encoding','chunked'),),
                          (('Transfer-Encoding',''),),
                          (('Authorization','Bearer '+self.key),),
                          (('X-AI-Core-Client',client),),
                          (('X-AI-Core-Cancel-Capability',ticket[1]),)):
                with self.subTest(path=path,name=extra[0][0]):
                    status,r=self.raw_request(port,path,common+opts+list(extra),body)
                    self.assertIn(status,(413,422))
                    self.assertNotIn(ticket[1].encode(),r)
            for malformed in (b'{',b'{"model":1,"model":2}',b'{"admission_id":"x","admission_id":"x","cancel_capability":"y"}'):
                headers=[(k,v) for k,v in common if k!='Content-Length']+[('Content-Length',str(len(malformed)))]
                status,r=self.raw_request(port,path,headers+opts,malformed)
                self.assertIn(status,(400,422))
                self.assertNotIn(ticket[1].encode(),r)
            status,r=self.raw_request(port,path,common+opts,body[:1])
            self.assertIn(status,(400,422))
        self.assertEqual(self.backend.calls,[])
        self.assertEqual(self.c.admission_attempts,{})
        self.assert_idle()
    def raw_generation(self,ticket):
        body=json.dumps({'model':'/models/granite.gguf','messages':[{'role':'user','content':'synthetic'}],'max_tokens':16}).encode()
        headers=self.headers(ticket)
        headers.update({'Authorization':'Bearer '+self.key,'Content-Type':'application/json','Content-Length':str(len(body)),'Host':'localhost','Connection':'close'})
        raw=b'POST /v1/chat/completions HTTP/1.1\r\n'+b''.join((k+': '+v+'\r\n').encode() for k,v in headers.items())+b'\r\n'+body
        peer=socket.create_connection(('127.0.0.1',self.port),timeout=5)
        peer.settimeout(5);peer.sendall(raw)
        return peer
    def test_http_half_close_while_queued_still_dispatches(self):
        self.c.acquire('qwen3')
        peer=None
        try:
            peer=self.raw_generation(self.ticket())
            self.wait_for(lambda:len(self.c.waiters)==1)
            peer.shutdown(socket.SHUT_WR)
            time.sleep(.35)
            self.assertEqual(len(self.c.waiters),1)
            self.assertEqual(self.backend.calls,[])
        finally:self.c.release('qwen3')
        try:
            bits=[]
            while True:
                x=peer.recv(4096)
                if not x:break
                bits.append(x)
            self.assertIn(b' 200 ',b''.join(bits).split(b'\r\n',1)[0])
        finally:peer.close()
        self.assertEqual(len(self.backend.calls),1)
        self.assert_idle()
    def test_confirmed_http_reset_while_queued_no_generation(self):
        self.c.acquire('qwen3')
        peer=None
        try:
            peer=self.raw_generation(self.ticket())
            self.wait_for(lambda:len(self.c.waiters)==1)
            peer.setsockopt(socket.SOL_SOCKET,socket.SO_LINGER,struct.pack('ii',1,0));peer.close()
            self.wait_for(lambda:len(self.c.waiters)==0,seconds=1.5)
            self.assertEqual(self.backend.calls,[])
            self.assertEqual(self.c.active['qwen3'],1)
        finally:
            if peer is not None:peer.close()
            self.c.release('qwen3')
        self.assert_idle()
    def test_cancel_during_native_internal_preflight_never_posts_generation(self):
        started,resume=threading.Event(),threading.Event()
        def preflight(*a,**k):
            started.set()
            if not resume.wait(4):raise RuntimeError('fixture timeout')
            return 14336,16
        ticket=self.ticket()
        with patch.object(gate,'local_chat_token_budget',side_effect=preflight):
            t,r=self.fork(lambda:self.generate(ticket,port=self.native_port,model='mimo9b',client='mimo-harness'))
            self.assertTrue(started.wait(4))
            try:
                status,body=self.cancel(ticket,port=self.native_port,client='mimo-harness')
                self.assertEqual((status,body['dispatch_kind'],body['dispatch_status']),(200,'GENERATION_POST','NOT_STARTED'))
            finally:resume.set()
            status,body=self.done(t,r)
        self.assertEqual((status,body['generation_outcome']),(409,'NOT_EXECUTED'))
        self.assertEqual(body['generation_outcome_scope'],'GENERATION_POST_ONLY')
        self.assertEqual(self.backend.calls,[])
        self.assertEqual(self.c.orphaned,set())
        self.assert_idle()
    def test_native_stream_post_failure_unknown_even_if_cancel_requested(self):
        self.backend.block=True;self.backend.error=True
        ticket=self.ticket()
        with patch.object(gate,'local_chat_token_budget',return_value=(14336,16)):
            t,r=self.fork(lambda:self.generate(ticket,port=self.native_port,model='mimo9b',client='mimo-harness',stream=True))
            self.assertTrue(self.backend.entered.wait(4))
            try:self.assertEqual(self.cancel(ticket,port=self.native_port,client='mimo-harness')[1]['error']['code'],'ADMISSION_DISPATCH_STARTED')
            finally:self.backend.resume.set()
            status,body=self.done(t,r)
        self.assertEqual(status,503)
        self.assertEqual((body['generation_outcome'],body['backend_slot_status']),('UNKNOWN','RECOVERY_PENDING'))
        self.assertEqual(self.c.orphaned,{'mimo9b'})
        self.assertEqual(self.backend.calls,[('POST','/v1/chat/completions')])
        self.assert_idle()
