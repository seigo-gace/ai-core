"""Actual local Core HTTP correlation tests; never physical inference."""
import contextlib
import http.client
import io
import json
import time
import unittest
from unittest.mock import patch
import test_native_transport_recovery as native

class ScoutCorrelationTests(unittest.TestCase):
    setUp=native.NativeTransportRecoveryTests.setUp
    tearDown=native.NativeTransportRecoveryTests.tearDown
    configure=native.NativeTransportRecoveryTests.configure
    body=native.NativeTransportRecoveryTests.body
    support=native.NativeTransportRecoveryTests.support
    call=native.NativeTransportRecoveryTests.call
    install_provider=native.NativeTransportRecoveryTests.install_provider
    correlation='a'*64
    def scout(self,stream=False):
        return self.body(ai_core_inference=dict(self.support(),purpose='code_scout'),
                         reasoning_budget_tokens=128,stream=stream)
    def invoke(self,body=None,*,value=True,client='mimo-harness',**headers):
        if value is not None:
            headers['X-AI-Core-Scout-Correlation']=self.correlation if value is True else value
        headers['X-AI-Core-Client']=client
        return self.call('/v1/chat/completions',body or self.scout(),**headers)
    def records(self,target,expected_count):
        deadline=time.monotonic()+2
        while len(self.coord.metric_samples)<expected_count and time.monotonic()<deadline:time.sleep(.005)
        self.assertEqual(len(self.coord.metric_samples),expected_count)
        lines=target.getvalue().splitlines()
        rows=[json.loads(s.removeprefix('AI_CORE_SCOUT_CORRELATION ')) for s in lines if s.startswith('AI_CORE_SCOUT_CORRELATION ')]
        for row in rows:
            self.assertEqual(row['schema'],'gace.ai-core.scout-correlation/v1')
            self.assertEqual(row['correlation'],self.correlation)
            self.assertRegex(row['attempt'],r'^[a-f0-9]{32}$')
            self.assertGreaterEqual(row['elapsed_ms'],0)
            self.assertLess(len(json.dumps(row)),600)
        return rows
    def assert_complete(self,rows,stream):
        self.assertEqual([r['event'] for r in rows],['REQUEST_VALIDATED','LEASE_ENTERED','BACKEND_DISPATCH_ATTEMPTED','BACKEND_HEADERS_OBSERVED','FINAL'])
        self.assertEqual(len({r['attempt'] for r in rows}),1)
        self.assertIs(rows[0]['stream'],stream);self.assertEqual(rows[3]['status'],200)
        self.assertEqual({k:v for k,v in rows[-1].items() if k not in ('schema','correlation','attempt','elapsed_ms','event')},
            {'backend_transport':'TERMINAL_OBSERVED','recovery_reserved':False,
             'response_status_attempted':200,'response_write_completed':True,'metric_success':True,
             'terminal_error':None,'timeout_phase':None})
    def test_actual_valid_and_absent_header_same_result_no_payload_leak(self):
        for stream in (False,True):
            self.configure('mimo9b');state=self.install_provider()
            body=self.scout(stream);body['messages'][0]['content']='PRIVATE_TASK_TEXT'
            with contextlib.redirect_stderr(io.StringIO()) as log:
                status,headers,raw=self.invoke(body)
                self.assertEqual(status,200);rows=self.records(log,1);self.assert_complete(rows,stream)
                self.assertNotIn('PRIVATE_TASK_TEXT',log.getvalue());self.assertNotIn('EXISTING_TEST_KEY',log.getvalue());self.assertNotIn('content',log.getvalue())
                self.assertNotIn('X-AI-Core-Scout-Correlation',headers)
                self.assertNotIn(self.correlation.encode(),raw)
                first=rows[-1]['attempt'];log.seek(0);log.truncate(0)
                status,_,same=self.invoke(body,value=None);self.assertEqual(status,200);self.assertEqual(same,raw);self.assertEqual(self.records(log,2),[])
                status,_,same=self.invoke(body);self.assertEqual(status,200);self.assertEqual(same,raw);rows=self.records(log,3);self.assert_complete(rows,stream);self.assertNotEqual(first,rows[-1]['attempt'])
            self.assertEqual(state['dispatches'],3);self.assertEqual(self.coord.active['mimo9b'],0);self.assertEqual(self.coord.orphaned,set())
    def test_invalid_foreign_duplicate_and_unauthorized_never_log_or_change_route(self):
        self.configure('mimo9b');state=self.install_provider()
        with contextlib.redirect_stderr(io.StringIO()) as log:
            for value in ('A'*64,'a'*63,'a'*65,'a'*64+', '+ 'b'*64,'private-header-text'):
                self.assertEqual(self.invoke(value=value)[0],200)
            self.assertEqual(self.invoke(client='debug-ai')[0],200)
            self.assertEqual(self.invoke(self.body(ai_core_inference=self.support(),reasoning_budget_tokens=128))[0],200)
            self.assertEqual(self.invoke(self.body())[0],200)
            conn=http.client.HTTPConnection('127.0.0.1',self.fixture.gate.server_port,timeout=3)
            raw=json.dumps(self.scout()).encode();conn.putrequest('POST','/v1/chat/completions')
            for k,v in [('Authorization','Bearer EXISTING_TEST_KEY_12345'),('Content-Length',str(len(raw))),('Content-Type','application/json'),('X-AI-Core-Client','mimo-harness'),('X-AI-Core-Scout-Correlation',self.correlation),('X-AI-Core-Scout-Correlation',self.correlation)]:conn.putheader(k,v)
            conn.endheaders(raw);response=conn.getresponse();self.assertEqual(response.status,200);response.read();conn.close()
            self.assertEqual(self.invoke(Authorization='Bearer wrong')[0],401)
            self.assertEqual(self.invoke(client='foreign')[0],403)
            self.assertEqual(self.records(log,10),[])
        self.assertEqual(state['dispatches'],9)
        self.configure('qwen38');state=self.install_provider()
        with contextlib.redirect_stderr(io.StringIO()) as log:
            self.assertEqual(self.invoke(client='debug-ai')[0],200);self.assertEqual(self.records(log,1),[])
        self.assertEqual(state['dispatches'],1)
    def test_actual_predispatch_denial_and_transport_unknown_orphan_remain_distinct(self):
        self.configure('mimo9b');state=self.install_provider();state['mode']='count-failure'
        with contextlib.redirect_stderr(io.StringIO()) as log:
            self.assertEqual(self.invoke()[0],503);rows=self.records(log,1)
            self.assertEqual([r['event'] for r in rows],['REQUEST_VALIDATED','LEASE_ENTERED','FINAL'])
            self.assertEqual(rows[-1]['backend_transport'],'NOT_ATTEMPTED');self.assertFalse(rows[-1]['recovery_reserved']);self.assertFalse(rows[-1]['metric_success'])
            self.assertEqual(state['dispatches'],0)
            log.seek(0);log.truncate(0);state['mode']='incomplete-sse'
            status,_,raw=self.invoke(self.scout(True));self.assertEqual(status,200);self.assertNotIn(b'[DONE]',raw)
            rows=self.records(log,2);self.assertEqual(rows[-1]['backend_transport'],'OUTCOME_UNKNOWN');self.assertTrue(rows[-1]['recovery_reserved']);self.assertFalse(rows[-1]['metric_success'])
            self.assertEqual(rows[-1]['terminal_error'],'UPSTREAM_STREAM_INCOMPLETE')
            self.assertEqual(rows[-1]['response_status_attempted'],200)
            self.assertTrue(rows[-1]['response_write_completed'])
            self.assertEqual([r['event'] for r in rows],['REQUEST_VALIDATED','LEASE_ENTERED','BACKEND_DISPATCH_ATTEMPTED','BACKEND_HEADERS_OBSERVED','FINAL'])
            log.seek(0);log.truncate(0);status,_,raw=self.invoke()
            self.assertEqual(status,503);self.assertEqual(json.loads(raw)['error']['code'],'ORPHANED_LEASE_RECOVERY_PENDING')
            blocked=self.records(log,3);self.assertEqual([r['event'] for r in blocked],['REQUEST_VALIDATED','FINAL'])
            self.assertEqual(blocked[-1]['backend_transport'],'NOT_ATTEMPTED')
        self.assertEqual(state['dispatches'],1);self.assertEqual(self.coord.orphaned,{'mimo9b'})
    def test_real_backend_socket_timeout_records_exact_header_phase(self):
        import runtime.model_gate as gate
        self.configure('mimo9b');state=self.install_provider()
        parent=self.fixture.backend.RequestHandlerClass
        class Delayed(parent):
            def do_POST(self):
                if self.path=='/v1/chat/completions':
                    self.rfile.read(int(self.headers['Content-Length']))
                    state['dispatches']+=1
                    time.sleep(.3)
                    return
                return super().do_POST()
        self.fixture.backend.RequestHandlerClass=Delayed
        connect=gate.backend_http_connection
        def local_timeout(spec,*,timeout=3,upstream=False):
            return connect(spec,timeout=.12 if upstream else timeout,upstream=upstream)
        with contextlib.redirect_stderr(io.StringIO()) as log, patch('runtime.model_gate.backend_http_connection',side_effect=local_timeout):
            status,_,raw=self.invoke();self.assertEqual(status,503);self.assertEqual(json.loads(raw)['transport_failure_phase'],'RESPONSE_HEADERS')
            rows=self.records(log,1)
            self.assertEqual([r['event'] for r in rows],['REQUEST_VALIDATED','LEASE_ENTERED','BACKEND_DISPATCH_ATTEMPTED','FINAL'])
            self.assertEqual(rows[-1]['timeout_phase'],'RESPONSE_HEADERS');self.assertEqual(rows[-1]['backend_transport'],'OUTCOME_UNKNOWN');self.assertTrue(rows[-1]['recovery_reserved'])
            self.assertEqual(rows[-1]['response_status_attempted'],503);self.assertTrue(rows[-1]['response_write_completed'])
        self.assertEqual(state['dispatches'],1);self.assertEqual(self.coord.orphaned,{'mimo9b'})

    def test_timeout_phase_observed_and_best_effort_log_failure(self):
        self.configure('mimo9b');state=self.install_provider()
        with contextlib.redirect_stderr(io.StringIO()) as log, patch('runtime.model_gate.UpstreamConnection') as connection:
            connection.return_value.getresponse.side_effect=TimeoutError('PRIVATE_TEST_TIMEOUT')
            status,_,raw=self.invoke();self.assertEqual(status,503)
            rows=self.records(log,1)
            self.assertEqual([r['event'] for r in rows],['REQUEST_VALIDATED','LEASE_ENTERED','BACKEND_DISPATCH_ATTEMPTED','FINAL'])
            self.assertEqual(rows[-1]['timeout_phase'],'RESPONSE_HEADERS');self.assertEqual(rows[-1]['backend_transport'],'OUTCOME_UNKNOWN');self.assertTrue(rows[-1]['recovery_reserved'])
            self.assertNotIn('PRIVATE_TEST_TIMEOUT',log.getvalue());self.assertEqual(json.loads(raw)['transport_failure_phase'],'RESPONSE_HEADERS')
        self.assertEqual(self.coord.orphaned,{'mimo9b'})
        self.configure('mimo9b');state=self.install_provider()
        class Broken(io.StringIO):
            def write(self,_):raise RuntimeError('fixture logging unavailable')
        with contextlib.redirect_stderr(Broken()):
            self.assertEqual(self.invoke()[0],200)
            deadline=time.monotonic()+2
            while not self.coord.metric_samples and time.monotonic()<deadline:time.sleep(.005)
        self.assertEqual(len(self.coord.metric_samples),1);self.assertEqual(state['dispatches'],1);self.assertEqual(self.coord.orphaned,set())
