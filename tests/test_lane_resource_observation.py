"""Actual HTTP Gate with production driver inspect validation and synthetic cgroup files."""
import contextlib
import io
import json
import os
import sys
from pathlib import Path
import tempfile
import time
import unittest
from http.server import BaseHTTPRequestHandler
from unittest.mock import patch

from scripts import host_uds_inference_probe as probe
from runtime.model_gate import ExistingContainerDriver
from runtime.personal_inference_profile import PERSONAL_IDENTITIES
import test_inference_support_gate as fixtures


class LaneResourceObservationTests(unittest.TestCase):
    setUp = fixtures.InferenceSupportGateTests.setUp
    tearDown = fixtures.InferenceSupportGateTests.tearDown
    configure = fixtures.InferenceSupportGateTests.configure
    body = fixtures.InferenceSupportGateTests.body
    support = fixtures.InferenceSupportGateTests.support
    call = fixtures.InferenceSupportGateTests.call

    def arrange(self, model='mimo9b', change='normal', stream=False, as_probe=False):
        self.configure(model)
        if model=='dasd4b':
            self.coord.specs[model]['native_inference_defaults']={'temperature':1,'top_p':1,'enable_thinking':True}
        spec=self.coord.specs[model]
        tmp=tempfile.TemporaryDirectory(); self.addCleanup(tmp.cleanup)
        parent=Path(tmp.name)/'parent'; parent.mkdir()
        for name,value in {'memory.current':'5','memory.high':'11','memory.max':'12','memory.swap.current':'0','cpu.max':'600000 100000','cpu.stat':'usage_usec 100\n','memory.events':'oom_kill 0\n'}.items():
            (parent/name).write_text(value)
        cid='a'*64; lane=parent/('docker-'+cid+'.scope'); lane.mkdir()
        def write(target, cpu, memory, throttled=20, oom=0):
            for name,value in {'cpu.stat':f'usage_usec {cpu}\nnr_throttled {throttled}\nthrottled_usec {cpu//2}\n',
                'memory.current':str(memory),'memory.swap.current':'0','memory.events':f'oom_kill {oom}\n',
                'cgroup.events':'populated 1\nfrozen 0\n'}.items():
                (target/name).write_text(value)
        write(lane,1000,3_000_000_000)
        if change=='wrong_lane':
            lane.rename(parent/('docker-'+'b'*64+'.scope'))
        if change=='symlink':
            real=parent/'other';lane.rename(real);lane.symlink_to(real,target_is_directory=True)
        if change=='ambiguous':
            second=parent/cid;second.mkdir();write(second,1000,1_000_000_000)
        class Driver(ExistingContainerDriver):
            def __init__(self):
                super().__init__('.');self.inspects=0
            def _run(self,*args):
                if args!=('inspect','ai-'+model):raise AssertionError(args)
                self.inspects+=1
                return json.dumps([{'Id':cid,'Name':'/ai-'+model,'State':{'Running':True,'Pid':123,'StartedAt':'2026-12-25T00:00:00Z'},
                   'HostConfig':{'RestartPolicy':{'Name':'no'},'CgroupParent':'ai-core.slice','Memory':spec['memory_limit_bytes'],
                                 'NanoCpus':round(spec['cpu_limit']*1_000_000_000),'PortBindings':{'8080/tcp':[{'HostIp':'127.0.0.1','HostPort':str(spec['backend_port'])}]}},
                   'Config':{'Labels':{'com.docker.compose.project':'ai-core','com.docker.compose.service':model},'Cmd':['-m',spec['model_id']]}}])
        driver=Driver();self.coord.driver=driver
        observed=self.fixture.backend_requests
        class Backend(BaseHTTPRequestHandler):
            def log_message(self,*_): pass
            def do_GET(self):
                self.send_response(200);self.end_headers();self.wfile.write(b'{"default_generation_settings":{"n_ctx":8192},"total_slots":1}')
            def do_POST(self):
                data=json.loads(self.rfile.read(int(self.headers['Content-Length'])));observed.append((self.path,data))
                if self.path=='/v1/chat/completions/input_tokens':
                    raw=b'{"input_tokens":3000}';kind='application/json'
                else:
                    if change=='replace':
                        lane.rename(parent/'old');lane.mkdir();write(lane,3000,3_200_000_000,25,1)
                    elif change=='counter_reset':write(lane,1,3_200_000_000,1,0)
                    elif change=='not_populated':
                        write(lane,3000,3_200_000_000,25,1);(lane/'cgroup.events').write_text('populated 0\n')
                    elif change not in ('wrong_lane','symlink','ambiguous'):write(lane,3000,3_200_000_000,25,1)
                    out={'choices':[{'message':{'content':'60%'},'finish_reason':'stop'}], 'usage':{'prompt_tokens':3000,'completion_tokens':20}}
                    if stream:
                        raw=('data: '+json.dumps({'choices':[{'delta':{'content':'60%'},'finish_reason':'stop'}],'usage':out['usage']})+'\n\ndata: [DONE]\n\n').encode();kind='text/event-stream'
                        if change=='interrupted':raw=raw[:-14]
                    else:raw=json.dumps(out).encode();kind='application/json'
                self.send_response(200);self.send_header('Content-Type',kind);self.send_header('Content-Length',str(len(raw)));self.end_headers();self.wfile.write(raw)
        self.fixture.backend.RequestHandlerClass=Backend
        body=self.body(ai_core_inference=self.support(),reasoning_budget_tokens=128,stream=stream)
        with patch('runtime.model_gate.parent_cgroup_folder',return_value=parent):
            if as_probe:
                capture=io.StringIO(); model_id,_=PERSONAL_IDENTITIES[model]
                env={'AI_CORE_API_KEY':'EXISTING_TEST_KEY_12345','AI_CORE_PERSONAL_PROBE_AUTHORIZED':'1'}
                with patch.dict(os.environ,env),patch.dict(PERSONAL_IDENTITIES,{model:(model_id,self.fixture.gate.server_address[1])}), \
                        patch.object(sys,'argv',['host_uds_inference_probe.py',model,'--personal-native','stage1_measurement_locked']), \
                        contextlib.redirect_stdout(capture):
                    code=probe.main()
                return code,json.loads(capture.getvalue()),driver
            status,headers,raw=self.call('/v1/chat/completions',body)
        deadline=time.monotonic()+2
        while not self.coord.metric_samples and time.monotonic()<deadline:time.sleep(.01)
        return status,headers,raw,driver

    def test_same_lease_exact_container_cgroup_observed_all_four(self):
        for model in ('mimo9b','deepseek4b','qwen38','dasd4b'):
            with self.subTest(model=model):
                status,headers,raw,driver=self.arrange(model)
                self.assertEqual(status,200,raw)
                receipt=json.loads(headers['X-AI-Core-Lane-Resources'])
                self.assertEqual(receipt['status'],'LANE_INTERVAL_OBSERVED')
                self.assertEqual(receipt['attribution'],'CONTAINER_CGROUP_DURING_GATE_LEASE_NOT_EXCLUSIVE_REQUEST')
                self.assertEqual(receipt['metrics']['lane_cpu_usage_usec_delta'],2000)
                self.assertEqual(receipt['metrics']['lane_cpu_throttled_usec_delta'],1000)
                self.assertEqual(receipt['metrics']['lane_memory_current_before_bytes'],3_000_000_000)
                self.assertEqual(receipt['metrics']['lane_memory_current_after_bytes'],3_200_000_000)
                self.assertEqual(receipt['metrics']['lane_oom_kill_delta'],1)
                self.assertEqual(driver.inspects,1)
                self.assertEqual(self.coord.active[model],0)
                self.assertNotIn('a'*64,json.dumps(receipt))
                stats=self.coord.metrics_snapshot()['model_metrics'][model]
                self.assertEqual(stats['lane_resource_observed_samples'],1)
                self.assertEqual(stats['lane_cpu_usage_usec_delta_p50'],2000)

    def test_changed_unbound_or_counter_reset_never_qualified(self):
        for change in ('replace','wrong_lane','symlink','ambiguous','counter_reset','not_populated'):
            with self.subTest(change=change):
                status,headers,raw,driver=self.arrange(change=change)
                self.assertEqual(status,200,raw)
                receipt=json.loads(headers['X-AI-Core-Lane-Resources'])
                self.assertEqual(receipt['status'],'NOT_VERIFIED')
                self.assertEqual(receipt['metrics'],{})
                self.assertEqual(self.coord.metrics_snapshot()['model_metrics']['mimo9b']['lane_resource_observed_samples'],0)
                self.assertEqual(driver.inspects,1)

    def test_sse_success_observes_interval_without_altering_wire_and_unknown_does_not(self):
        for change in ('normal','interrupted'):
            status,headers,raw,driver=self.arrange(change=change,stream=True)
            self.assertEqual(status,200,raw)
            self.assertNotIn('X-AI-Core-Lane-Resources',headers)
            stats=self.coord.metrics_snapshot()['model_metrics']['mimo9b']
            self.assertEqual(stats['lane_resource_observed_samples'],1 if change=='normal' else 0)
            self.assertEqual(b'data: [DONE]' in raw,change=='normal')
            self.assertEqual(driver.inspects,1)

    def test_existing_metric_journal_never_persists_new_schema(self):
        status,headers,raw,driver=self.arrange()
        self.assertEqual(status,200,raw)
        sample=self.coord.metric_samples[-1]
        self.assertEqual(sample['lane_cpu_usage_usec_delta'],2000)
        with tempfile.TemporaryDirectory() as path:
            self.coord.metric_journal=Path(path)/'inference-metrics-v1.json'
            self.coord._persist_metric_samples()
            payload=json.loads(self.coord.metric_journal.read_text())
            self.assertEqual(payload['schema'],1)
            self.assertNotIn('lane_cpu_usage_usec_delta',payload['samples'][0])
            self.coord.configure_metrics(path)
            self.assertEqual(self.coord.metrics_snapshot()['persistence'],'READY')
            self.assertEqual(self.coord.metrics_snapshot()['model_metrics']['mimo9b']['lane_resource_observed_samples'],0)

    def test_existing_owner_probe_captures_bound_lane_interval_not_parent_usage(self):
        code,report,driver=self.arrange(as_probe=True)
        self.assertEqual(code,0,report)
        lane=report['lane_resource_observation']
        self.assertEqual(lane['status'],'LANE_INTERVAL_OBSERVED')
        self.assertEqual(lane['metrics']['lane_cpu_usage_usec_delta'],2000)
        self.assertEqual(report['parent_resource_observation']['parent_cpu_usage_usec_delta'],0)
        self.assertIs(report['formal_acceptance_claimed'],False)
        self.assertNotIn(str('a'*64),json.dumps(report))
        self.assertEqual(driver.inspects,2) # original preflight+generation admission, no extra inspect
        code,report,driver=self.arrange(as_probe=True,change='replace')
        self.assertEqual(code,0,report)
        self.assertEqual(report['lane_resource_observation']['status'],'NOT_VERIFIED')
        self.assertEqual(report['lane_resource_observation']['metrics'],{})
