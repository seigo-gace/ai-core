"""Actual policy/Compose/cgroup-file and Coordinator admission tests; no Host."""
import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import yaml
from contextlib import ExitStack
from test_shared_personal_parent_profile import fixture_policy,fixture_compose,FakeDriver,WARM,GIB
from runtime.model_gate import AdmissionError,Coordinator,ExistingContainerDriver,load_policy,main,model_specs_from_compose,verify_parent_budget
from runtime.personal_inference_profile import PERSONAL_IDENTITIES
import json
import threading
import time

PROFILE='contabo-personal-8c-v1'
SMALL=('deepseek4b','qwen38','dasd4b')

def policy(active=2,benchmark=False):
    value=fixture_policy()
    value['shared_parent_profile']=PROFILE
    value['max_active']=active
    if benchmark:value['small_model_benchmark_max_requests']=active
    return value

def compose():
    value=fixture_compose()
    for model,item in value['services'].items():
        item['cpuset']='0-7'
        if model=='mimo9b':item['cpus']=6
    return value

class ContaboResourcePolicyTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.p=self.root/'policy.yaml';self.c=self.root/'compose.yml'
    def build(self,p=None,c=None):
        self.p.write_text(yaml.safe_dump(p if p is not None else policy()))
        self.c.write_text(yaml.safe_dump(c if c is not None else compose()))
        actual=load_policy(self.p)
        return actual,model_specs_from_compose(self.c,actual)
    def coord(self,n=2,benchmark=False):
        p,s=self.build(policy(n,benchmark))
        # Existing concurrency fixtures perform cold DASD admission. Supply
        # the actual read-only parent-file contract without touching the Host.
        folder=self.root/'coord-parent';folder.mkdir(exist_ok=True)
        for name,value in [('cpu.max','800000 100000'),('cpuset.cpus.effective','0-7'),
                           ('memory.high',34*GIB),('memory.max',36*GIB),
                           ('memory.current',18*GIB)]:
            (folder/name).write_text(str(value))
        owner=patch('runtime.model_gate.parent_cgroup_folder',return_value=folder)
        owner.start();self.addCleanup(owner.stop)
        return Coordinator(s,FakeDriver(WARM),max_loaded=4,max_active=n,
            personal_model_resource_profile=True,restore_warm=True,
            small_model_benchmark_max_requests=n if benchmark else None)
    def test_committed_source_only_profiles_and_exact_resource_delta(self):
        candidates=Path(__file__).resolve().parents[1]/'docs/candidates/contabo-personal-resource'
        legacy={f'model-policy.contabo-8c.benchmark-{n}-source-only.yaml' for n in (1,2,3,4)}|{'model-policy.contabo-8c.normal-source-only.yaml'}
        qualification={
            'model-policy.contabo-mimo8.qualification-source-only.yaml':('contabo-mimo8-qualification-v1',{'mimo9b':8,**{m:3 for m in SMALL}}),
            'model-policy.contabo-small4.qualification-source-only.yaml':('contabo-small4-qualification-v1',{'mimo9b':6,**{m:4 for m in SMALL}}),
        }
        all_files={f.name for f in candidates.glob('model-policy*.yaml')}
        self.assertEqual(all_files,legacy|set(qualification));self.assertFalse(legacy&set(qualification))
        files=[candidates/name for name in sorted(legacy)];self.assertEqual(len(files),5)
        cp=candidates/'compose.runtime.contabo-8c.source-only.yml'
        values=yaml.safe_load(cp.read_text())['services']
        self.assertTrue(all(v['command'][v['command'].index('-np')+1]=='1' for v in values.values()))
        self.assertEqual({m:v['cpus'] for m,v in values.items()},{'mimo9b':6,**{m:3 for m in SMALL}})
        self.assertEqual({v['cpuset'] for v in values.values()},{'0-7'})
        delta=yaml.safe_load((candidates/'compose.runtime.contabo-8c.resource-delta.yml').read_text())['services']
        self.assertEqual(delta,{'mimo9b':{'cpuset':'0-7','cpus':6},**{m:{'cpuset':'0-7'} for m in SMALL}})
        seen=set()
        for f in files:
            p=load_policy(f);specs=model_specs_from_compose(cp,p)
            self.assertEqual(set(specs),set(PERSONAL_IDENTITIES));self.assertEqual(specs['mimo9b']['cpu_limit'],6)
            seen.add((p['max_active'],p.get('small_model_benchmark_max_requests')))
        self.assertEqual(seen,{(2,None),*((n,n) for n in (1,2,3,4))})
        normal=load_policy(candidates/'model-policy.contabo-8c.normal-source-only.yaml')
        original=yaml.safe_load(cp.read_text())
        for name,(profile,limits) in qualification.items():
            with self.subTest(profile=profile):
                q=load_policy(candidates/name)
                self.assertEqual(q,{**normal,'shared_parent_profile':profile})
                # Old source-only Compose intentionally keeps historical T3;
                # qualification requires explicit separate CPU+thread values.
                with self.assertRaisesRegex(ValueError,'SHARED_CPU_LIMIT_MISMATCH'):
                    model_specs_from_compose(cp,q)
                cfg=copy.deepcopy(original)
                for model,n in limits.items():
                    item=cfg['services'][model];item['cpus']=n
                    cmd=item['command'];cmd[cmd.index('-t')+1]=str(n)
                candidate=self.root/'qualification-compose.yml'
                candidate.write_text(yaml.safe_dump(cfg))
                specs=model_specs_from_compose(candidate,q)
                self.assertEqual(set(specs),set(PERSONAL_IDENTITIES))
                self.assertEqual({m:s['cpu_limit'] for m,s in specs.items()},limits)
                self.assertEqual(q['max_active'],2)
                self.assertIsNone(q.get('small_model_benchmark_max_requests'))
                self.assertFalse(specs['dasd4b']['warm'])
                # Reverse the two scalar changes to show all other fixture
                # settings including all memory, context, image, slots stay.
                for model,item in cfg['services'].items():
                    old=original['services'][model];item['cpus']=old['cpus']
                    item['command'][item['command'].index('-t')+1]=old['command'][old['command'].index('-t')+1]
                self.assertEqual(cfg,original)

    def test_contabo_exact_parent_child_and_cgroup_readback(self):
        p,s=self.build()
        self.assertEqual(s['mimo9b']['cpu_limit'],6)
        self.assertTrue(all(x['shared_parent_profile']==PROFILE for x in s.values()))
        folder=self.root/'ai.slice'/'ai-core.slice';folder.mkdir(parents=True)
        def write(cpu='800000 100000',cpuset='0-7',high=34*GIB,maximum=36*GIB):
            for name,value in [('cpu.max',cpu),('cpuset.cpus.effective',cpuset),('memory.high',high),('memory.max',maximum)]:
                (folder/name).write_text(str(value))
        def read():return verify_parent_budget(s,p,cgroup_root=self.root,control_group='/ai.slice/ai-core.slice')
        write();out=read();self.assertEqual(out['parent_cpu_cores'],8)
        for args in [('600000 100000','0-7',34*GIB,36*GIB),('800000 100000','0-11',34*GIB,36*GIB),('800000 100000','0-7',33*GIB,36*GIB),('800000 100000','0-7',34*GIB,35*GIB)]:
            with self.subTest(args=args):
                write(*args)
                with self.assertRaisesRegex(AdmissionError,'SHARED_PARENT_BUDGET_INVALID'):read()
        write();(folder/'cpuset.cpus.effective').unlink()
        with self.assertRaisesRegex(AdmissionError,'PARENT_BUDGET_UNAVAILABLE'):read()
    def test_production_rejects_implicit_legacy_and_unapproved_concurrency(self):
        invalid=[{k:v for k,v in policy().items() if k!='shared_parent_profile'},policy(3),policy(4),
            dict(policy(),small_model_benchmark_max_requests=True),dict(policy(),small_model_benchmark_max_requests=3),
            dict(policy(3,True),shared_parent_profile='historical-pr12-6c-v1')]
        for p in invalid:
            with self.subTest(p=p),self.assertRaisesRegex(ValueError,'INVALID_'):self.build(p)
        for key,value in [('cpuset','0-5'),('cpuset','0-11'),('cpus',8),('cpus',5)]:
            bad=compose();bad['services']['mimo9b'][key]=value
            with self.subTest(key=key,value=value),self.assertRaisesRegex(ValueError,'SHARED_CPU_'):self.build(c=bad)
    def test_benchmark_1_2_3_4_distinct_requests_and_mimo_exclusion(self):
        for n in (1,2,3,4):
            with self.subTest(n=n):
                c=self.coord(n,True)
                with ExitStack() as leases:
                    for m in SMALL[:min(n,3)]:leases.enter_context(c.lease(m))
                    self.assertEqual(sum(c.active.values()),min(n,3))
                    with self.assertRaisesRegex(AdmissionError,'GLOBAL_CONCURRENCY_LIMIT'):c.acquire('mimo9b')
                    with self.assertRaisesRegex(AdmissionError,'MODEL_CONCURRENCY_LIMIT'):c.acquire(SMALL[0])
                    if n<3:
                        with self.assertRaisesRegex(AdmissionError,'GLOBAL_CONCURRENCY_LIMIT'):c.acquire(SMALL[n])
                with c.lease('mimo9b'):
                    with self.assertRaisesRegex(AdmissionError,'GLOBAL_CONCURRENCY_LIMIT'):c.acquire('deepseek4b')
                self.assertEqual(sum(c.active.values()),0)
        c=self.coord()
        with c.lease('deepseek4b'),c.lease('qwen38'):
            with self.assertRaisesRegex(AdmissionError,'GLOBAL_CONCURRENCY_LIMIT'):c.acquire('dasd4b')
    def test_fourth_offered_waits_on_existing_queue_and_journal_remains_single_slot(self):
        c=self.coord(4,True)
        c.configure_recovery(self.root)
        held=[c.acquire(m) for m in SMALL]
        self.assertEqual(json.loads((self.root/'active-leases.json').read_text())['active'],{'mimo9b':0,**{m:1 for m in SMALL}})
        entered=threading.Event();release=threading.Event();outcome=[]
        def fourth():
            try:
                with c.lease(SMALL[0],wait_seconds=2,client='benchmark-fourth'):
                    outcome.append('admitted');entered.set();release.wait(2)
            except Exception as exc:outcome.append(str(exc))
        t=threading.Thread(target=fourth,daemon=True);t.start()
        try:
            deadline=time.monotonic()+1
            while not c.waiters and time.monotonic()<deadline:time.sleep(.005)
            self.assertEqual(len(c.waiters),1)
            self.assertFalse(entered.is_set())
            self.assertEqual(sum(c.active.values()),3)
            c.release(held.pop(0))
            self.assertTrue(entered.wait(1))
            self.assertEqual(sum(c.active.values()),3)
            self.assertTrue(all(n<=1 for n in json.loads((self.root/'active-leases.json').read_text())['active'].values()))
        finally:
            release.set();t.join(3)
            for m in held:c.release(m)
        self.assertEqual(outcome,['admitted'])
        self.assertEqual(sum(c.active.values()),0)

    def test_three_and_four_benchmark_never_production_serve_without_extra_opt_in(self):
        self.build(policy(4,True))
        with patch('runtime.model_gate.verify_parent_budget') as check, self.assertRaises(SystemExit):
            main(['--serve','--exclusive-traffic','--policy',str(self.p),'--compose',str(self.c)])
        check.assert_not_called()
        with patch('runtime.model_gate.verify_parent_budget') as check, self.assertRaises(SystemExit):
            main(['--serve','--exclusive-traffic','--isolated-small-model-benchmark','--state-dir',str(self.root),'--policy',str(self.p),'--compose',str(self.c)])
        check.assert_not_called()
        self.build()
        with patch('runtime.model_gate.verify_parent_budget') as check, self.assertRaises(SystemExit):
            main(['--serve','--exclusive-traffic','--isolated-small-model-benchmark','--policy',str(self.p),'--compose',str(self.c)])
        check.assert_not_called()
    def test_runtime_inspect_uses_exact_selected_cpuset_mimo6(self):
        _,s=self.build();spec=s['mimo9b'];d=ExistingContainerDriver(str(self.c))
        observed={'Name':'/ai-mimo9b','HostConfig':{'RestartPolicy':{'Name':'no'},
             'CgroupParent':'ai-core.slice','Memory':spec['memory_limit_bytes'],'NanoCpus':6_000_000_000,
             'CpusetCpus':'0-7','MemorySwap':spec['memory_limit_bytes'],'PortBindings':{}},
             'Config':{'Labels':{'com.docker.compose.project':'ai-core','com.docker.compose.service':'mimo9b'},
             'Cmd':['-m',spec['model_id'],'--host',spec['backend_socket']]},
             'Mounts':[{'Type':'volume','Name':'ai-core-backend-bus','Destination':'/run/ai-core-backend'}],
             'State':{'Running':True}}
        with patch.object(d,'_run',return_value=json.dumps([observed])):self.assertTrue(d.running(spec))
        for key,value in [('CpusetCpus','0-5'),('CpusetCpus','0-11'),('NanoCpus',8_000_000_000)]:
            wrong=copy.deepcopy(observed);wrong['HostConfig'][key]=value
            with self.subTest(key=key,value=value),patch.object(d,'_run',return_value=json.dumps([wrong])),self.assertRaises(AdmissionError):d.running(spec)
