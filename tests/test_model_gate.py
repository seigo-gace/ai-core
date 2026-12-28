import json
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch
from types import SimpleNamespace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib import error, request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from runtime.model_gate import (AdmissionError, Coordinator, ExistingContainerDriver, load_policy,
    make_handler, model_specs_from_compose, parse_bytes, verify_parent_budget)


class FakeDriver:
    def __init__(self, running=()):
        self.loaded=set(running)
        self.ops=[]
        self.ready=True
    def running(self, spec):
        return spec['service'] in self.loaded
    def healthy(self, spec):
        return self.ready
    def start(self, spec):
        self.ops.append(('start',spec['service']))
        self.loaded.add(spec['service'])
    def stop(self, spec):
        self.ops.append(('stop',spec['service']))
        self.loaded.remove(spec['service'])


def specs():
    return {name:{'service':name,'model_id':'/models/'+name+'.gguf',
      'backend_port':20000+i,'gate_port':21000+i,
      'warm':False,'memory_limit_bytes':9216000000,
      'cpu_limit':3.0}
      for i,name in enumerate(('granite','qwen3','ministral','coder'))}


class SourceTests(unittest.TestCase):
    def test_policy_and_candidate_model_contract(self):
        policy=load_policy(ROOT/'runtime/model-policy.yaml')
        self.assertEqual((policy['max_resident'],policy['max_active']),(2,2))
        self.assertEqual({m for m,x in policy['models'].items() if x['warm']},
                         {'coder','qwen35'})
        self.assertTrue(policy['restore_warm'])
        items=model_specs_from_compose(ROOT/'compose.runtime.yml',policy)
        self.assertEqual(set(items), {'coder','qwen35'})
        self.assertEqual(items['qwen35']['backend_socket'],
                         '/run/ai-core-backend/qwen35.sock')
        import yaml
        self.assertEqual(set(yaml.safe_load((ROOT/'compose.runtime.yml').read_text())['services']),set(items))
        self.assertEqual(items['coder']['model_id'],
                         '/models/qwen2.5-coder-7b-instruct-q4_k_m.gguf')
        self.assertEqual(items['qwen35']['memory_limit_bytes'],9216*(1024**2))
    def test_qwen35_candidate_preserves_shared_budget_and_private_socket(self):
        policy = load_policy(ROOT/'runtime/model-policy.yaml')
        items = model_specs_from_compose(ROOT/'compose.runtime.yml', policy)
        candidate = items['qwen35']
        self.assertEqual(candidate['model_id'], '/models/Qwen3.5-4B-Q4_K_M.gguf')
        self.assertEqual(candidate['gate_port'], 18185)
        self.assertEqual(candidate['backend_socket'], '/run/ai-core-backend/qwen35.sock')
        self.assertNotIn('backend_port', candidate)
        self.assertTrue(candidate['warm'])
        self.assertEqual((policy['max_resident'], policy['max_active'], policy['idle_seconds']),
                         (2, 2, 120))
        driver = FakeDriver(('coder',))
        coordinator = Coordinator(items, driver, max_loaded=policy['max_resident'],
                                  max_active=policy['max_active'])
        with coordinator.lease('qwen35'):
            self.assertIn('qwen35', driver.loaded)
            self.assertLessEqual(len(driver.loaded), 2)
            self.assertEqual(coordinator.active['qwen35'], 1)
        self.assertEqual(coordinator.active['qwen35'], 0)
        with coordinator.lease('coder'):
            self.assertIn('coder', driver.loaded)
            self.assertLessEqual(len(driver.loaded), 2)

    def test_policy_rejects_boolean_numeric_fields(self):
        import copy
        import yaml
        policy=load_policy(ROOT/'runtime/model-policy.yaml')
        variants=(
            ('gate_port', lambda p: p['models']['coder'].__setitem__('gate_port', True),
             'INVALID_GATE_PORT'),
            ('max_resident', lambda p: p.__setitem__('max_resident', True),
             'INVALID_ADMISSION_LIMITS'),
            ('max_active', lambda p: p.__setitem__('max_active', True),
             'INVALID_ADMISSION_LIMITS'),
            ('idle_seconds', lambda p: p.__setitem__('idle_seconds', True),
             'INVALID_IDLE_SECONDS'),
        )
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'policy.yaml'
            for label,mutate,error_code in variants:
                with self.subTest(field=label):
                    candidate=copy.deepcopy(policy)
                    mutate(candidate)
                    path.write_text(yaml.safe_dump(candidate),encoding='utf-8')
                    with self.assertRaisesRegex(ValueError,error_code):
                        load_policy(path)

    def test_policy_rejects_non_string_model_identifiers(self):
        import copy
        import yaml
        policy=load_policy(ROOT/'runtime/model-policy.yaml')
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'policy.yaml'
            for bad_key in (True, 42, None):
                with self.subTest(model_key=repr(bad_key)):
                    candidate=copy.deepcopy(policy)
                    candidate['models'][bad_key]=candidate['models'].pop('coder')
                    path.write_text(yaml.safe_dump(candidate, sort_keys=False),encoding='utf-8')
                    with self.assertRaisesRegex(ValueError,'INVALID_SERVICE_NAME'):
                        load_policy(path)

    def test_duplicate_gate_port_rejected(self):
        text=(ROOT/'runtime/model-policy.yaml').read_text()
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'policy.yaml'
            path.write_text(text.replace('gate_port: 18185','gate_port: 18184'))
            with self.assertRaisesRegex(ValueError,'DUPLICATE_GATE_PORT'):
                load_policy(path)
    def test_memory_input_rejects_invalid_values(self):
        self.assertEqual(parse_bytes('9216m'),9216*(1024**2))
        for value in ('0m','max','5g; rm','-1g'):
            with self.assertRaises(ValueError):
                parse_bytes(value)
    def test_docker_gate_parent_group_override_needs_no_systemd(self):
        policy=load_policy(ROOT/'runtime/model-policy.yaml')
        items=model_specs_from_compose(ROOT/'compose.runtime.yml',policy)
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)/'ai-core.slice'
            folder.mkdir()
            (folder/'memory.max').write_text('36000000000')
            (folder/'memory.high').write_text('34000000000')
            (folder/'cpu.max').write_text('600000 100000')
            with patch.dict('os.environ',{'AI_CORE_PARENT_CONTROL_GROUP':'/ai-core.slice'}):
                with patch('runtime.model_gate.subprocess.run',
                           side_effect=AssertionError('systemd must not run')):
                    budget=verify_parent_budget(items,policy,cgroup_root=Path(tmp))
            self.assertEqual(budget['parent_cpu_cores'],6)

    def test_docker_handoff_uses_parent_group_without_systemd(self):
        policy = load_policy(ROOT/'runtime/model-policy.yaml')
        items = model_specs_from_compose(ROOT/'compose.runtime.yml', policy)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)/'ai-core.slice'
            folder.mkdir()
            (folder/'memory.max').write_text(str(36*1024**3))
            (folder/'memory.high').write_text(str(34*1024**3))
            (folder/'memory.current').write_text(str(14*1024**3))
            (folder/'cpu.max').write_text('600000 100000')
            coordinator = Coordinator(items, FakeDriver())
            with patch.dict('os.environ',
                            {'AI_CORE_PARENT_CONTROL_GROUP':'/ai-core.slice'}):
                with patch('runtime.model_gate.parent_cgroup_folder',
                           side_effect=lambda **kwargs: folder) as resolver:
                    with patch('runtime.model_gate.subprocess.run',
                               side_effect=AssertionError('systemd must not run')):
                        budget = coordinator._verify_handoff_budget()
            self.assertEqual(resolver.call_count, 2)
            self.assertEqual(budget['parent_memory_current'], 14*1024**3)
            self.assertEqual(budget['selected_memory_ceiling'],
                             2*9216*(1024**2))

    def test_existing_parent_budget_preserved(self):
        policy=load_policy(ROOT/'runtime/model-policy.yaml')
        items=model_specs_from_compose(ROOT/'compose.runtime.yml',policy)
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)/'ai-core.slice'
            folder.mkdir()
            (folder/'memory.max').write_text('36000000000')
            (folder/'memory.high').write_text('34000000000')
            (folder/'cpu.max').write_text('600000 100000')
            budget=verify_parent_budget(items,policy,cgroup_root=Path(tmp),
                                        control_group='/ai-core.slice')
            self.assertEqual(budget['parent_cpu_cores'],6)
            (folder/'cpu.max').write_text('200000 100000')
            with self.assertRaisesRegex(AdmissionError,'EXCEED_PARENT_BUDGET'):
                verify_parent_budget(items,policy,cgroup_root=Path(tmp),
                                     control_group='/ai-core.slice')
            (folder/'cpu.max').write_text('max 100000')
            with self.assertRaisesRegex(AdmissionError,'PARENT_BUDGET_UNAVAILABLE'):
                verify_parent_budget(items,policy,cgroup_root=Path(tmp),
                                     control_group='/ai-core.slice')


class CoordinatorTests(unittest.TestCase):
    def test_restarted_gate_keeps_journaled_lease_until_slots_idle(self):
        with tempfile.TemporaryDirectory() as tmp:
            driver=FakeDriver(('coder','qwen3'))
            before=Coordinator(specs(),driver)
            before.configure_recovery(tmp)
            before.acquire('coder')
            state=json.loads((Path(tmp)/'active-leases.json').read_text())
            self.assertEqual(state['active']['coder'],1)
            # Simulated process crash: a new Coordinator starts while the
            # previous process had an active inference lease.
            after=Coordinator(specs(),driver)
            after.configure_recovery(tmp)
            after.preflight()
            self.assertEqual(after.orphaned,{'coder'})
            with self.assertRaisesRegex(AdmissionError,'ORPHANED_LEASE'):
                after.acquire('coder')
            # Another idle model can still be swapped in. The orphaned
            # backend may not be evicted or used until its slots are idle.
            with after.lease('granite'):
                self.assertIn('coder',driver.loaded)
                self.assertNotIn('qwen3',driver.loaded)
            after._backend_slots_idle=lambda name: True
            after.recover_orphans()
            self.assertEqual(after.orphaned,{'coder'})
            after.recover_orphans()
            self.assertEqual(after.orphaned,set())
            with after.lease('coder'):
                self.assertEqual(json.loads((Path(tmp)/'active-leases.json').read_text())['active']['coder'],1)
            self.assertEqual(json.loads((Path(tmp)/'active-leases.json').read_text())['active']['coder'],0)

    def test_three_inherited_models_recover_to_two_without_forced_stop(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=FakeDriver(('coder','qwen3','granite'))
            c=Coordinator(specs(),d)
            c.configure_recovery(tmp)
            c.preflight()
            self.assertEqual(c.orphaned,{'coder','qwen3','granite'})
            self.assertEqual(d.ops,[])
            c._backend_slots_idle=lambda model: True
            c.reap()
            self.assertEqual(len(d.loaded),3)
            c.reap()
            self.assertLessEqual(len(d.loaded),2)
            self.assertEqual(c.orphaned,set())
            self.assertEqual(len([op for op,_ in d.ops if op=='stop']),1)

    def test_four_inherited_residents_still_rejected_with_journal(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=FakeDriver(('coder','qwen3','granite','ministral'))
            c=Coordinator(specs(),d)
            c.configure_recovery(tmp)
            with self.assertRaisesRegex(AdmissionError,'EXISTING_RESIDENCY_EXCEEDS_POLICY'):
                c.preflight()
            self.assertEqual(d.ops,[])

    def test_durable_handoff_restarts_and_reconciles_owned_completion(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = FakeDriver(('coder', 'qwen3'))
            first = Coordinator(specs(), d, handoff_budget_check=lambda: {
                'selected_memory_ceiling': 27, 'selected_cpu_ceiling': 6})
            first.configure_recovery(tmp)
            first.preflight()
            ticket = first.handoff_begin('coder', 'granite', 'project-a')
            self.assertEqual(len(d.loaded), 3)
            journal = json.loads((Path(tmp) / 'handoff-state.json').read_text())
            self.assertEqual(journal['handoff']['ticket'], ticket['ticket'])
            self.assertEqual(journal['handoff']['final_action'], None)
            # Simulate the Gate exiting without running its in-memory cleanup.
            second = Coordinator(specs(), d)
            second.configure_recovery(tmp)
            second.preflight()
            self.assertEqual(len(d.loaded), 3)
            with self.assertRaisesRegex(AdmissionError, 'HANDOFF_IN_PROGRESS'):
                second.handoff_begin('qwen3', 'ministral', 'project-b')
            with self.assertRaisesRegex(AdmissionError, 'ORPHANED_LEASE'):
                second.handoff_finish('project-a', ticket=ticket['ticket'])
            second._backend_slots_idle = lambda model: True
            second.recover_orphans()
            second.recover_orphans()
            second.handoff_finish('project-a', ticket=ticket['ticket'])
            self.assertEqual(d.loaded, {'qwen3', 'granite'})
            self.assertIsNone(second.handoff)
            self.assertIsNone(json.loads((Path(tmp) / 'handoff-state.json').read_text())['handoff'])

    def test_committed_handoff_completion_survives_failed_stop_restart(self):
        class StopOnce(FakeDriver):
            fail = True
            def stop(self, spec):
                if spec['service'] == 'coder' and self.fail:
                    raise OSError('stop interrupted')
                super().stop(spec)
        with tempfile.TemporaryDirectory() as tmp:
            d = StopOnce(('coder', 'qwen3'))
            first = Coordinator(specs(), d, handoff_budget_check=lambda: {
                'selected_memory_ceiling': 27, 'selected_cpu_ceiling': 6})
            first.configure_recovery(tmp)
            first.preflight()
            ticket = first.handoff_begin('coder', 'granite', 'p')
            with self.assertRaisesRegex(OSError, 'stop interrupted'):
                first.handoff_finish('p', ticket=ticket['ticket'])
            self.assertEqual(json.loads((Path(tmp) / 'handoff-state.json').read_text())
                             ['handoff']['final_action'], 'complete')
            after = Coordinator(specs(), d)
            after.configure_recovery(tmp)
            after.preflight()
            with self.assertRaisesRegex(AdmissionError, 'HANDOFF_OUTCOME_ALREADY_COMMITTED'):
                after.handoff_finish('p', completed=False, ticket=ticket['ticket'])
            d.fail = False
            after._backend_slots_idle = lambda model: True
            after.recover_orphans()
            after.recover_orphans()
            # Even after deadline expiry, a committed completion finishes
            # the old-model stop instead of aborting the new model.
            after.handoff['expires'] = after.clock() - 1
            self.assertTrue(after.handoff_expire())
            self.assertEqual(d.loaded, {'qwen3', 'granite'})
            self.assertIsNone(after.handoff)

    def test_corrupt_handoff_journal_denies_startup(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / 'handoff-state.json').write_text('{"schema":1,"handoff":{"from":"coder"}}')
            controller = Coordinator(specs(), FakeDriver())
            with self.assertRaisesRegex(AdmissionError, 'HANDOFF_JOURNAL_CORRUPT'):
                controller.configure_recovery(tmp)

    def test_handoff_journal_write_failure_prevents_third_start(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = FakeDriver(('coder', 'qwen3'))
            controller = Coordinator(specs(), d, handoff_budget_check=lambda: {
                'selected_memory_ceiling': 27, 'selected_cpu_ceiling': 6})
            controller.configure_recovery(tmp)
            with patch.object(controller, '_persist_handoff',
                              side_effect=AdmissionError(503, 'HANDOFF_JOURNAL_WRITE_FAILED')):
                with self.assertRaisesRegex(AdmissionError, 'HANDOFF_JOURNAL_WRITE_FAILED'):
                    controller.handoff_begin('coder', 'granite', 'p')
            self.assertEqual(d.loaded, {'coder', 'qwen3'})
            self.assertIsNone(controller.handoff)

    def test_orphaned_lease_reserves_global_capacity_after_crash(self):
        # With three provisioned residents, one old inference may still be
        # running after restart. Never dispatch two more at once.
        with tempfile.TemporaryDirectory() as folder:
            d=FakeDriver(('coder','qwen3','granite'))
            first=Coordinator(specs(),d,max_loaded=3,max_active=2)
            first.configure_recovery(folder)
            first.acquire('coder')
            recovered=Coordinator(specs(),d,max_loaded=3,max_active=2)
            recovered.configure_recovery(folder)
            recovered.preflight()
            self.assertEqual(recovered.orphaned,{'coder'})
            with recovered.lease('qwen3'):
                with self.assertRaisesRegex(AdmissionError,'GLOBAL_CONCURRENCY_LIMIT'):
                    recovered.acquire('granite')
                self.assertEqual(recovered.active['granite'],0)
            recovered._backend_slots_idle=lambda name: True
            recovered.recover_orphans()
            recovered.recover_orphans()
            self.assertEqual(recovered.orphaned,set())
            with recovered.lease('qwen3'):
                with recovered.lease('granite'):
                    self.assertEqual(sum(recovered.active.values()),2)
            self.assertEqual(recovered.semaphore._value,2)

    def test_orphaned_unrelated_model_blocks_temporary_third_handoff(self):
        with tempfile.TemporaryDirectory() as folder:
            d=FakeDriver(('coder','qwen3'))
            old=Coordinator(specs(),d)
            old.configure_recovery(folder)
            old.acquire('coder')
            after=Coordinator(specs(),d)
            after.configure_recovery(folder)
            with self.assertRaisesRegex(AdmissionError,'ORPHANED_LEASE_RECOVERY_PENDING'):
                after.handoff_begin('qwen3','granite','probe-owner')
            self.assertEqual(d.loaded,{'coder','qwen3'})
            self.assertEqual(after.handoff,None)
            self.assertEqual(d.ops,[])

    def test_multiple_orphans_quarantine_global_capacity(self):
        with tempfile.TemporaryDirectory() as folder:
            d=FakeDriver(('coder','qwen3','granite'))
            first=Coordinator(specs(),d,max_loaded=3,max_active=2)
            first.configure_recovery(folder)
            first.acquire('coder')
            first.acquire('qwen3')
            recovered=Coordinator(specs(),d,max_loaded=3,max_active=2)
            recovered.configure_recovery(folder)
            with self.assertRaisesRegex(AdmissionError,'GLOBAL_CONCURRENCY_LIMIT'):
                recovered.acquire('granite')
            self.assertEqual(recovered.active['granite'],0)

    def test_recovery_journal_failure_keeps_orphan_capacity_reserved(self):
        with tempfile.TemporaryDirectory() as folder:
            driver=FakeDriver(('coder','qwen3','granite'))
            before=Coordinator(specs(),driver,max_loaded=3,max_active=2)
            before.configure_recovery(folder)
            before.acquire('coder')
            after=Coordinator(specs(),driver,max_loaded=3,max_active=2)
            after.configure_recovery(folder)
            after.preflight()
            after._backend_slots_idle=lambda _:True
            after.recover_orphans()
            self.assertEqual(after.orphaned,{'coder'})
            with patch.object(after,'_persist_leases',
                              side_effect=AdmissionError(503,'LEASE_JOURNAL_WRITE_FAILED')):
                with self.assertRaisesRegex(AdmissionError,'LEASE_JOURNAL_WRITE_FAILED'):
                    after.recover_orphans()
            self.assertEqual(after.orphaned,{'coder'})
            self.assertEqual(after.orphan_idle_samples['coder'],2)
            with after.lease('qwen3'):
                with self.assertRaisesRegex(AdmissionError,'GLOBAL_CONCURRENCY_LIMIT'):
                    after.acquire('granite')
            after.recover_orphans()
            self.assertEqual(after.orphaned,set())
            self.assertEqual(json.loads((Path(folder)/'active-leases.json').read_text())['active']['coder'],0)

    def test_corrupt_lease_journal_blocks_start(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp)/'active-leases.json').write_text('{not valid')
            c=Coordinator(specs(),FakeDriver(('coder',)))
            with self.assertRaisesRegex(AdmissionError,'LEASE_JOURNAL_CORRUPT'):
                c.configure_recovery(tmp)
            self.assertEqual(c.driver.ops,[])

    def test_journal_write_failure_does_not_grant_lease(self):
        c=Coordinator(specs(),FakeDriver(('coder',)))
        with patch.object(c,'_persist_leases',side_effect=AdmissionError(503,'LEASE_JOURNAL_WRITE_FAILED')):
            with self.assertRaisesRegex(AdmissionError,'LEASE_JOURNAL_WRITE_FAILED'):
                c.acquire('coder')
        self.assertEqual(c.active['coder'],0)
        self.assertEqual(c.semaphore._value,2)

    def test_three_competing_clients_rotate_without_starving_third(self):
        coordinator = Coordinator(specs(), FakeDriver(('coder',)))
        a1, a2, b1, c1 = [object() for _ in range(4)]
        coordinator.waiters = [a1, a2, b1, c1]
        coordinator.waiter_clients = {a1: 'client-a', a2: 'client-a',
                                      b1: 'client-b', c1: 'client-c'}
        self.assertIs(coordinator._next_waiter(), a1)
        coordinator.last_served_client = 'client-a'
        self.assertIs(coordinator._next_waiter(), b1)
        coordinator.last_served_client = 'client-b'
        self.assertIs(coordinator._next_waiter(), c1)
        coordinator.last_served_client = 'client-c'
        self.assertIs(coordinator._next_waiter(), a1)
        # FIFO within the client remains intact after its first request ends.
        coordinator.waiters.remove(a1)
        coordinator.waiter_clients.pop(a1)
        coordinator.last_served_client = 'client-c'
        self.assertIs(coordinator._next_waiter(), a2)

    def test_finite_wait_released_by_prior_lease(self):
        import time
        c=Coordinator(specs(),FakeDriver(('coder',)))
        acquired=threading.Event()
        released=threading.Event()
        with c.lease('coder'):
            def worker():
                with c.lease('coder',wait_seconds=2):
                    acquired.set()
                released.set()
            t=threading.Thread(target=worker)
            t.start()
            time.sleep(0.08)
            self.assertFalse(acquired.is_set())
        t.join(timeout=2)
        self.assertFalse(t.is_alive())
        self.assertTrue(acquired.is_set())
        self.assertTrue(released.is_set())
        self.assertEqual(c.active['coder'],0)

    def test_scoped_training_allows_queue_registration_not_inference(self):
        import time
        from runtime.model_gate import model_resource_lock,training_execution_lock
        items={name:{"service":name,"model_id":name,"warm":False,"memory_limit_bytes":1024**3,
                     "cpu_limit":3.0} for name in ("qwen35","coder")}
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d);c=Coordinator(items,FakeDriver())
            c.configure_recovery(folder)
            acquired=threading.Event();errors=[]
            def call():
                try:
                    with c.lease("qwen35",wait_seconds=2):acquired.set()
                except BaseException as exc:errors.append(exc)
            with training_execution_lock(folder,"qwen35"):
                t=threading.Thread(target=call);t.start()
                deadline=time.monotonic()+1
                while not c.waiters and time.monotonic()<deadline:time.sleep(.01)
                self.assertEqual(len(c.waiters),1)
                self.assertFalse(acquired.is_set())
                self.assertEqual(c.active["qwen35"],0)
                self.assertFalse(c.driver.ops)
            t.join(3)
            self.assertFalse(t.is_alive())
            self.assertEqual(errors,[])
            self.assertTrue(acquired.is_set())
            self.assertFalse(c.waiters)

    def test_fail_fast_cannot_overtake_waiting_admission(self):
        c=Coordinator(specs(),FakeDriver(('coder',)))
        queued=object()
        with c.wait_condition:
            c.waiters.append(queued)
        try:
            with self.assertRaisesRegex(AdmissionError,'ADMISSION_QUEUE_BUSY'):
                c.acquire_wait('coder',wait_seconds=0)
            self.assertEqual(c.active['coder'],0)
        finally:
            with c.wait_condition:
                c.waiters.remove(queued)

    def test_multiple_callers_alternate_when_waiting(self):
        c=Coordinator(specs(),FakeDriver(('coder',)))
        a1,a2,b1=object(),object(),object()
        with c.wait_condition:
            c.waiters[:]=[a1,a2,b1]
            c.waiter_clients.update({a1:'alpha',a2:'alpha',b1:'beta'})
            self.assertIs(c._next_waiter(),a1)
            c.last_served_client='alpha'
            self.assertIs(c._next_waiter(),b1)
            c.waiters.remove(b1)
            c.last_served_client='beta'
            self.assertIs(c._next_waiter(),a1)
            c.waiters.remove(a1)
            self.assertIs(c._next_waiter(),a2)

    def test_fail_fast_ready_request_bypasses_dispatched_cold_waiter(self):
        loading=threading.Event()
        resume=threading.Event()
        errors=[]
        class SlowStart(FakeDriver):
            def start(self, spec):
                loading.set()
                if not resume.wait(3):
                    raise TimeoutError('cold start stalled')
                super().start(spec)
        c=Coordinator(specs(),SlowStart(('coder',)))
        def cold():
            try:
                with c.lease('granite',wait_seconds=2,client='cold-client'):
                    pass
            except Exception as exc:
                errors.append(type(exc).__name__)
        worker=threading.Thread(target=cold,daemon=True)
        worker.start()
        try:
            self.assertTrue(loading.wait(2))
            with c.lease('coder',client='ready-client'):
                self.assertEqual(c.active['coder'],1)
        finally:
            resume.set()
            worker.join(timeout=4)
        self.assertFalse(worker.is_alive())
        self.assertEqual(errors,[])
        self.assertEqual(c.waiters,[])
        self.assertEqual(c.waiter_inflight,set())

    def test_waiting_ready_request_works_during_other_cold_load(self):
        loading=threading.Event()
        allow_start=threading.Event()
        failures=[]
        class SlowStart(FakeDriver):
            def start(self, spec):
                loading.set()
                if not allow_start.wait(3):
                    raise TimeoutError('cold start timed out')
                super().start(spec)
        c=Coordinator(specs(),SlowStart(('coder',)))
        def cold():
            try:
                with c.lease('granite',wait_seconds=2,client='client-a'):
                    pass
            except Exception as e:
                failures.append(repr(e))
        th=threading.Thread(target=cold,daemon=True)
        th.start()
        try:
            self.assertTrue(loading.wait(2))
            with c.lease('coder',wait_seconds=1,client='client-b'):
                self.assertEqual(c.active['coder'],1)
                self.assertFalse(allow_start.is_set())
        finally:
            allow_start.set()
            th.join(timeout=4)
        self.assertFalse(th.is_alive())
        self.assertEqual(failures,[])
        self.assertEqual(c.waiters,[])
        self.assertEqual(c.waiter_inflight,set())

    def test_client_label_validation_and_metadata_reclamation(self):
        c=Coordinator(specs(),FakeDriver(('coder',)))
        for label in ('bad client', '', 'x'*65, 'a/b', 'é'):
            with self.assertRaisesRegex(AdmissionError,'INVALID_CLIENT_LABEL'):
                c.acquire_wait('coder',wait_seconds=0.1,client=label)
        with c.lease('coder',wait_seconds=0.3,client='project-1'):
            self.assertEqual(c.last_served_client,'project-1')
        self.assertEqual(c.waiters,[])
        self.assertEqual(c.waiter_clients,{})

    def test_waiting_queue_rejects_over_capacity_without_leak(self):
        c=Coordinator(specs(),FakeDriver(('coder',)))
        c.waiters=[object() for _ in range(64)]
        with self.assertRaisesRegex(AdmissionError,'ADMISSION_QUEUE_FULL'):
            c.acquire_wait('coder',wait_seconds=0.01)
        self.assertEqual(len(c.waiters),64)
        with self.assertRaisesRegex(AdmissionError,'INVALID_WAIT_DEADLINE'):
            c.acquire_wait('coder',wait_seconds=-1)

    def test_cold_start_after_wait_deadline_releases_inference_slot(self):
        class SlowStart(FakeDriver):
            def start(self, spec):
                super().start(spec)
                now[0] += 2.0
        now=[100.0]
        c=Coordinator(specs(),SlowStart(),clock=lambda: now[0])
        with self.assertRaisesRegex(AdmissionError,'ADMISSION_DEADLINE_EXPIRED'):
            c.acquire_wait('coder',wait_seconds=1)
        self.assertEqual(c.active['coder'],0)
        self.assertEqual(c.waiters,[])
        # Even when the backend is ready, expiry must not strand the
        # global active slot or block a later caller.
        with c.lease('coder'):
            self.assertEqual(c.active['coder'],1)
        self.assertEqual(c.active['coder'],0)

    def test_unknown_model_never_joins_wait_queue(self):
        c=Coordinator(specs(),FakeDriver(('coder',)))
        with self.assertRaisesRegex(AdmissionError,'UNKNOWN_MODEL'):
            c.acquire_wait('missing',wait_seconds=1)
        self.assertEqual(c.waiters,[])

    def test_finite_wait_deadline_reclaims_queue(self):
        c=Coordinator(specs(),FakeDriver(('coder',)))
        with c.lease('coder'):
            with self.assertRaisesRegex(AdmissionError,'ADMISSION_DEADLINE_EXPIRED'):
                c.acquire_wait('coder',wait_seconds=0.03)
        self.assertEqual(c.waiters,[])
        self.assertEqual(c.active['coder'],0)


    def test_old_four_resident_not_stopped_automatically(self):
        d=FakeDriver(specs())
        c=Coordinator(specs(),d)
        with self.assertRaisesRegex(AdmissionError,'EXISTING_RESIDENCY_EXCEEDS_POLICY'):
            c.preflight()
        self.assertEqual(d.ops,[])
    def test_cold_start_reuses_warm_slot(self):
        d=FakeDriver(('coder','qwen3'))
        c=Coordinator(specs(),d)
        with c.lease('granite'):
            self.assertEqual(len(d.loaded),2)
            self.assertIn('granite',d.loaded)
        self.assertEqual(d.ops[:2],[('stop','coder'),('start','granite')])
    def test_two_leased_models_do_not_allow_third_request(self):
        d=FakeDriver(('coder','qwen3'))
        c=Coordinator(specs(),d)
        with c.lease('coder'):
            with c.lease('qwen3'):
                with self.assertRaisesRegex(AdmissionError,'GLOBAL_CONCURRENCY_LIMIT'):
                    c.acquire('ministral')
        self.assertEqual(d.ops,[])
    def test_one_resident_lease_never_evicted(self):
        d=FakeDriver(('coder',))
        c=Coordinator(specs(),d,max_loaded=1,max_active=1)
        with c.lease('coder'):
            with self.assertRaises(AdmissionError):
                c.acquire('granite')
        self.assertEqual(d.ops,[])
    def test_busy_single_model_denied_without_state_loss(self):
        d=FakeDriver(('coder','qwen3'))
        c=Coordinator(specs(),d)
        with c.lease('coder'):
            with self.assertRaisesRegex(AdmissionError,'MODEL_CONCURRENCY_LIMIT'):
                c.acquire('coder')
            self.assertEqual(c.active['coder'],1)
        self.assertEqual(c.active['coder'],0)

    def test_slow_cold_eviction_does_not_block_other_ready_model(self):
        stopped=threading.Event()
        allow_stop=threading.Event()
        errors=[]
        class SlowEvictionDriver(FakeDriver):
            def stop(self, spec):
                stopped.set()
                if not allow_stop.wait(3):
                    raise TimeoutError('cold eviction stalled')
                super().stop(spec)
        driver=SlowEvictionDriver(('coder','qwen3'))
        controller=Coordinator(specs(),driver)
        def cold():
            try:
                with controller.lease('granite'):
                    pass
            except Exception as exc:
                errors.append(exc)
        worker=threading.Thread(target=cold,daemon=True)
        worker.start()
        try:
            self.assertTrue(stopped.wait(2),'eviction did not begin')
            # Coder is chosen as victim by the existing LRU tie-breaker.
            # The other resident must remain immediately leasable.
            with controller.lease('qwen3'):
                self.assertEqual(controller.active['qwen3'],1)
            with self.assertRaisesRegex(AdmissionError,'MODEL_TRANSITION_BUSY'):
                controller.acquire('coder')
        finally:
            allow_stop.set()
            worker.join(timeout=3)
        self.assertFalse(worker.is_alive())
        self.assertEqual(errors,[])
        self.assertEqual(controller.transitioning,set())
        self.assertEqual(len(driver.loaded),2)

    def test_slow_cold_start_does_not_consume_ready_inference_capacity(self):
        loading = threading.Event()
        continue_start = threading.Event()
        errors = []
        class SlowStart(FakeDriver):
            def start(self, spec):
                loading.set()
                if not continue_start.wait(3):
                    raise TimeoutError('cold start stalled')
                super().start(spec)
        driver = SlowStart(('coder',))
        coordinator = Coordinator(specs(), driver, max_active=1)
        def cold():
            try:
                with coordinator.lease('granite'):
                    pass
            except Exception as exc:
                errors.append(exc)
        worker = threading.Thread(target=cold, daemon=True)
        worker.start()
        try:
            self.assertTrue(loading.wait(2))
            with coordinator.lease('coder'):
                self.assertEqual(coordinator.active['coder'], 1)
            self.assertEqual(coordinator.active['granite'], 0)
        finally:
            continue_start.set()
            worker.join(timeout=3)
        self.assertFalse(worker.is_alive())
        self.assertEqual(errors, [])
        self.assertEqual(coordinator.active['granite'], 0)
        self.assertEqual(coordinator.transitioning, set())

    def test_idle_unload_does_not_hold_lock_for_ready_warm_request(self):
        stopped=threading.Event()
        allow_stop=threading.Event()
        errors=[]
        class SlowStopDriver(FakeDriver):
            def stop(self, spec):
                stopped.set()
                if not allow_stop.wait(3):
                    raise TimeoutError('test stop stalled')
                super().stop(spec)
        driver=SlowStopDriver(('coder','ministral'))
        now=[10.0]
        coordinator=Coordinator(specs(),driver,idle_seconds=10,
                                clock=lambda:now[0])
        with coordinator.lease('ministral'):
            pass
        now[0]=50.0
        def maintenance():
            try:
                coordinator.reap()
            except Exception as exc:
                errors.append(exc)
        worker=threading.Thread(target=maintenance,daemon=True)
        worker.start()
        try:
            self.assertTrue(stopped.wait(2),'idle unload did not begin')
            with coordinator.lease('coder'):
                self.assertEqual(coordinator.active['coder'],1)
            with self.assertRaisesRegex(AdmissionError,'MODEL_TRANSITION_BUSY'):
                coordinator.acquire('ministral')
        finally:
            allow_stop.set()
            worker.join(timeout=3)
        self.assertFalse(worker.is_alive())
        self.assertEqual(errors,[])
        self.assertEqual(driver.loaded,{'coder'})
        self.assertEqual(coordinator.transitioning,set())

    def test_failed_idle_stop_does_not_poison_transition_and_can_retry(self):
        class TransientStop(FakeDriver):
            fail=True
            def stop(self, spec):
                if self.fail:
                    raise AdmissionError(503, 'EXISTING_CONTAINER_COMMAND_FAILED')
                super().stop(spec)
        d=TransientStop(('coder',))
        clock=[0.0]
        c=Coordinator(specs(),d,idle_seconds=10,clock=lambda:clock[0])
        with c.lease('coder'):
            pass
        clock[0]=11.0
        with self.assertRaisesRegex(AdmissionError,'EXISTING_CONTAINER_COMMAND_FAILED'):
            c.reap()
        self.assertEqual(c.transitioning,set())
        self.assertEqual(d.loaded,{'coder'})
        d.fail=False
        c.reap()
        self.assertEqual(d.loaded,set())

    def test_four_models_rotate_through_two_slots_on_demand(self):
        driver=FakeDriver(('coder','qwen3'))
        controller=Coordinator(specs(),driver,idle_seconds=10)
        self.assertEqual(len(driver.loaded),2)
        for requested in ('granite','ministral','coder','qwen3'):
            with controller.lease(requested):
                self.assertIn(requested,driver.loaded)
                self.assertLessEqual(len(driver.loaded),2)
            self.assertLessEqual(len(driver.loaded),2)
        self.assertEqual(driver.loaded,{'coder','qwen3'})
        self.assertEqual([op for op,_ in driver.ops if op=='start'],
                         ['start']*4)

    def test_handoff_from_nonresident_at_zero_one_two_residents(self):
        # Handoff identifies two model names, not two pre-running processes.
        for initially_running in ((), ('qwen3',), ('qwen3','ministral')):
            with self.subTest(running=initially_running):
                driver = FakeDriver(initially_running)
                coordinator = Coordinator(specs(), driver, handoff_budget_check=lambda: {
                    'selected_memory_ceiling':27, 'selected_cpu_ceiling':6})
                handoff = coordinator.handoff_begin('coder','granite','project-a')
                self.assertIn('granite',driver.loaded)
                self.assertLessEqual(len(driver.loaded),3)
                coordinator.handoff_finish('project-a',ticket=handoff['ticket'])
                self.assertLessEqual(len(driver.loaded),2)
                self.assertIn('granite',driver.loaded)
                self.assertIsNone(coordinator.handoff)

    def test_nonresident_source_handoff_waits_for_foreign_lease(self):
        driver = FakeDriver(('qwen3','ministral'))
        coordinator = Coordinator(specs(),driver,handoff_budget_check=lambda: {
            'selected_memory_ceiling':27, 'selected_cpu_ceiling':6})
        state = coordinator.handoff_begin('coder','granite','project-a')
        coordinator.acquire('qwen3')
        coordinator.acquire('ministral')
        try:
            with self.assertRaisesRegex(AdmissionError,'HANDOFF_MODEL_LEASED'):
                coordinator.handoff_finish('project-a',ticket=state['ticket'])
            self.assertEqual(driver.loaded,{'qwen3','ministral','granite'})
            self.assertIsNotNone(coordinator.handoff)
        finally:
            coordinator.release('qwen3')
            coordinator.release('ministral')
        coordinator.handoff_finish('project-a',ticket=state['ticket'])
        self.assertLessEqual(len(driver.loaded),2)
        self.assertIn('granite',driver.loaded)

    def test_nonresident_source_abort_reclaims_target(self):
        driver = FakeDriver(('qwen3','ministral'))
        coordinator = Coordinator(specs(),driver,handoff_budget_check=lambda: {
            'selected_memory_ceiling':27, 'selected_cpu_ceiling':6})
        state = coordinator.handoff_begin('coder','granite','project-a')
        self.assertEqual(len(driver.loaded),3)
        coordinator.handoff_finish('project-a',completed=False,ticket=state['ticket'])
        self.assertEqual(driver.loaded,{'qwen3','ministral'})
        self.assertIsNone(coordinator.handoff)

    def test_nonresident_source_expiry_reclaims_target(self):
        driver = FakeDriver(('qwen3','ministral'))
        now = [100.0]
        coordinator = Coordinator(specs(),driver,clock=lambda:now[0],
                                  handoff_budget_check=lambda: {
            'selected_memory_ceiling':27, 'selected_cpu_ceiling':6})
        coordinator.handoff_begin('coder','granite','project-a',ttl=2)
        now[0]=103.0
        self.assertTrue(coordinator.handoff_expire())
        self.assertEqual(driver.loaded,{'qwen3','ministral'})
        self.assertIsNone(coordinator.handoff)

    def test_nonresident_source_stop_failure_retains_reservation(self):
        class FailingStop(FakeDriver):
            fail_stop = True
            def stop(self, spec):
                if self.fail_stop and spec['service'] != 'granite':
                    raise OSError('temporary stop failure')
                super().stop(spec)
        driver = FailingStop(('qwen3','ministral'))
        coordinator = Coordinator(specs(),driver,handoff_budget_check=lambda: {
            'selected_memory_ceiling':27,'selected_cpu_ceiling':6})
        state = coordinator.handoff_begin('coder','granite','project-a')
        with self.assertRaisesRegex(OSError,'temporary stop failure'):
            coordinator.handoff_finish('project-a',ticket=state['ticket'])
        self.assertEqual(len(driver.loaded),3)
        self.assertIsNotNone(coordinator.handoff)
        driver.fail_stop = False
        coordinator.handoff_finish('project-a',ticket=state['ticket'])
        self.assertIn('granite',driver.loaded)
        self.assertLessEqual(len(driver.loaded),2)
        self.assertIsNone(coordinator.handoff)

    def test_pending_handoff_cannot_be_finished_early(self):
        driver = FakeDriver(('coder','qwen3'))
        c = Coordinator(specs(),driver,handoff_budget_check=lambda: {
            'selected_memory_ceiling':27,'selected_cpu_ceiling':6})
        c.handoff = {'from':'coder','to':'qwen3','owner':'project-a',
                     'ticket':'pending-ticket','expires':None,'started_target':False}
        with self.assertRaisesRegex(AdmissionError,'HANDOFF_NOT_READY'):
            c.handoff_finish('project-a',ticket='pending-ticket')
        self.assertIsNotNone(c.handoff)
        self.assertEqual(driver.loaded,{'coder','qwen3'})

    def test_handoff_ticket_prevents_cross_project_completion(self):
        d=FakeDriver(('coder','qwen3'))
        c=Coordinator(specs(),d,handoff_budget_check=lambda: {
            'selected_memory_ceiling':27, 'selected_cpu_ceiling':6})
        state=c.handoff_begin('coder','granite','project-a')
        self.assertGreaterEqual(len(state['ticket']),32)
        with self.assertRaisesRegex(AdmissionError,'HANDOFF_TICKET_INVALID'):
            c.handoff_finish('project-a',ticket='invalid')
        self.assertEqual(d.loaded,{'coder','qwen3','granite'})
        c.handoff_finish('project-a',ticket=state['ticket'])
        self.assertEqual(d.loaded,{'granite','qwen3'})

    def test_clean_unmapped_cache_allows_bounded_third_without_changing_limits(self):
        # A stopped model's clean file cache need not be counted as pinned RAM.
        # Preserve half of that cache as an extra conservative safety margin.
        budget={'parent_memory_max':36*1024**3,
                'parent_memory_high':34*1024**3,
                'parent_cpu_cores':6,
                'selected_memory_ceiling':18*1024**3,
                'selected_cpu_ceiling':6}
        driver=FakeDriver(('granite','qwen3'))
        c=Coordinator(specs(),driver)
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            (folder/'memory.current').write_text('30307172352')
            (folder/'memory.stat').write_text(
                'file 20343791616\nfile_mapped 10338078720\n'
                'file_dirty 0\nfile_writeback 0\nshmem 0\n')
            with patch('runtime.model_gate.verify_parent_budget',return_value=budget):
                with patch('runtime.model_gate.parent_cgroup_folder',return_value=folder):
                    result=c._verify_handoff_budget()
                    self.assertGreater(result['estimated_clean_cache_allowance'],4*1024**3)
                    self.assertEqual(result['parent_memory_current'],30307172352)
                    # The same total file usage is NOT headroom when most of
                    # its pages are mapped by active models.
                    (folder/'memory.stat').write_text(
                        'file 20343791616\nfile_mapped 20000000000\n'
                        'file_dirty 0\nfile_writeback 0\nshmem 0\n')
                    with self.assertRaisesRegex(AdmissionError,
                                                'HANDOFF_INSUFFICIENT_LIVE_HEADROOM'):
                        c._verify_handoff_budget()
                    (folder/'memory.stat').unlink()
                    with self.assertRaisesRegex(AdmissionError,
                                                'HANDOFF_MEMORY_STAT_UNAVAILABLE'):
                        c._verify_handoff_budget()
        self.assertEqual(driver.ops,[])
        self.assertEqual(driver.loaded,{'granite','qwen3'})

    def test_live_parent_budget_denies_third_at_memory_high(self):
        d=FakeDriver(('coder','qwen3'))
        c=Coordinator(specs(),d)
        budget={'parent_memory_max':36*1024**3,
                'parent_memory_high':34*1024**3,
                'parent_cpu_cores':6,
                'selected_memory_ceiling':18*1024**3,
                'selected_cpu_ceiling':6}
        process=SimpleNamespace(returncode=0,stdout='/ai.slice/ai-core.slice')
        real_read=Path.read_text
        def memory_file(path,*args,**kwargs):
            if str(path).endswith('/memory.current'):
                return str(27*1024**3)
            if str(path).endswith('/memory.stat'):
                return ('file 0\nfile_mapped 0\nfile_dirty 0\n'
                        'file_writeback 0\nshmem 0\n')
            return real_read(path,*args,**kwargs)
        with patch('runtime.model_gate.verify_parent_budget',return_value=budget):
            with patch('runtime.model_gate.subprocess.run',return_value=process):
                with patch('pathlib.Path.read_text',new=memory_file):
                    with self.assertRaisesRegex(AdmissionError,'HANDOFF_INSUFFICIENT_LIVE_HEADROOM'):
                        c.handoff_begin('coder','granite','p')
        self.assertEqual(d.ops,[])
        self.assertEqual(d.loaded,{'coder','qwen3'})
        self.assertIsNone(c.handoff)

    def test_live_parent_budget_allows_third_with_headroom(self):
        d=FakeDriver(('coder','qwen3'))
        c=Coordinator(specs(),d)
        budget={'parent_memory_max':36*1024**3,
                'parent_memory_high':34*1024**3,
                'parent_cpu_cores':6,
                'selected_memory_ceiling':18*1024**3,
                'selected_cpu_ceiling':6}
        process=SimpleNamespace(returncode=0,stdout='/ai.slice/ai-core.slice')
        original_read=Path.read_text
        def current_file(path,*args,**kwargs):
            if str(path).endswith('/memory.current'):
                return str(18*1024**3)
            return original_read(path,*args,**kwargs)
        with patch('runtime.model_gate.verify_parent_budget',return_value=budget):
            with patch('runtime.model_gate.subprocess.run',return_value=process):
                with patch('pathlib.Path.read_text',new=current_file):
                    state=c.handoff_begin('coder','granite','p')
        self.assertEqual(len(d.loaded),3)
        c.handoff_finish('p',ticket=state['ticket'])
        self.assertEqual(d.loaded,{'granite','qwen3'})

    def test_slow_handoff_budget_does_not_block_ready_model(self):
        entered=threading.Event()
        resume=threading.Event()
        issues=[]
        driver=FakeDriver(('coder','qwen3'))
        def slow_budget():
            entered.set()
            if not resume.wait(3):
                raise TimeoutError('budget check blocked')
            return {'selected_memory_ceiling':27,'selected_cpu_ceiling':6}
        c=Coordinator(specs(),driver,handoff_budget_check=slow_budget)
        def begin():
            try:
                c.handoff_begin('coder','granite','project')
            except Exception as error:
                issues.append(error)
        t=threading.Thread(target=begin,daemon=True)
        t.start()
        try:
            self.assertTrue(entered.wait(2))
            with c.lease('qwen3'):
                self.assertEqual(c.active['qwen3'],1)
            self.assertEqual(driver.loaded,{'coder','qwen3'})
        finally:
            resume.set()
            t.join(timeout=3)
        self.assertFalse(t.is_alive())
        self.assertEqual(issues,[])
        self.assertEqual(len(driver.loaded),3)
        c.handoff_finish('project')

    def test_handoff_budget_failure_never_starts_third(self):
        d=FakeDriver(('coder','qwen3'))
        def deny():
            raise AdmissionError(409, 'HANDOFF_MEMORY_CEILING_EXCEEDED')
        c=Coordinator(specs(),d,handoff_budget_check=deny)
        with self.assertRaisesRegex(AdmissionError,'HANDOFF_MEMORY_CEILING_EXCEEDED'):
            c.handoff_begin('coder','granite','project-a')
        self.assertEqual(d.loaded,{'coder','qwen3'})
        self.assertEqual(d.ops,[])
        self.assertIsNone(c.handoff)

    def test_handoff_target_without_inference_still_idle_reclaims(self):
        ticks = [100.0]
        driver = FakeDriver(('coder', 'qwen3'))
        c = Coordinator(specs(), driver, idle_seconds=10,
                        clock=lambda: ticks[0], handoff_budget_check=lambda: {
                            'selected_memory_ceiling': 27,
                            'selected_cpu_ceiling': 6})
        c.preflight()
        transfer = c.handoff_begin('coder', 'ministral', 'consumer-a')
        self.assertEqual(driver.loaded, {'coder', 'qwen3', 'ministral'})
        self.assertEqual(c.used['ministral'], ticks[0])
        c.handoff_finish('consumer-a', completed=True,
                         ticket=transfer['ticket'])
        self.assertEqual(driver.loaded, {'qwen3', 'ministral'})
        ticks[0] += 9
        c.reap()
        self.assertEqual(driver.loaded, {'qwen3', 'ministral'})
        ticks[0] += 2
        c.reap()
        self.assertEqual(driver.loaded, set())

    def test_handoff_uses_temporary_third_and_reclaims_old(self):
        d=FakeDriver(('coder','qwen3'))
        c=Coordinator(specs(),d,handoff_budget_check=lambda: {'selected_memory_ceiling':27,'selected_cpu_ceiling':6})
        state=c.handoff_begin('coder','granite','project-a',ttl=60)
        self.assertEqual(state['owner'],'project-a')
        self.assertEqual(d.loaded,{'coder','qwen3','granite'})
        with c.lease('qwen3'):
            with c.lease('granite'):
                self.assertEqual(len(d.loaded),3)
        c.handoff_finish('project-a')
        self.assertEqual(d.loaded,{'qwen3','granite'})
        self.assertIsNone(c.handoff)

    def test_handoff_abort_and_expiry_reclaim_new_model(self):
        d=FakeDriver(('coder','qwen3'))
        now=[100.0]
        c=Coordinator(specs(),d,clock=lambda:now[0],handoff_budget_check=lambda: {'selected_memory_ceiling':27,'selected_cpu_ceiling':6})
        c.handoff_begin('coder','ministral','project-a',ttl=10)
        with self.assertRaisesRegex(AdmissionError,'HANDOFF_IN_PROGRESS'):
            c.handoff_begin('qwen3','granite','project-b')
        with self.assertRaisesRegex(AdmissionError,'HANDOFF_NOT_OWNED'):
            c.handoff_finish('project-b')
        now[0]=111.0
        self.assertTrue(c.handoff_expire())
        self.assertEqual(d.loaded,{'coder','qwen3'})
        self.assertFalse(c.handoff_expire())

    def test_handoff_lease_protects_busy_old_model(self):
        d=FakeDriver(('coder','qwen3'))
        c=Coordinator(specs(),d,handoff_budget_check=lambda: {'selected_memory_ceiling':27,'selected_cpu_ceiling':6})
        c.handoff_begin('coder','granite','p')
        with c.lease('coder'):
            with self.assertRaisesRegex(AdmissionError,'HANDOFF_MODEL_LEASED'):
                c.handoff_finish('p')
            self.assertEqual(len(d.loaded),3)
        c.handoff_finish('p')
        self.assertEqual(d.loaded,{'qwen3','granite'})

    def test_failed_handoff_stop_preserves_reservation_and_retries(self):
        class StickyStop(FakeDriver):
            fail_stop = True
            def healthy(self, spec):
                return False if spec['service'] == 'granite' else True
            def stop(self, spec):
                if spec['service'] == 'granite' and self.fail_stop:
                    raise RuntimeError('docker stop unavailable')
                super().stop(spec)
        driver=StickyStop(('coder','qwen3'))
        ticks=[0]
        def clock():
            ticks[0]+=1
            return float(ticks[0])
        controller=Coordinator(specs(),driver,clock=clock,start_timeout=1,handoff_budget_check=lambda: {'selected_memory_ceiling':27,'selected_cpu_ceiling':6})
        with self.assertRaisesRegex(AdmissionError,'HANDOFF_ROLLBACK_PENDING'):
            controller.handoff_begin('coder','granite','project-a')
        self.assertEqual(driver.loaded,{'coder','qwen3','granite'})
        self.assertIsNotNone(controller.handoff)
        with self.assertRaisesRegex(AdmissionError,'HANDOFF_IN_PROGRESS'):
            controller.handoff_begin('qwen3','ministral','project-b')
        driver.fail_stop=False
        self.assertTrue(controller.handoff_expire())
        self.assertEqual(driver.loaded,{'coder','qwen3'})
        self.assertIsNone(controller.handoff)

    def test_handoff_expired_busy_lease_keeps_reservation(self):
        d=FakeDriver(('coder','qwen3'))
        now=[100.0]
        c=Coordinator(specs(),d,clock=lambda:now[0],handoff_budget_check=lambda: {'selected_memory_ceiling':27,'selected_cpu_ceiling':6})
        c.handoff_begin('coder','granite','project-a',ttl=2)
        now[0]=103.0
        with c.lease('granite'):
            with self.assertRaisesRegex(AdmissionError,'HANDOFF_MODEL_LEASED'):
                c.handoff_expire()
            self.assertIsNotNone(c.handoff)
        self.assertTrue(c.handoff_expire())
        self.assertEqual(d.loaded,{'coder','qwen3'})

    def test_handoff_denies_more_than_policy_residents(self):
        d=FakeDriver(specs())
        c=Coordinator(specs(),d,handoff_budget_check=lambda: {'selected_memory_ceiling':27,'selected_cpu_ceiling':6})
        with self.assertRaisesRegex(AdmissionError,'HANDOFF_RESIDENCY_NOT_READY'):
            c.handoff_begin('coder','granite','p')
        self.assertEqual(d.ops,[])

    def test_reaper_does_not_relaunch_fixed_models(self):
        driver=FakeDriver(('coder',))
        controller=Coordinator(specs(),driver)
        controller.reap()
        self.assertEqual(driver.loaded,{'coder'})
        self.assertEqual(driver.ops,[])
        with controller.lease('qwen3'):
            self.assertEqual(driver.loaded,{'coder','qwen3'})
        self.assertEqual(driver.ops,[('start','qwen3')])

    def test_idle_release_does_not_autorestore_warm_pair(self):
        d=FakeDriver(('coder','ministral'))
        now=[100.0]
        c=Coordinator(specs(),d,idle_seconds=10,clock=lambda:now[0])
        with c.lease('ministral'):
            now[0]=140.0
            c.reap()
            self.assertIn('ministral',d.loaded)
        now[0]=160.0
        c.reap()
        self.assertEqual(d.loaded,{'coder'})
    def test_failed_cold_start_restores_previous_resident(self):
        d=FakeDriver(('coder','qwen3'))
        d.ready=False
        ticks=[0]
        def clock():
            ticks[0]+=1
            return ticks[0]
        c=Coordinator(specs(),d,start_timeout=1,clock=clock)
        with self.assertRaisesRegex(AdmissionError,'MODEL_START_TIMEOUT'):
            c.acquire('granite')
        self.assertEqual(d.loaded,{'coder','qwen3'})
        self.assertEqual(c.active['granite'],0)
    def test_partial_eviction_failure_restores_previous_residents(self):
        class StopAckFailure(FakeDriver):
            fail_once = True
            def stop(self, spec):
                super().stop(spec)
                if self.fail_once:
                    self.fail_once = False
                    raise OSError('stop acknowledgment lost after process stopped')
        driver=StopAckFailure(('coder','qwen3'))
        controller=Coordinator(specs(),driver)
        with self.assertRaisesRegex(OSError,'acknowledgment lost'):
            controller.acquire('granite')
        self.assertEqual(driver.loaded,{'coder','qwen3'})
        self.assertEqual(controller.active['granite'],0)
        self.assertEqual([op for op in driver.ops if op[0]=='start'],
                         [('start','coder')])
        # Semaphore is released even when the first transition failed.
        with controller.lease('qwen3'):
            self.assertEqual(controller.active['qwen3'],1)

    def test_ready_warm_model_can_serve_during_cold_load(self):
        started=threading.Event()
        ready=threading.Event()
        error=[]
        class SlowColdDriver(FakeDriver):
            def healthy(self, spec):
                # Only the new cold model is waiting; the existing warm
                # qwen3 used by this test must report its own readiness.
                if spec['service'] != 'granite':
                    return True
                started.set()
                return ready.is_set()
        driver=SlowColdDriver(('coder','qwen3'))
        controller=Coordinator(specs(),driver,start_timeout=15)
        def cold():
            try:
                with controller.lease('granite'):
                    pass
            except Exception as exc:
                error.append(exc)
        worker=threading.Thread(target=cold,daemon=True)
        worker.start()
        try:
            self.assertTrue(started.wait(2),'cold startup did not begin')
            before=__import__('time').monotonic()
            with controller.lease('qwen3'):
                self.assertEqual(controller.active['qwen3'],1)
            elapsed=__import__('time').monotonic()-before
            self.assertLess(elapsed,2.0,'warm request blocked on cold readiness')
            snapshot=list(driver.ops)
            controller.reap()
            self.assertEqual(driver.ops,snapshot,'reaper mutated during transition')
        finally:
            ready.set()
            worker.join(timeout=3)
        self.assertFalse(worker.is_alive(),'cold transition did not finish')
        self.assertEqual(error,[])
        self.assertEqual(controller.transitioning,set())

    def test_second_cold_load_rejected_while_first_is_pending(self):
        started=threading.Event()
        ready=threading.Event()
        class SlowColdDriver(FakeDriver):
            def healthy(self, spec):
                started.set()
                return ready.is_set()
        driver=SlowColdDriver(('coder','qwen3'))
        controller=Coordinator(specs(),driver,start_timeout=15)
        worker=threading.Thread(target=lambda: controller.acquire('granite'),
                                daemon=True)
        worker.start()
        try:
            self.assertTrue(started.wait(2))
            with self.assertRaisesRegex(AdmissionError,'MODEL_TRANSITION_BUSY'):
                controller.acquire('ministral')
            self.assertEqual(len(driver.loaded),2)
        finally:
            ready.set()
            worker.join(timeout=3)
            if controller.active['granite']:
                controller.release('granite')
        self.assertEqual(controller.transitioning,set())

    def test_multiple_model_switches_respect_two_resident_limit(self):
        d=FakeDriver(('coder','qwen3'))
        c=Coordinator(specs(),d)
        for model in ('ministral','granite','qwen3','coder'):
            with c.lease(model):
                self.assertLessEqual(len(d.loaded),2)


    def test_unhealthy_running_backend_cannot_acquire_or_restart(self):
        driver = FakeDriver(('coder', 'qwen3'))
        driver.ready = False
        coordinator = Coordinator(specs(), driver)
        with patch.object(coordinator, '_persist_leases', wraps=coordinator._persist_leases) as persist:
            with self.assertRaisesRegex(AdmissionError, 'BACKEND_HEALTH_UNVERIFIED'):
                coordinator.acquire('coder')
            persist.assert_not_called()
        self.assertEqual(coordinator.active['coder'], 0)
        self.assertFalse(coordinator.orphaned)
        self.assertFalse(coordinator.transitioning)
        self.assertEqual(driver.ops, [])
        driver.ready = True
        with coordinator.lease('coder'):
            self.assertEqual(coordinator.active['coder'], 1)
        self.assertEqual(coordinator.active['coder'], 0)

    def test_same_model_rejects_parallel_inference(self):
        d=FakeDriver(('coder','qwen3'))
        c=Coordinator(specs(),d)
        with c.lease('coder'):
            with self.assertRaisesRegex(AdmissionError,'MODEL_CONCURRENCY_LIMIT'):
                c.acquire('coder')
            with c.lease('qwen3'):
                self.assertEqual(c.active['qwen3'],1)
        self.assertEqual(c.active['coder'],0)


class ExistingContainerTests(unittest.TestCase):
    def setUp(self):
        self.spec=specs()['coder']
        self.record={
            'Name':'/ai-coder','State':{'Running':False},
            'Config':{'Cmd':['-m','/models/coder.gguf','--cache-ram','4096'],
                      'Labels':{'com.docker.compose.project':'ai-core',
                                'com.docker.compose.service':'coder'}},
            'HostConfig':{'RestartPolicy':{'Name':'no'},'CgroupParent':'ai-core.slice',
                          'Memory':9216000000,'NanoCpus':3000000000,
                          'PortBindings':{'8080/tcp':[{'HostIp':'127.0.0.1',
                                                      'HostPort':'20003'}]}}
        }
        self.driver=ExistingContainerDriver(ROOT/'compose.runtime.yml')
    def test_warm_inspect_health_status_is_admission_only_and_single_read(self):
        self.record['State']['Running'] = True
        for status, code in [('unhealthy', 'BACKEND_UNHEALTHY'), ('starting', 'BACKEND_HEALTH_STARTING'), ('unknown', 'BACKEND_HEALTH_UNVERIFIED')]:
            with self.subTest(status=status):
                self.record['State']['Health'] = {'Status':status}
                coordinator = Coordinator({'coder': self.spec}, self.driver, max_loaded=1, max_active=1)
                with patch.object(self.driver, '_run', return_value=json.dumps([self.record])) as inspect, patch.object(self.driver, 'healthy') as health:
                    with self.assertRaisesRegex(AdmissionError, code):
                        coordinator.acquire('coder')
                    inspect.assert_called_once_with('inspect','ai-coder')
                    health.assert_not_called()
                self.assertEqual(coordinator.active['coder'],0)
                with patch.object(self.driver, '_run', return_value=json.dumps([self.record])):
                    self.assertTrue(self.driver.running(self.spec))
        self.record['State']['Health'] = {'Status':'healthy'}
        coordinator = Coordinator({'coder': self.spec}, self.driver, max_loaded=1,max_active=1)
        with patch.object(self.driver,'_run',return_value=json.dumps([self.record])) as inspect, patch.object(self.driver,'healthy') as health:
            with coordinator.lease('coder'):
                self.assertEqual(coordinator.active['coder'], 1)
            inspect.assert_called_once_with('inspect','ai-coder')
            health.assert_not_called()

    def test_legacy_missing_docker_health_uses_existing_private_health_check(self):
        self.record['State']['Running'] = True
        coordinator = Coordinator({'coder':self.spec},self.driver,max_loaded=1,max_active=1)
        with patch.object(self.driver,'_run',return_value=json.dumps([self.record])) as inspect, patch.object(self.driver,'healthy',return_value=False) as health:
            with self.assertRaisesRegex(AdmissionError,'BACKEND_HEALTH_UNVERIFIED'):
                coordinator.acquire('coder')
            inspect.assert_called_once_with('inspect','ai-coder')
            health.assert_called_once_with(self.spec)
        self.assertEqual(coordinator.active['coder'],0)

    def test_shared_personal_missing_health_is_not_cold_start_or_legacy_fallback(self):
        self.record['State']['Running'] = True
        shared = {**self.spec, 'parent_cpu_shared':True, 'shared_parent_profile':'historical-pr12-6c-v1'}
        self.record['HostConfig'].update(CpusetCpus='0-5', MemorySwap=self.spec['memory_limit_bytes'])
        with patch.object(self.driver,'_run',return_value=json.dumps([self.record])) as inspect, patch.object(self.driver,'healthy') as health:
            with self.assertRaisesRegex(AdmissionError,'BACKEND_HEALTH_UNVERIFIED'):
                self.driver.running_for_admission(shared)
            inspect.assert_called_once_with('inspect','ai-coder')
            health.assert_not_called()
        self.record['State']['Running'] = False
        with patch.object(self.driver,'_run',return_value=json.dumps([self.record])) as inspect, patch.object(self.driver,'healthy') as health:
            self.assertFalse(self.driver.running_for_admission(shared))
            inspect.assert_called_once_with('inspect','ai-coder')
            health.assert_not_called()

    def test_two_model_policy_never_hides_a_running_retired_backend(self):
        active={"coder":{},"qwen35":{}}
        with patch.object(self.driver,"_run",return_value="ai-coder\nai-qwen35") as inventory:
            self.driver.assert_retired_backends_stopped(active)
            inventory.assert_called_once_with("ps","--filter","label=com.docker.compose.project=ai-core",
                                               "--format","{{.Names}}")
        with patch.object(self.driver,"_run",return_value="ai-coder\nai-granite"):
            with self.assertRaisesRegex(AdmissionError,"RETIRED_BACKEND_STILL_RUNNING"):
                self.driver.assert_retired_backends_stopped(active)
        with patch.object(self.driver,"_run") as inventory:
            self.driver.assert_retired_backends_stopped({"research":{}})
            inventory.assert_not_called()

    def test_existing_container_start_never_recreates(self):
        calls=[]
        def run(args,**kwargs):
            calls.append(args)
            if args[1]=='inspect':
                return SimpleNamespace(returncode=0,stdout=json.dumps([self.record]))
            if args[1]=='start':
                self.record['State']['Running']=True
            if args[1]=='stop':
                self.record['State']['Running']=False
            return SimpleNamespace(returncode=0,stdout='')
        with patch('runtime.model_gate.subprocess.run',side_effect=run), \
                patch.object(self.driver, '_backend_slots_idle', return_value=True):
            self.driver.start(self.spec)
            self.assertTrue(self.driver.running(self.spec))
            self.driver.stop(self.spec)
        self.assertEqual([args[1] for args in calls if args[1] in ('start','stop')],
                         ['start','stop'])
        self.assertTrue(all('compose' not in args for args in calls))
    def test_busy_direct_backend_cannot_be_evicted_without_a_coordinator_lease(self):
        self.record['State']['Running'] = True
        commands = []
        def docker(args, **kwargs):
            commands.append(args)
            if args[1] == 'inspect':
                return SimpleNamespace(returncode=0, stdout=json.dumps([self.record]))
            if args[1] == 'stop':
                self.record['State']['Running'] = False
            return SimpleNamespace(returncode=0, stdout='')
        def response(processing, status=200):
            body = json.dumps([{'is_processing': processing}]).encode('utf-8')
            return SimpleNamespace(status=status, read=lambda size: body, getheader=lambda *args: None, headers=SimpleNamespace(get_all=lambda key, default=None: default))
        with patch('runtime.model_gate.subprocess.run', side_effect=docker), \
                patch('runtime.model_gate.http.client.HTTPConnection') as conn:
            conn.return_value.getresponse.return_value = response(True)
            with self.assertRaisesRegex(AdmissionError, 'BACKEND_SLOTS_BUSY_OR_UNVERIFIED'):
                self.driver.stop(self.spec)
            self.assertFalse(any(cmd[1] == 'stop' for cmd in commands))
            self.assertTrue(self.record['State']['Running'])
            conn.return_value.getresponse.return_value = response(False)
            self.driver.stop(self.spec)
            self.assertFalse(self.record['State']['Running'])
            self.assertEqual(len([cmd for cmd in commands if cmd[1] == 'stop']), 1)

    def test_missing_or_invalid_slots_never_authorizes_docker_stop(self):
        self.record['State']['Running'] = True
        commands = []
        def docker(args, **kwargs):
            commands.append(args)
            return SimpleNamespace(returncode=0, stdout=json.dumps([self.record]))
        with patch('runtime.model_gate.subprocess.run', side_effect=docker), \
                patch('runtime.model_gate.http.client.HTTPConnection') as conn:
            for bad in (
                    SimpleNamespace(status=404, read=lambda size: b'', getheader=lambda *args: None, headers=SimpleNamespace(get_all=lambda key, default=None: default)),
                    SimpleNamespace(status=200, read=lambda size: b'[]', getheader=lambda *args: None, headers=SimpleNamespace(get_all=lambda key, default=None: default)),
                    SimpleNamespace(status=200, read=lambda size: b'[{}]', getheader=lambda *args: None, headers=SimpleNamespace(get_all=lambda key, default=None: default)),
                    SimpleNamespace(status=200, read=lambda size: b'invalid-json', getheader=lambda *args: None, headers=SimpleNamespace(get_all=lambda key, default=None: default))):
                conn.return_value.getresponse.return_value = bad
                with self.assertRaisesRegex(AdmissionError, 'BACKEND_SLOTS_BUSY_OR_UNVERIFIED'):
                    self.driver.stop(self.spec)
            self.assertFalse(any(cmd[1] == 'stop' for cmd in commands))

    def test_wrong_parent_or_limits_fail_closed(self):
        def run(args,**kwargs):
            return SimpleNamespace(returncode=0,stdout=json.dumps([self.record]))
        with patch('runtime.model_gate.subprocess.run',side_effect=run):
            for field,broken in [('CgroupParent',''),('Memory',0),
                                 ('NanoCpus',0)]:
                original=self.record['HostConfig'][field]
                self.record['HostConfig'][field]=broken
                try:
                    with self.assertRaises(AdmissionError):
                        self.driver.start(self.spec)
                finally:
                    self.record['HostConfig'][field]=original
    def test_autorestart_backend_is_rejected(self):
        def run(args,**kwargs):
            return SimpleNamespace(returncode=0,stdout=json.dumps([self.record]))
        with patch('runtime.model_gate.subprocess.run',side_effect=run):
            self.record['HostConfig']['RestartPolicy']['Name']='unless-stopped'
            with self.assertRaisesRegex(AdmissionError,'BACKEND_RESTART_POLICY_NOT_MANAGED'):
                self.driver.running(self.spec)
            self.record['HostConfig']['RestartPolicy']['Name']='no'
            self.assertFalse(self.driver.running(self.spec))

    def test_container_identity_and_loopback_protected(self):
        def run(args,**kwargs):
            return SimpleNamespace(returncode=0,stdout=json.dumps([self.record]))
        with patch('runtime.model_gate.subprocess.run',side_effect=run):
            self.record['HostConfig']['PortBindings']['8080/tcp'][0]['HostIp']='0.0.0.0'
            with self.assertRaisesRegex(AdmissionError,'LOOPBACK_PORT'):
                self.driver.running(self.spec)
            self.record['HostConfig']['PortBindings']['8080/tcp'][0]['HostIp']='127.0.0.1'
            self.record['Config']['Labels']['com.docker.compose.service']='other'
            with self.assertRaisesRegex(AdmissionError,'COMPOSE_OWNER'):
                self.driver.running(self.spec)


class GateHttpTests(unittest.TestCase):

    def setUp(self):
        self.driver=FakeDriver(('coder',))
        self.coord=Coordinator(specs(),self.driver)
        observed = []
        self.backend_requests = observed
        class Backend(BaseHTTPRequestHandler):
            def log_message(self,*args):
                pass
            def do_GET(self):
                self.send_response(200)
                self.end_headers()
                self.wfile.write(json.dumps({'default_generation_settings':{'n_ctx':8192},'total_slots':1}).encode() if self.path=='/props' else b'{}')
            def do_POST(self):
                data=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                observed.append((self.path, data))
                if self.path == '/v1/chat/completions/input_tokens':
                    content=data['messages'][0]['content']
                    if content=='native-failure':
                        self.send_response(503)
                        self.end_headers()
                        return
                    if content=='native-count':
                        self.send_response(200)
                        self.send_header('Content-Type','application/json')
                        self.end_headers()
                        self.wfile.write(b'{"object":"response.input_tokens","input_tokens":3000}')
                        return
                    if content=='native-malformed':
                        self.send_response(200)
                        self.send_header('Content-Type','application/json')
                        self.end_headers()
                        self.wfile.write(b'{invalid PRIVATE_BACKEND_DETAIL')
                        return
                    if content=='native-invalid':
                        self.send_response(200)
                        self.end_headers()
                        self.wfile.write(b'{"input_tokens":true}')
                        return
                    self.send_response(404)
                    self.end_headers()
                    return
                if self.path == '/apply-template':
                    output=json.dumps({'prompt': data['messages'][0]['content']}).encode()
                    self.send_response(200)
                    self.send_header('Content-Type','application/json')
                    self.end_headers()
                    self.wfile.write(output)
                    return
                if self.path == '/tokenize':
                    count=8000 if data['content']=='too-long' else 2000
                    output=json.dumps({'tokens':[1]*count}).encode()
                    self.send_response(200)
                    self.send_header('Content-Type','application/json')
                    self.end_headers()
                    self.wfile.write(output)
                    return
                if data.get('stream') is True:
                    output=(b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\n'
                            b'data: [DONE]\n\n')
                    if data.get('messages', [{}])[0].get('content') == 'false-done':
                        output=(b'data: {"choices":[{"delta":{"content":"[DONE]"}}]}\n\n')
                    if data.get('messages', [{}])[0].get('content') == 'after-done':
                        output += b'data: {"choices":[{"delta":{"content":"late"}}]}\n\n'
                    self.send_response(200)
                    self.send_header('Content-Type','text/event-stream')
                    self.send_header('Content-Length',str(len(output)))
                    self.end_headers()
                    self.wfile.write(output)
                    return
                output=json.dumps({'choices':[{'message':{'content':data['model']}}],
                    'usage':{'prompt_tokens':2000,'completion_tokens':20},
                    'received_max_tokens':data.get('max_tokens')}).encode()
                if data.get('messages', [{}])[0].get('content') == 'invalid-json':
                    output=b'{invalid json'
                if data.get('messages', [{}])[0].get('content') == 'empty-choices':
                    output=b'{"choices":[]}'
                status = 200
                if data.get('messages', [{}])[0].get('content') == 'backend-rejection':
                    status = 400
                    output = json.dumps({'error': {'code': 400, 'type': 'invalid_request_error',
                                                   'message': 'PRIVATE_BACKEND_DETAIL'}}).encode()
                self.send_response(status)
                self.send_header('Content-Type','application/json')
                if data.get('messages', [{}])[0].get('content') == 'invalid-length':
                    self.send_header('Content-Length','not-a-number')
                else:
                    self.send_header('Content-Length',str(len(output)))
                self.end_headers()
                self.wfile.write(output)
        self.backend=ThreadingHTTPServer(('127.0.0.1',0),Backend)
        self.coord.specs['coder']['backend_port']=self.backend.server_address[1]
        self.gate=ThreadingHTTPServer(('127.0.0.1',0),
                          make_handler(self.coord,'coder','EXISTING_TEST_KEY_12345'))
        self.threads=[threading.Thread(target=x.serve_forever,daemon=True)
                      for x in (self.backend,self.gate)]
        for thread in self.threads:
            thread.start()
        self.base='http://127.0.0.1:'+str(self.gate.server_address[1])
    def tearDown(self):
        for server in (self.gate,self.backend):
            server.shutdown()
            server.server_close()
        for thread in self.threads:
            thread.join(timeout=1)
    def req(self,path,body=None,auth=True):
        headers={'Content-Type':'application/json'}
        if auth: headers['Authorization']='Bearer EXISTING_TEST_KEY_12345'
        r=request.Request(self.base+path,headers=headers,
                          method='POST' if body is not None else 'GET',
                          data=json.dumps(body).encode() if body is not None else None)
        try:
            with request.urlopen(r,timeout=3) as resp:
                return resp.status,json.load(resp)
        except error.HTTPError as exc:
            return exc.code,json.loads(exc.read())
    def test_unhealthy_running_backend_http_rejects_before_generation(self):
        self.driver.ready = False
        status, response = self.req('/v1/chat/completions', {'model':'/models/coder.gguf','messages':[{'role':'user','content':'fixture'}],'max_tokens':64})
        self.assertEqual(status,503)
        self.assertEqual(response['error']['code'],'BACKEND_HEALTH_UNVERIFIED')
        self.assertEqual(self.backend_requests,[])
        self.assertEqual(self.coord.active['coder'],0)
        self.assertEqual(self.driver.ops,[])

    def test_nonstream_receipt_waits_for_existing_lease_release(self):
        # The old handler flushed the body while the Lease was still held.
        # Block release deterministically rather than relying on a flaky race.
        entered, allow, received = threading.Event(), threading.Event(), threading.Event()
        result = []
        original = self.coord.release
        def blocked_release(model):
            entered.set()
            if not allow.wait(3):
                raise RuntimeError("TEST_RELEASE_TIMEOUT")
            return original(model)
        def run():
            try:
                result.append(self.req('/v1/chat/completions',
                    {'model':'/models/coder.gguf','messages':[{'role':'user','content':'fixture'}],
                     'max_tokens':64,'stream':False}))
            finally:
                received.set()
        with patch.object(self.coord,'release',side_effect=blocked_release):
            worker=threading.Thread(target=run,daemon=True)
            worker.start()
            try:
                self.assertTrue(entered.wait(2))
                self.assertEqual(self.coord.active['coder'],1)
                self.assertFalse(received.wait(0.15), "HTTP response arrived before lease release")
            finally:
                allow.set()
                worker.join(3)
            self.assertFalse(worker.is_alive())
        self.assertEqual(result[0][0],200)
        self.assertEqual(self.coord.active['coder'],0)
        # Zero-wait sequential client can now immediately use the same model.
        status,_=self.req('/v1/chat/completions',
            {'model':'/models/coder.gguf','messages':[{'role':'user','content':'fixture'}],
             'max_tokens':64,'stream':False})
        self.assertEqual(status,200)

    def test_nonstream_release_error_cannot_emit_success(self):
        original=self.coord.release
        def failed_release(model):
            original(model)
            raise OSError("fixture lease persistence failure")
        body={'model':'/models/coder.gguf','messages':[{'role':'user','content':'fixture'}],
              'max_tokens':64,'stream':False}
        with patch.object(self.coord,'release',side_effect=failed_release):
            status,value=self.req('/v1/chat/completions',body)
        self.assertEqual(status,503)
        self.assertEqual(value,{'error':{'code':'UPSTREAM_UNAVAILABLE'}})
        self.assertEqual(self.coord.active['coder'],0)
        self.assertEqual(self.req('/v1/chat/completions',body)[0],200)

    def test_sse_done_waits_for_existing_lease_release(self):
        entered, allow, saw_chunk, saw_done = [threading.Event() for _ in range(4)]
        original = self.coord.release
        def blocked_release(model):
            entered.set()
            if not allow.wait(3):
                raise RuntimeError("TEST_RELEASE_TIMEOUT")
            return original(model)
        req=request.Request(self.base+'/v1/chat/completions',
            method='POST',data=json.dumps({'model':'/models/coder.gguf','stream':True,
                'messages':[{'role':'user','content':'ping'}]}).encode(),
            headers={'Authorization':'Bearer EXISTING_TEST_KEY_12345','Content-Type':'application/json'})
        status=[]
        def read():
            with request.urlopen(req,timeout=3) as resp:
                status.append(resp.status)
                while line:=resp.readline():
                    if b'"content":"ok"' in line:
                        saw_chunk.set()
                    if line.strip()==b'data: [DONE]':
                        saw_done.set()
        with patch.object(self.coord,'release',side_effect=blocked_release):
            worker=threading.Thread(target=read,daemon=True)
            worker.start()
            try:
                self.assertTrue(entered.wait(2))
                self.assertTrue(saw_chunk.wait(1), "normal data did not stream under lease")
                self.assertEqual(self.coord.active['coder'],1)
                self.assertFalse(saw_done.wait(0.15), "SSE [DONE] arrived before lease release")
            finally:
                allow.set()
                worker.join(3)
        self.assertFalse(worker.is_alive())
        self.assertTrue(saw_done.is_set())
        self.assertEqual(status,[200])
        self.assertEqual(self.coord.active['coder'],0)

    def test_sse_release_failure_never_emits_done(self):
        original=self.coord.release
        def failed_release(model):
            original(model)
            raise OSError("fixture lease persistence failure")
        req=request.Request(self.base+'/v1/chat/completions',
            method='POST',data=json.dumps({'model':'/models/coder.gguf','stream':True,
                'messages':[{'role':'user','content':'ping'}]}).encode(),
            headers={'Authorization':'Bearer EXISTING_TEST_KEY_12345','Content-Type':'application/json'})
        with patch.object(self.coord,'release',side_effect=failed_release):
            with request.urlopen(req,timeout=3) as resp:
                raw=resp.read()
        self.assertIn(b'"content":"ok"',raw)
        self.assertNotIn(b'data: [DONE]',raw)
        self.assertNotIn(b'HTTP/1.0 503',raw)
        self.assertEqual(self.coord.active['coder'],0)

    def test_student_practice_budget_uses_local_template_and_token_count(self):
        def run(content, client):
            body={'model':'/models/coder.gguf','messages':[{'role':'user','content':content}],
                  'max_tokens':8192,'stream':False}
            req=request.Request(self.base+'/v1/chat/completions',
                data=json.dumps(body).encode(),headers={'Content-Type':'application/json',
                'Authorization':'Bearer EXISTING_TEST_KEY_12345','X-AI-Core-Client':client})
            try:
                with request.urlopen(req,timeout=3) as response:
                    return response.status,json.load(response)
            except error.HTTPError as exc:
                return exc.code,json.load(exc)
        status,data=run('fixture','student-practice')
        self.assertEqual(status,200)
        self.assertEqual(data['received_max_tokens'],6160)
        status,data=run('too-long','student-practice')
        self.assertEqual(status,422)
        self.assertEqual(data['error']['code'],'STUDENT_PRACTICE_CONTEXT_INSUFFICIENT')
        status,data=run('fixture','default')
        self.assertEqual(status,200)
        self.assertEqual(data['received_max_tokens'],8192)
        status,data=run('fixture','debug-ai')
        self.assertEqual(status,200)
        self.assertEqual(data['received_max_tokens'],6160)
        status,data=run('too-long','debug-ai')
        self.assertEqual(status,422)
        self.assertEqual(data['error']['code'],'LOCAL_CHAT_CONTEXT_INSUFFICIENT')
        self.assertEqual(data['token_budget'], {'context_tokens':8192, 'input_tokens':8000,
                                               'requested_max_tokens':8192, 'effective_max_tokens':0})
        body={'model':'/models/coder.gguf','messages':[{'role':'user','content':'fixture'}],
              'max_tokens':64,'stream':False}
        req=request.Request(self.base+'/v1/chat/completions',data=json.dumps(body).encode(),
            headers={'Content-Type':'application/json','Authorization':'Bearer EXISTING_TEST_KEY_12345',
                     'X-AI-Core-Client':'debug-ai'})
        with request.urlopen(req,timeout=3) as response:
            self.assertEqual(json.loads(response.headers['X-AI-Core-Local-Token-Budget']),
                             {'context_tokens':8192,'effective_max_tokens':64})
            self.assertEqual(json.load(response)['received_max_tokens'],64)

    def test_native_chat_count_and_stream_share_exact_budget(self):
        def run(content, stream=False):
            body={'model':'/models/coder.gguf','messages':[{'role':'user','content':content}],
                  'max_tokens':8192,'stream':stream}
            req=request.Request(self.base+'/v1/chat/completions',data=json.dumps(body).encode(),
                headers={'Content-Type':'application/json','Authorization':'Bearer EXISTING_TEST_KEY_12345',
                         'X-AI-Core-Client':'debug-ai'})
            return request.urlopen(req,timeout=3)
        with run('native-count') as response:
            self.assertEqual(json.load(response)['received_max_tokens'],5160)
        with run('native-count',True) as response:
            self.assertEqual(json.loads(response.headers['X-AI-Core-Local-Token-Budget']),
                             {'context_tokens':8192,'effective_max_tokens':5160})
            self.assertIn(b'[DONE]',response.read())
        for content,code in [('native-failure','LOCAL_CHAT_TOKEN_BUDGET_UNAVAILABLE'),
                             ('native-invalid','LOCAL_CHAT_TOKEN_COUNT_INVALID')]:
            with self.assertRaises(error.HTTPError) as raised:
                run(content)
            self.assertEqual(raised.exception.code,503)
            self.assertEqual(json.load(raised.exception)['error']['code'],code)
        body={'model':'/models/coder.gguf','messages':[{'role':'user','content':'native-failure'}],
              'max_tokens':64,'stream':False}
        req=request.Request(self.base+'/v1/chat/completions/input_tokens',data=json.dumps(body).encode(),
            headers={'Content-Type':'application/json','Authorization':'Bearer EXISTING_TEST_KEY_12345',
                     'X-AI-Core-Client':'mimo-harness','X-AI-Core-Correlation-ID':'corr-native-503'})
        with self.assertRaises(error.HTTPError) as raised:
            request.urlopen(req,timeout=3)
        failure=json.load(raised.exception)['failure']
        self.assertEqual(failure, {'stage':'token_preflight','operation':'/v1/chat/completions/input_tokens',
                                   'upstream_status':503,'failure_kind':'backend_http',
                                   'correlation_id':'corr-native-503'})
        with self.assertRaises(error.HTTPError) as raised:
            run('too-long',True)
        self.assertEqual(raised.exception.code,422)
        self.assertEqual(json.load(raised.exception)['error']['code'],'LOCAL_CHAT_CONTEXT_INSUFFICIENT')

    def test_mimo_harness_preflight_reuses_native_budget_without_generation(self):
        body = {'model':'/models/coder.gguf','messages':[{'role':'user','content':'native-count'}],
                'max_tokens':512,'stream':False}
        req = request.Request(self.base+'/v1/chat/completions/input_tokens',
            data=json.dumps(body).encode(), headers={'Content-Type':'application/json',
            'Authorization':'Bearer EXISTING_TEST_KEY_12345', 'X-AI-Core-Client':'mimo-harness'})
        with request.urlopen(req, timeout=3) as response:
            data=json.load(response)
        self.assertEqual(data, {'object':'chat.completion.input_tokens','model':'/models/coder.gguf',
            'context_tokens':8192,'input_tokens':3000,'output_tokens_available':5160,
            'requested_max_tokens':512,'effective_max_tokens':512,'margin_tokens':32})
        self.assertEqual(self.coord.active['coder'],0)
        status, data = self.req('/v1/chat/completions/input_tokens', body)
        self.assertEqual(status,403)
        self.assertEqual(data['error']['code'],'MIMO_HARNESS_CLIENT_REQUIRED')

    def test_mimo_preflight_rejects_invalid_requests_without_dispatch(self):
        base = {'model':'/models/coder.gguf', 'messages':[{'role':'user','content':'native-count'}],
                'max_tokens':512,'stream':False}
        cases = [
            (dict(base, model='/models/not-coder.gguf'), {}, 422, 'WRONG_MODEL_FOR_ENDPOINT'),
            (dict(base, stream=True), {}, 422, 'MIMO_HARNESS_PREFLIGHT_INVALID'),
            (base, {'X-AI-Core-Wait-Ms':'30001'}, 422, 'INVALID_WAIT_DEADLINE'),
            (None, {}, 413, 'INVALID_REQUEST_SIZE'),
            (base, {'X-AI-Core-Client':'debug-ai'}, 403, 'MIMO_HARNESS_CLIENT_REQUIRED'),
            (base, {'X-AI-Core-Client':'untrusted-tool'}, 403, 'MIMO_HARNESS_CLIENT_REQUIRED'),
            (base, {'Authorization':'Bearer wrong'}, 401, 'UNAUTHORIZED'),
        ]
        for payload, overrides, status, code in cases:
            with self.subTest(code=code, overrides=overrides):
                headers = {'Content-Type':'application/json','Authorization':'Bearer EXISTING_TEST_KEY_12345',
                           'X-AI-Core-Client':'mimo-harness', **overrides}
                req = request.Request(self.base+'/v1/chat/completions/input_tokens',
                    data=json.dumps(payload).encode() if payload is not None else b'', headers=headers)
                with self.assertRaises(error.HTTPError) as raised:
                    request.urlopen(req, timeout=3)
                self.assertEqual(raised.exception.code,status)
                self.assertEqual(json.load(raised.exception)['error']['code'],code)
                self.assertEqual(self.coord.active['coder'],0)
        self.assertEqual(self.backend_requests,[])

    def test_mimo_preflight_native_invalid_json_is_fail_closed(self):
        body = {'model':'/models/coder.gguf','messages':[{'role':'user','content':'native-malformed'}],
                'max_tokens':512,'stream':False}
        req = request.Request(self.base+'/v1/chat/completions/input_tokens', data=json.dumps(body).encode(),
            headers={'Content-Type':'application/json','Authorization':'Bearer EXISTING_TEST_KEY_12345',
                     'X-AI-Core-Client':'mimo-harness'})
        with self.assertRaises(error.HTTPError) as raised:
            request.urlopen(req,timeout=3)
        self.assertEqual(raised.exception.code,503)
        result=json.load(raised.exception)
        self.assertEqual(result['error']['code'],'LOCAL_CHAT_TOKEN_BUDGET_INVALID')
        self.assertEqual(result['failure']['failure_kind'],'invalid_response')
        self.assertNotIn('PRIVATE_BACKEND_DETAIL',json.dumps(result))
        self.assertEqual(self.coord.active['coder'],0)
        self.assertEqual([path for path,_ in self.backend_requests],['/v1/chat/completions/input_tokens'])

    def test_mimo_preflight_normalizes_model_and_preserves_exact_native_options(self):
        body = {'model':'coder//models/coder.gguf','messages':[{'role':'user','content':'native-count'}],
                'max_tokens':512,'stream':False,'chat_template_kwargs':{'enable_thinking':True},
                'tools':[{'type':'function','function':{'name':'read','parameters':{'type':'object'}}}],
                'response_format':{'type':'json_object'},'reasoning_budget_tokens':128}
        req = request.Request(self.base+'/v1/chat/completions/input_tokens', data=json.dumps(body).encode(),
            headers={'Content-Type':'application/json','Authorization':'Bearer EXISTING_TEST_KEY_12345',
                     'X-AI-Core-Client':'mimo-harness'})
        with request.urlopen(req,timeout=3) as response:
            result=json.load(response)
        self.assertEqual(result['model'],'/models/coder.gguf')
        self.assertEqual(result['input_tokens'],3000)
        self.assertEqual(self.backend_requests,[('/v1/chat/completions/input_tokens',
                                                  dict(body,model='/models/coder.gguf'))])
        self.assertEqual(self.coord.active['coder'],0)

    def test_local_dq_backend_rejection_preserves_status_and_redacts_body(self):
        body = {'model':'/models/coder.gguf','messages':[{'role':'user','content':'backend-rejection'}],
                'max_tokens':64,'stream':False}
        for client in ('debug-ai', 'default'):
            req = request.Request(self.base+'/v1/chat/completions',data=json.dumps(body).encode(),
                headers={'Content-Type':'application/json','Authorization':'Bearer EXISTING_TEST_KEY_12345',
                         'X-AI-Core-Client':client})
            with self.assertRaises(error.HTTPError) as raised:
                request.urlopen(req,timeout=3)
            self.assertEqual(raised.exception.code,400)
            result = json.load(raised.exception)
            if client == 'debug-ai':
                self.assertEqual(result,{'error':{'code':'LOCAL_CHAT_UPSTREAM_REJECTED'},
                                         'token_budget':{'context_tokens':8192,'input_tokens':2000,
                                                         'requested_max_tokens':64,'effective_max_tokens':64}})
            else:
                self.assertEqual(result['error']['message'],'PRIVATE_BACKEND_DETAIL')
            self.assertEqual(self.coord.active['coder'],0)

    def test_unauthorized(self):
        status,_=self.req('/v1/models',auth=False)
        self.assertEqual(status,401)
    def test_model_id_available_before_loading(self):
        status,data=self.req('/v1/models')
        self.assertEqual(status,200)
        self.assertEqual(data['data'][0]['id'],'/models/coder.gguf')
    def test_authenticated_shared_resource_status_uses_physical_cgroup(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for key,value in {'memory.current':'12345','memory.high':'23456',
                              'memory.max':'34567','memory.swap.current':'0',
                              'cpu.max':'600000 100000',
                              'cpu.stat':'usage_usec 321\nnr_throttled 7\n',
                              'memory.events':'oom 0\noom_kill 0\n',
                              'cpu.pressure':'some avg10=0.12 avg60=0.20 avg300=0.10 total=900',
                              'memory.pressure':'some avg10=0.00 avg60=0.00 avg300=0.00 total=14'}.items():
                (root/key).write_text(value)
            with patch('runtime.model_gate.parent_cgroup_folder',return_value=root):
                status,data=self.req('/internal/resources/status')
            self.assertEqual(status,200)
            self.assertEqual(data['memory']['memory.current'],'12345')
            self.assertEqual(data['cpu_max'],'600000 100000')
            self.assertEqual(data['cpu_stat']['nr_throttled'],7)
            self.assertEqual(data['memory_events']['oom_kill'],0)
            self.assertIn('avg10=0.12',data['pressure']['cpu'])
            self.assertIn('total=14',data['pressure']['memory'])
            self.assertEqual(data['queued'],0)
            self.assertEqual(data['active']['coder'],0)
            (root/'memory.current').unlink()
            with patch('runtime.model_gate.parent_cgroup_folder',return_value=root):
                status,data=self.req('/internal/resources/status')
            self.assertEqual(status,503)
            self.assertEqual(data['error']['code'],'RESOURCE_READBACK_UNAVAILABLE')
        status,_=self.req('/internal/resources/status',auth=False)
        self.assertEqual(status,401)

    def test_metrics_status_counts_real_http_and_never_exposes_prompts(self):
        status, empty = self.req('/internal/metrics/status')
        self.assertEqual(status, 200)
        self.assertEqual(empty['window_completed'], 0)
        status, _ = self.req('/internal/metrics/status', auth=False)
        self.assertEqual(status, 401)
        prompt = 'PRIVATE_PROMPT_MUST_NOT_BE_IN_METRICS'
        status, _ = self.req('/v1/chat/completions', {
            'model': '/models/coder.gguf', 'messages': [{'role': 'user', 'content': prompt}]})
        self.assertEqual(status, 200)
        status, _ = self.req('/v1/chat/completions', {
            'model': '/models/coder.gguf',
            'messages': [{'role': 'user', 'content': 'invalid-json'}]})
        self.assertEqual(status, 502)
        status, data = self.req('/internal/metrics/status')
        self.assertEqual(status, 200)
        result = data['model_metrics']['coder']
        self.assertEqual((result['completed'], result['success'], result['failed']),
                         (2, 1, 1))
        self.assertIsNotNone(result['latency_ms_p50'])
        self.assertNotIn(prompt, json.dumps(data))
        self.assertNotIn('messages', json.dumps(data))

    def test_metrics_survive_gate_restart_without_payload_or_secrets(self):
        with tempfile.TemporaryDirectory() as work:
            self.coord.configure_metrics(work)
            self.coord.record_inference('coder', 2500, True,
                                        first_token_ms=800, output_tokens=20)
            self.coord.record_inference('granite', 3100, False)
            filepath = Path(work) / 'inference-metrics-v1.json'
            text = filepath.read_text()
            self.assertNotIn('messages', text)
            self.assertNotIn('Bearer', text)
            self.assertNotIn('PRIVATE_PROMPT', text)
            replacement = Coordinator(specs(), FakeDriver(), max_loaded=2,
                                      max_active=2)
            replacement.configure_metrics(work)
            metrics = replacement.metrics_snapshot()
            self.assertEqual(metrics['window_completed'], 2)
            self.assertEqual(metrics['persistence'], 'READY')
            self.assertEqual(metrics['model_metrics']['coder']['latency_ms_p50'], 2500)
            self.assertEqual(metrics['model_metrics']['coder']['effective_output_tps_p50'], 8)
            self.assertEqual(metrics['model_metrics']['granite']['failed'], 1)

    def test_metric_corruption_is_reported_but_does_not_block_requests(self):
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            (folder / 'inference-metrics-v1.json').write_text(
                '{"schema":1,"samples":[{"model":"coder","prompt":"secret"}]}')
            self.coord.configure_metrics(work)
            self.assertEqual(self.coord.metrics_snapshot()['persistence'], 'CORRUPT')
            self.assertEqual(self.coord.metrics_snapshot()['window_completed'], 0)
            self.coord.record_inference('coder', 60, True, output_tokens=2)
            self.assertEqual(self.coord.metrics_snapshot()['persistence'], 'READY')
            self.assertEqual(self.coord.metrics_snapshot()['window_completed'], 1)

    def test_ambiguous_metric_journal_cannot_certify_restarted_performance(self):
        # The same private metric journal serves all four personal models.
        # Duplicated fields may otherwise hide a failed observation or
        # overwrite actual output counts after a restart.
        for model in ('mimo9b','deepseek4b','qwen38','dasd4b'):
            coordinator=Coordinator({model:{**specs()['coder'],'service':model}},FakeDriver(),max_loaded=1,max_active=1)
            sample=json.dumps({'model':model,'elapsed_ms':1000,'success':True,'first_token_ms':500,'output_tokens':3},separators=(',',':'))
            for bad in ('{"schema":0,"schema":1,"samples":['+sample+']}',
                        '{"schema":1,"samples":[],"samples":['+sample+']}',
                        '{"schema":1,"samples":['+sample.replace('"success":true','"success":false,"success":true')+']}',
                        '{"schema":1,"samples":['+sample.replace('"output_tokens":3','"output_tokens":3,"output_tokens":3000')+']}',
                        '{"schema":1,"samples":['+sample.replace('"output_tokens":3','"output_\\u0074okens":3,"output_tokens":3000')+']}',
                        '{"schema":1,"samples":['+sample.replace('"output_tokens":3','"output_tokens":1e400,"output_tokens":3000')+']}'):
                with self.subTest(model=model,raw=bad), tempfile.TemporaryDirectory() as folder:
                    journal=Path(folder)/'inference-metrics-v1.json';journal.write_text(bad)
                    original=journal.read_bytes();coordinator.configure_metrics(folder)
                    result=coordinator.metrics_snapshot()
                    self.assertEqual(result['persistence'],'CORRUPT')
                    self.assertEqual(result['window_completed'],0)
                    self.assertIsNone(result['model_metrics'][model]['effective_output_tps_p50'])
                    self.assertEqual(journal.read_bytes(),original)
                    coordinator.record_inference(model,1000,True,first_token_ms=500,output_tokens=3)
                    coordinator.configure_metrics(folder)
                    result=coordinator.metrics_snapshot()
                    self.assertEqual(result['persistence'],'READY')
                    self.assertEqual(result['window_completed'],1)
                    self.assertEqual(result['model_metrics'][model]['effective_output_tps_p50'],3)
        with tempfile.TemporaryDirectory() as folder:
            journal=Path(folder)/'inference-metrics-v1.json'
            journal.write_text('{"schema":1,"samples":[{"model":"coder","elapsed_ms":1000,"success":false,"success":true,"first_token_ms":500,"output_tokens":3000}]}')
            self.coord.configure_metrics(folder)
            status,metric=self.req('/internal/metrics/status')
            self.assertEqual(status,200)
            self.assertEqual(metric['persistence'],'CORRUPT')
            self.assertEqual(metric['window_completed'],0)
            self.assertIsNone(metric['model_metrics']['coder']['effective_output_tps_p50'])
            self.assertEqual(self.req('/v1/chat/completions',{'model':'/models/coder.gguf','messages':[{'role':'user','content':'fresh observation'}]})[0],200)
            self.assertEqual(self.req('/internal/metrics/status')[1]['window_completed'],1)

    def test_deep_metric_journal_corruption_does_not_block_inference(self):
        with tempfile.TemporaryDirectory() as folder:
            journal=Path(folder)/'inference-metrics-v1.json'
            raw='{"schema":1,"samples":'+ '['*12000 + ']'*12000 + '}'
            self.assertLess(len(raw.encode()),262144)
            journal.write_text(raw)
            self.coord.configure_metrics(folder)
            status,metrics=self.req('/internal/metrics/status')
            self.assertEqual(status,200)
            self.assertEqual(metrics['persistence'],'CORRUPT')
            self.assertEqual(metrics['window_completed'],0)
            self.assertIsNone(metrics['model_metrics']['coder']['effective_output_tps_p50'])
            self.assertEqual(journal.read_text(),raw)
            status,_=self.req('/v1/chat/completions',{'model':'/models/coder.gguf','messages':[{'role':'user','content':'fresh observation'}]})
            self.assertEqual(status,200)
            self.coord.configure_metrics(folder)
            status,metrics=self.req('/internal/metrics/status')
            self.assertEqual(status,200)
            self.assertEqual(metrics['persistence'],'READY')
            self.assertEqual(metrics['window_completed'],1)
            self.assertEqual(metrics['model_metrics']['coder']['success'],1)

    def test_metric_journal_stays_bounded_at_256_and_reloads(self):
        with tempfile.TemporaryDirectory() as work:
            self.coord.configure_metrics(work)
            for index in range(301):
                self.coord.record_inference('coder', index+1, True)
            replacement = Coordinator(specs(), FakeDriver(), max_loaded=2,
                                      max_active=2)
            replacement.configure_metrics(work)
            self.assertEqual(replacement.metrics_snapshot()['window_completed'], 256)
            self.assertEqual(len(replacement.metric_samples), 256)
            self.assertEqual(replacement.metric_samples[0]['elapsed_ms'], 46)

    def test_metrics_bounded_percentiles_ignore_noncompleted_tokens(self):
        for value in range(1, 300):
            self.coord.record_inference('coder', value*100, value % 5 != 0,
                                        output_tokens=10 if value % 5 else None)
        self.coord.record_inference('not-a-model', 1, True)
        status, metrics = self.req('/internal/metrics/status')
        self.assertEqual(status, 200)
        self.assertEqual(metrics['window_completed'], 256)
        sample = metrics['model_metrics']['coder']
        self.assertEqual(sample['completed'], 256)
        self.assertEqual(sample['success']+sample['failed'], 256)
        self.assertGreater(sample['latency_ms_p95'], sample['latency_ms_p50'])

    def test_authenticated_running_source_fingerprint(self):
        import hashlib
        from runtime import model_gate
        status,data=self.req('/internal/source/status')
        self.assertEqual(status,200)
        self.assertEqual(data['source_sha256'],
                         hashlib.sha256(Path(model_gate.__file__).read_bytes()).hexdigest())
        self.assertEqual(data['gate_model'],'coder')

    def test_alias_forwarded_as_native_model(self):
        status,data=self.req('/v1/chat/completions',
                             {'model':'coder//models/coder.gguf',
                              'messages':[{'role':'user','content':'ping'}],
                              'stream':False})
        self.assertEqual(status,200)
        self.assertEqual(data['choices'][0]['message']['content'],'/models/coder.gguf')
        # The HTTP response may reach the client just before the server
        # completes its context-manager lease release.
        import time
        until=time.monotonic()+1
        while self.coord.active['coder'] and time.monotonic()<until:
            time.sleep(0.005)
        self.assertEqual(self.coord.active['coder'],0)
    def test_malformed_upstream_json_never_returns_success(self):
        status,data=self.req('/v1/chat/completions',
                             {'model':'/models/coder.gguf',
                              'messages':[{'role':'user','content':'invalid-json'}],
                              'stream':False})
        self.assertEqual(status,502)
        self.assertEqual(data['error']['code'],'UPSTREAM_JSON_CONTRACT_INVALID')
        self.assertEqual(self.coord.active['coder'],0)

    def test_empty_upstream_completion_returns_502_and_releases_lease(self):
        status,data=self.req('/v1/chat/completions',
                             {'model':'/models/coder.gguf',
                              'messages':[{'role':'user','content':'empty-choices'}],
                              'stream':False})
        self.assertEqual(status,502)
        self.assertEqual(data['error']['code'],'UPSTREAM_COMPLETION_CONTRACT_INVALID')
        self.assertEqual(self.coord.active['coder'],0)

    def test_malformed_upstream_http_framing_returns_502_and_releases_lease(self):
        status,data=self.req('/v1/chat/completions',
                             {'model':'/models/coder.gguf',
                              'messages':[{'role':'user','content':'invalid-length'}],
                              'stream':False})
        self.assertEqual(status,502)
        self.assertEqual(data['error']['code'],'UPSTREAM_HTTP_FRAMING_INVALID')
        self.assertEqual(self.coord.active['coder'],0)

    def test_upstream_protocol_disconnect_returns_503_and_releases_lease(self):
        # A backend that disconnects before an HTTP response must not leave
        # the HTTP handler silent or strand the shared inference slot.
        import http.client
        def disconnected(*args, **kwargs):
            raise http.client.RemoteDisconnected('upstream closed')
        with patch('runtime.model_gate.UpstreamConnection') as connection:
            connection.return_value.getresponse.side_effect = disconnected
            status, data = self.req('/v1/chat/completions',
                                    {'model':'/models/coder.gguf',
                                     'messages':[{'role':'user','content':'ping'}],
                                     'stream':False})
        self.assertEqual(status,503)
        self.assertEqual(data['error']['code'],'UPSTREAM_UNAVAILABLE')
        self.assertEqual(self.coord.active['coder'],0)

    def test_four_existing_model_apis_share_one_coordinator(self):
        # Four model-local gates, not four independent resource managers.
        # Reuse the same mocked backend while verifying model IDs,
        # auth, capacity, and per-model OpenAI-compatible requests.
        ports = []
        for name in ('granite', 'qwen3', 'ministral'):
            self.coord.specs[name]['backend_port'] = self.backend.server_address[1]
            gate = ThreadingHTTPServer(
                ('127.0.0.1', 0),
                make_handler(self.coord, name, 'EXISTING_TEST_KEY_12345'))
            worker = threading.Thread(target=gate.serve_forever, daemon=True)
            worker.start()
            ports.append((name, gate, worker))
        try:
            all_gates = [('coder', self.gate)] + [(name, gate) for name, gate, _ in ports]
            for name, gate in all_gates:
                base = 'http://127.0.0.1:' + str(gate.server_address[1])
                headers = {'Authorization': 'Bearer EXISTING_TEST_KEY_12345',
                           'Content-Type': 'application/json'}
                with request.urlopen(request.Request(
                        base + '/v1/models', headers=headers), timeout=3) as resp:
                    self.assertEqual(resp.status, 200)
                    self.assertEqual(json.load(resp)['data'][0]['id'],
                                     '/models/' + name + '.gguf')
                data = json.dumps({'model': '/models/' + name + '.gguf',
                                   'messages': [{'role': 'user', 'content': 'ping'}],
                                   'stream': False}).encode()
                with request.urlopen(request.Request(
                        base + '/v1/chat/completions',
                        headers=headers, data=data, method='POST'), timeout=3) as resp:
                    self.assertEqual(resp.status, 200)
                    self.assertEqual(json.load(resp)['choices'][0]['message']['content'],
                                     '/models/' + name + '.gguf')
                self.assertLessEqual(len(self.driver.loaded), 2)
                # The server may flush its HTTP response before the handler
                # releases the Lease in finally; assert bounded eventual
                # release rather than racing that other thread.
                deadline = __import__('time').monotonic() + 1
                while any(self.coord.active.values()) and __import__('time').monotonic() < deadline:
                    __import__('time').sleep(0.01)
                self.assertTrue(all(value == 0 for value in self.coord.active.values()))
            self.assertEqual(set(self.coord.specs),
                             {'coder', 'qwen3', 'granite', 'ministral'})
        finally:
            for _, gate, worker in ports:
                gate.shutdown()
                gate.server_close()
                worker.join(timeout=1)

    def test_authenticated_handoff_http_ticket_and_reclaim(self):
        self.driver.loaded.add('qwen3')
        self.coord.handoff_budget_check=lambda: {
            'selected_memory_ceiling':27, 'selected_cpu_ceiling':6}
        status,_=self.req('/internal/handoff/begin',
                          {'target':'granite','owner':'p'},auth=False)
        self.assertEqual(status,401)
        self.assertEqual(self.driver.ops,[])
        status,data=self.req('/internal/handoff/begin',
                             {'target':'granite','owner':'p','ttl':30})
        self.assertEqual(status,200)
        ticket=data['ticket']
        self.assertEqual(len(self.driver.loaded),3)
        status,data=self.req('/internal/handoff/complete',
                             {'owner':'p','ticket':'wrong'})
        self.assertEqual(status,403)
        self.assertEqual(data['error']['code'],'HANDOFF_TICKET_INVALID')
        self.assertEqual(len(self.driver.loaded),3)
        status,_=self.req('/internal/handoff/complete',
                          {'owner':'p','ticket':ticket})
        self.assertEqual(status,200)
        self.assertEqual(self.driver.loaded,{'granite','qwen3'})

    def test_handoff_status_docker_failure_returns_503_without_killing_gate(self):
        original=self.coord.running
        def unavailable():
            raise AdmissionError(503,'EXISTING_CONTAINER_COMMAND_FAILED')
        self.coord.running=unavailable
        try:
            status,data=self.req('/internal/handoff/status')
            self.assertEqual(status,503)
            self.assertEqual(data['error']['code'],
                             'EXISTING_CONTAINER_COMMAND_FAILED')
        finally:
            self.coord.running=original
        status,data=self.req('/internal/handoff/status')
        self.assertEqual(status,200)
        self.assertEqual(data['resident'],['coder'])

    def test_handoff_status_is_authenticated_and_private(self):
        self.driver.loaded.add('qwen3')
        self.coord.handoff_budget_check=lambda: {'selected_memory_ceiling':27, 'selected_cpu_ceiling':6}
        status,created=self.req('/internal/handoff/begin',{'target':'granite','owner':'p'})
        self.assertEqual(status,200)
        status,view=self.req('/internal/handoff/status')
        self.assertEqual(status,200)
        self.assertNotIn(created['ticket'],json.dumps(view))
        self.assertEqual(len(view['resident']),3)
        status,_=self.req('/internal/handoff/status',auth=False)
        self.assertEqual(status,401)
        status,_=self.req('/internal/handoff/abort',{'owner':'p','ticket':created['ticket']})
        self.assertEqual(status,200)

    def test_status_docker_read_does_not_hold_lease_lock(self):
        started=threading.Event()
        proceed=threading.Event()
        baseline=self.driver.running
        def slow(spec):
            started.set()
            if not proceed.wait(3):
                raise RuntimeError('inspect held too long')
            return baseline(spec)
        self.driver.running=slow
        result=[]
        worker=threading.Thread(
            target=lambda: result.append(self.req('/internal/handoff/status')),
            daemon=True)
        worker.start()
        try:
            self.assertTrue(started.wait(2))
            # Monitoring must not serialize lease state queries against
            # slow Docker inspect. We only read the lock-protected lease.
            with self.coord.lock:
                self.assertEqual(self.coord.active['coder'],0)
        finally:
            proceed.set()
            worker.join(timeout=3)
        self.assertFalse(worker.is_alive())
        self.assertEqual(result[0][0],200)

    def test_other_model_and_invalid_stream_rejected(self):
        for body in ({'model':'/models/wrong.gguf'},
                     {'model':'/models/coder.gguf','stream':'yes'}):
            status,_=self.req('/v1/chat/completions',body)
            self.assertEqual(status,422)
        self.assertEqual(self.driver.ops,[])

    def test_stream_text_done_is_not_terminal_event(self):
        payload={'model':'/models/coder.gguf','stream':True,
                 'messages':[{'role':'user','content':'false-done'}]}
        req=request.Request(self.base+'/v1/chat/completions',
            method='POST',data=json.dumps(payload).encode(),
            headers={'Authorization':'Bearer EXISTING_TEST_KEY_12345',
                     'Content-Type':'application/json'})
        with request.urlopen(req,timeout=3) as resp:
            stream=resp.read()
        self.assertIn(b'"[DONE]"',stream)
        self.assertIn(b'UPSTREAM_STREAM_INCOMPLETE',stream)
        self.assertEqual(self.coord.active['coder'],0)

    def test_stream_rejects_content_after_done(self):
        payload={'model':'/models/coder.gguf','stream':True,
                 'messages':[{'role':'user','content':'after-done'}]}
        req=request.Request(self.base+'/v1/chat/completions',
            method='POST',data=json.dumps(payload).encode(),
            headers={'Authorization':'Bearer EXISTING_TEST_KEY_12345',
                     'Content-Type':'application/json'})
        with request.urlopen(req,timeout=3) as resp:
            stream=resp.read()
        self.assertIn(b'UPSTREAM_STREAM_AFTER_DONE',stream)
        self.assertIn(b'event: error\ndata: ',stream)
        self.assertNotIn(b'data: [DONE]',stream)
        self.assertEqual(self.coord.active['coder'],0)

    def test_stream_sse_exceeding_limit_never_returns_done(self):
        payload={'model':'/models/coder.gguf','stream':True,
                 'messages':[{'role':'user','content':'ping'}]}
        req=request.Request(self.base+'/v1/chat/completions',
            method='POST',data=json.dumps(payload).encode(),
            headers={'Authorization':'Bearer EXISTING_TEST_KEY_12345',
                     'Content-Type':'application/json'})
        with patch('runtime.model_gate.MAX_RESPONSE_BYTES', 32):
            with request.urlopen(req,timeout=3) as resp:
                stream=resp.read()
        self.assertIn(b'event: error\ndata: ',stream)
        self.assertIn(b'UPSTREAM_STREAM_TOO_LARGE',stream)
        self.assertNotIn(b'data: [DONE]',stream)
        self.assertEqual(self.coord.active['coder'],0)

    def test_stream_metrics_accept_only_completed_token_stream(self):
        import time
        def read_stream(prompt):
            payload={'model':'/models/coder.gguf','stream':True,
                     'messages':[{'role':'user','content':prompt}]}
            req=request.Request(self.base+'/v1/chat/completions', method='POST',
                data=json.dumps(payload).encode(),
                headers={'Authorization':'Bearer EXISTING_TEST_KEY_12345',
                         'Content-Type':'application/json'})
            with request.urlopen(req,timeout=3) as resp:
                return resp.read()
        valid=read_stream('ping')
        self.assertIn(b'data: [DONE]',valid)
        malformed=read_stream('after-done')
        self.assertIn(b'UPSTREAM_STREAM_AFTER_DONE',malformed)
        deadline=time.monotonic()+1
        while self.coord.metrics_snapshot()['window_completed']<2 and time.monotonic()<deadline:
            time.sleep(.005)
        sample=self.coord.metrics_snapshot()['model_metrics']['coder']
        self.assertEqual((sample['completed'],sample['success'],sample['failed']), (2,1,1))
        self.assertIsNotNone(sample['stream_first_token_ms_p50'])
        self.assertIsNotNone(sample['stream_first_token_ms_p95'])

    def test_stream_sse_under_shared_lease(self):
        payload={'model':'/models/coder.gguf','stream':True,
                 'messages':[{'role':'user','content':'ping'}]}
        req=request.Request(self.base+'/v1/chat/completions',
            method='POST',data=json.dumps(payload).encode(),
            headers={'Authorization':'Bearer EXISTING_TEST_KEY_12345',
                     'Content-Type':'application/json'})
        with request.urlopen(req,timeout=3) as resp:
            self.assertEqual(resp.status,200)
            self.assertEqual(resp.headers.get_content_type(),'text/event-stream')
            stream=resp.read()
        self.assertIn(b'data: [DONE]',stream)
        self.assertEqual(self.coord.active['coder'],0)


if __name__=='__main__':
    unittest.main()
