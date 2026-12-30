"""Contabo cold-start live headroom, using the existing owner and fixture cgroup.

No Docker operations, Host access, model starts, or new admission authority.
"""
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from runtime.model_gate import AdmissionError, Coordinator
from runtime.personal_inference_profile import PERSONAL_IDENTITIES

GIB=1024**3
PROFILE='contabo-personal-8c-v1'
WARM={'deepseek4b','qwen38','mimo9b'}


def specs():
    return {m:{'service':m,'model_id':mid,'gate_port':port,'warm':m in WARM,
               'memory_limit_bytes':(9 if m=='mimo9b' else 6)*GIB,
               'cpu_limit':6.0 if m=='mimo9b' else 3.0,
               'parent_cpu_shared':True,'shared_parent_profile':PROFILE,
               'backend_socket':f'/run/ai-core-backend/{m}.sock'}
            for m,(mid,port) in PERSONAL_IDENTITIES.items()}


class FakeDriver:
    def __init__(self,loaded=WARM):
        self.loaded=set(loaded);self.ops=[]
    def running(self,spec):return spec['service'] in self.loaded
    def healthy(self,spec):return self.running(spec)
    def start(self,spec):
        self.ops.append(('start',spec['service']));self.loaded.add(spec['service'])
    def stop(self,spec):
        self.ops.append(('stop',spec['service']));self.loaded.remove(spec['service'])


class ColdHeadroomTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.parent=Path(self.tmp.name)/'parent';self.parent.mkdir()
        self.write('cpu.max','800000 100000')
        self.write('cpuset.cpus.effective','0-7')
        self.write('memory.high',34*GIB);self.write('memory.max',36*GIB)
        self.write('memory.current',18*GIB)
        self.stats()
        p=patch('runtime.model_gate.parent_cgroup_folder',return_value=self.parent)
        p.start();self.addCleanup(p.stop)
    def write(self,name,value): (self.parent/name).write_text(str(value))
    def stats(self,file=0,mapped=0,dirty=0,writeback=0,shmem=0):
        self.write('memory.stat',f'file {file}\nfile_mapped {mapped}\nfile_dirty {dirty}\nfile_writeback {writeback}\nshmem {shmem}\n')
    def coord(self,loaded=WARM):
        driver=FakeDriver(loaded)
        c=Coordinator(specs(),driver,max_loaded=4,max_active=2,
                      restore_warm=True,personal_model_resource_profile=True)
        return c,driver

    def assert_untouched(self,c,driver,loaded=WARM):
        self.assertEqual(driver.ops,[])
        self.assertEqual(driver.loaded,set(loaded))
        self.assertFalse(c.transitioning)
        self.assertEqual(sum(c.active.values()),0)

    def test_cold_refusal_before_lifecycle_preserves_slots_and_durable_lease(self):
        self.write('memory.current',29*GIB) # 29+6+1 > High34, no reclaimable file
        c,d=self.coord()
        state=Path(self.tmp.name)/'state';state.mkdir()
        c.configure_recovery(state)
        before=(state/'active-leases.json').read_bytes()
        with patch.object(c,'_restore_previous',wraps=c._restore_previous) as restore:
            with self.assertRaisesRegex(AdmissionError,'COLD_START_INSUFFICIENT_LIVE_HEADROOM'):
                c.acquire('dasd4b')
            restore.assert_not_called()
        self.assert_untouched(c,d)
        self.assertEqual(before,(state/'active-leases.json').read_bytes())
        # A resident request must not be rejected by this cold-only admission.
        with c.lease('qwen38'):self.assertEqual(c.active['qwen38'],1)
        self.assert_untouched(c,d)

    def test_target_ceiling_does_not_charge_unrelated_largest_lane(self):
        self.write('memory.current',26*GIB) # 26+6+1=33, largest9 would be36
        c,d=self.coord()
        with self.assertRaisesRegex(AdmissionError,'HANDOFF_INSUFFICIENT_LIVE_HEADROOM'):
            c._verify_handoff_budget()
        with c.lease('dasd4b'):self.assertEqual(c.active['dasd4b'],1)
        self.assertEqual(d.ops,[('start','dasd4b')])
        self.assertEqual(d.loaded,set(specs()))
        self.assertFalse(c.transitioning)

    def test_same_existing_clean_unmapped_half_allowance(self):
        self.write('memory.current',29*GIB)
        self.stats(file=6*GIB) # only 3 GiB discount => projected33
        c,d=self.coord()
        with c.lease('dasd4b'):pass
        self.assertEqual(d.ops,[('start','dasd4b')])
        for variant in ({'mapped':5*GIB},{'dirty':5*GIB},{'writeback':5*GIB},{'shmem':5*GIB}):
            with self.subTest(variant=variant):
                self.stats(file=6*GIB,**variant);c,d=self.coord()
                with self.assertRaisesRegex(AdmissionError,'COLD_START_INSUFFICIENT_LIVE_HEADROOM'):
                    c.acquire('dasd4b')
                self.assert_untouched(c,d)

    def test_missing_or_invalid_parent_evidence_fails_only_cold(self):
        (self.parent/'memory.current').unlink()
        c,d=self.coord()
        with self.assertRaisesRegex(AdmissionError,'COLD_START_MEMORY_CURRENT_UNAVAILABLE'):
            c.acquire('dasd4b')
        self.assert_untouched(c,d)
        with c.lease('qwen38'):pass
        self.write('memory.current',-1)
        with self.assertRaisesRegex(AdmissionError,'COLD_START_MEMORY_CURRENT_UNAVAILABLE'):
            c.acquire('dasd4b')
        self.write('memory.current',29*GIB)
        (self.parent/'memory.stat').unlink()
        with self.assertRaisesRegex(AdmissionError,'COLD_START_MEMORY_STAT_UNAVAILABLE'):
            c.acquire('dasd4b')
        self.stats(file=-1)
        with self.assertRaisesRegex(AdmissionError,'COLD_START_MEMORY_STAT_UNAVAILABLE'):
            c.acquire('dasd4b')
        self.assert_untouched(c,d)

    def test_existing_parent_owner_caps_remain_required(self):
        self.write('cpu.max','600000 100000')
        c,d=self.coord()
        with self.assertRaisesRegex(AdmissionError,'SHARED_PARENT_BUDGET_INVALID'):
            c.acquire('dasd4b')
        self.assert_untouched(c,d)

    def test_mimo_target_and_warm_restore_use_same_headroom(self):
        self.write('memory.current',25*GIB) # MiMo target9+1 exceeds High34
        loaded={'deepseek4b','qwen38'}
        c,d=self.coord(loaded)
        with self.assertRaisesRegex(AdmissionError,'COLD_START_INSUFFICIENT_LIVE_HEADROOM'):
            c.acquire('mimo9b')
        self.assert_untouched(c,d,loaded)
        self.write('memory.current',29*GIB)
        loaded={'deepseek4b','mimo9b'}
        c,d=self.coord(loaded)
        with self.assertRaisesRegex(AdmissionError,'COLD_START_INSUFFICIENT_LIVE_HEADROOM'):
            c._acquire('qwen38',warm_only=True)
        self.assert_untouched(c,d,loaded)

    def test_ready_lease_does_not_wait_behind_cold_budget_read(self):
        c,d=self.coord()
        began=threading.Event();finish=threading.Event();done=[]
        original=c._verify_cold_start_budget
        def slow(model):
            began.set()
            if not finish.wait(3):raise RuntimeError('TEST_TIMEOUT')
            return original(model)
        def cold():
            try:
                with c.lease('dasd4b'):done.append('admitted')
            except BaseException as error:done.append(str(error))
        with patch.object(c,'_verify_cold_start_budget',side_effect=slow):
            t=threading.Thread(target=cold,daemon=True);t.start()
            try:
                self.assertTrue(began.wait(1))
                with c.lease('qwen38'):self.assertEqual(c.active['qwen38'],1)
            finally:
                finish.set();t.join(3)
        self.assertEqual(done,['admitted'])
        self.assertEqual(d.ops,[('start','dasd4b')])
        self.assertEqual(sum(c.active.values()),0)
        self.assertFalse(c.transitioning)


if __name__=='__main__':unittest.main()
