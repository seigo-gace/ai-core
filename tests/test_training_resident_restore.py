import tempfile,time,unittest
from pathlib import Path
from unittest.mock import Mock
from test_model_gate import FakeDriver,specs
from runtime.model_gate import Coordinator,AdmissionError,model_resource_lock
from runtime import training_control as tc,training_writer as tw

class TrainingResidentRestoreTests(unittest.TestCase):
    def setUp(self):
        t=tempfile.TemporaryDirectory();self.addCleanup(t.cleanup)
        self.root=Path(t.name)
        items=specs()
        items["qwen35"]={**items["qwen3"],"service":"qwen35","warm":True}
        items["coder"]["warm"]=True
        self.driver=FakeDriver()
        self.clock=Mock(return_value=1000.0)
        self.coord=Coordinator(items,self.driver,clock=self.clock,restore_warm=True)
        self.coord.configure_recovery(self.root)
        self.req={"request_id":"req1","run_id":"run1","expected_generation":0,
                  "packet_digest":"a"*64,"approval_digest":"b"*64}
        self.expires=int(time.time())+120
        self.dispatch=Mock(return_value={"request_id":"req1","worker_id":"worker1","evidence_sha256":"d"*64})
        self.control=tc.TrainingControl(self.root,self.approve,self.dispatch,prepare_training=self.coord.prepare_training)
    def approve(self,a,m,r):
        return {**r,"action":a,"model":m,"binding_sha256":"c"*64,"expires_at":self.expires}
    def test_preferred_pair_and_idle_cold_restore(self):
        self.coord.reap()
        self.assertEqual(self.driver.loaded,{"coder","qwen35"})
        with self.coord.lease("granite"):
            self.coord.reap()
            self.assertIn("granite",self.driver.loaded)
        self.clock.return_value=1201
        self.coord.reap()
        self.assertEqual(self.driver.loaded,{"coder","qwen35"})
    def test_training_drain_pending_exclusive_then_restore(self):
        self.coord.reap()
        self.control.execute("start","qwen35",self.req)
        self.assertEqual(self.driver.loaded,set())
        with self.assertRaisesRegex(AdmissionError,"DISPATCH_PENDING"):
            self.coord.reap()
        with self.assertRaisesRegex(AdmissionError,"DISPATCH_PENDING"):
            self.coord.acquire_wait("coder",1)
        with self.assertRaisesRegex(AdmissionError,"EFFECT_ALREADY_RECORDED"):
            self.control.execute("start","qwen35",self.req)
        self.dispatch.assert_called_once()
        with model_resource_lock(self.root,exclusive=True):
            tw.write_record(self.root/"training-writer-v1.json",{"schema":tw.LEGACY_SCHEMA,
                "epoch":1,"writer_id":"writer1","run_id":"run1","model":"qwen35",
                "binding_sha256":"c"*64,"gate_instance":"instance1","state":"STOPPED"})
            with self.assertRaisesRegex(AdmissionError,"LEASE_BUSY"):self.coord.reap()
        self.coord.reap()
        self.assertEqual(self.driver.loaded,{"coder","qwen35"})
    def test_active_lease_never_drained(self):
        self.coord.reap()
        with self.coord.lease("coder"):
            with self.assertRaisesRegex(AdmissionError,"LEASE_BUSY"):
                self.control.execute("start","qwen35",self.req)
            self.assertEqual(self.driver.loaded,{"coder","qwen35"})
        self.dispatch.assert_not_called()
        self.assertIsNone(tc.read_intent(tc.dispatch_path(self.root,0)))
    def test_expired_pending_restores_but_never_resends(self):
        self.coord.reap()
        self.control.execute("start","qwen35",self.req)
        from unittest.mock import patch
        with patch.object(tc.time,"time",return_value=self.expires+1):
            self.coord.reap()
            self.assertEqual(self.driver.loaded,{"coder","qwen35"})
        with self.assertRaisesRegex(AdmissionError,"EFFECT_ALREADY_RECORDED"):
            self.control.execute("start","qwen35",self.req)
        self.dispatch.assert_called_once()

if __name__=="__main__":unittest.main()
