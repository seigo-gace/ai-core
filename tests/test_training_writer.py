import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from runtime import training_writer as tw
from runtime.model_gate import AdmissionError, model_resource_lock

class WriterTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.folder=Path(self.tmp.name)
        with model_resource_lock(self.folder,initialize=True) as fd:
            import os
            st=os.fstat(fd)
        self.status={"schema":1,"instance":"instance1","source_sha256":
                     hashlib.sha256(Path(tw.model_gate.__file__).read_bytes()).hexdigest(),
                     "lock_device":st.st_dev,"lock_inode":st.st_ino,
                     "active":{m:0 for m in tw.load_policy(tw.DEFAULT_POLICY)["models"]},
                     "handoff":False,"pending":[],"transitioning":[],"resident":[],"queued":0}
        self.resources={"high":34*tw.GIB,"current":2*tw.GIB,"swap":0,"oom":0,"oom_kill":0,"host_available":48*tw.GIB}
        self.addCleanup(patch.stopall)
        patch.object(tw,"live_status",side_effect=lambda *_: self.status.copy()).start()
        patch.object(tw,"resource_snapshot",side_effect=lambda: self.resources.copy()).start()
        self.reclaim=patch.object(tw,"release_inactive_model_cache").start()
        patch.object(tw.time,"sleep").start()
    def acquire(self,**changes):
        args={"gate_state_dir":self.folder,"model":"qwen35","api_key":"test-only-not-real",
              "run_id":"run1","binding_sha256":"a"*64,"reservation_bytes":10*tw.GIB}
        return tw.acquire_training_writer(**{**args,**changes})
    def test_durable_epoch_and_exclusion(self):
        with self.acquire() as w:
            a=w.record.copy()
            self.assertTrue(w.assert_current(a["writer_id"],a["epoch"]))
            with self.assertRaisesRegex(AdmissionError,"MODEL_RESOURCE_LEASE_BUSY"):
                with self.acquire(): pass
        self.assertEqual(tw.read_record(w.path)["state"],"RELEASED")
        with self.assertRaisesRegex(AdmissionError,"TRAINING_RUN_ALREADY_COMPLETED"):
            with self.acquire(): pass
        with self.acquire(run_id="run2") as newer:
            self.assertEqual(newer.record["epoch"],a["epoch"]+1)
            with self.assertRaisesRegex(AdmissionError,"TRAINING_STALE_WRITER"):
                newer.assert_current(a["writer_id"],a["epoch"])
        with self.assertRaisesRegex(AdmissionError,"TRAINING_STALE_WRITER"):
            w.assert_current(a["writer_id"],a["epoch"])
    def test_gate_must_be_drained_and_bound(self):
        for key,value in (("resident",["coder"]),("pending",["coder"]),("handoff",True),
                          ("queued",1),("lock_inode",0),("source_sha256","0"*64)):
            old=self.status[key]
            self.status[key]=value
            with self.subTest(key=key), self.assertRaises(AdmissionError):
                with self.acquire(): pass
            self.status[key]=old
        self.assertFalse((self.folder/"training-writer-v1.json").exists())
    def test_memory_reservation_and_resource_loss(self):
        with self.assertRaisesRegex(AdmissionError,"TRAINING_MEMORY_RESERVATION_DENIED"):
            with self.acquire(reservation_bytes=33*tw.GIB): pass
        with self.assertRaisesRegex(AdmissionError,"TRAINING_RESOURCE_BOUNDARY_CHANGED"):
            with self.acquire() as w:
                self.resources["oom_kill"]=1
                w.assert_current(w.record["writer_id"],w.record["epoch"])
        self.assertEqual(tw.read_record(w.path)["state"],"FAILED")
    def test_cache_reclaim_only_inside_drained_exclusive_writer(self):
        self.resources["current"]=16*tw.GIB
        def reclaimed():
            with self.assertRaisesRegex(AdmissionError,"MODEL_RESOURCE_LEASE_BUSY"):
                with model_resource_lock(self.folder): pass
            self.resources["current"]=2*tw.GIB
        self.reclaim.side_effect=reclaimed
        with self.acquire(reservation_bytes=30*tw.GIB) as writer:
            self.assertEqual(writer.initial["current"],2*tw.GIB)
        self.reclaim.assert_called_once()
    def test_cache_reclaim_not_called_with_live_model_or_swap(self):
        self.resources["current"]=16*tw.GIB
        self.status["resident"]=["coder"]
        with self.assertRaisesRegex(AdmissionError,"TRAINING_GATE_NOT_DRAINED"):
            with self.acquire(reservation_bytes=30*tw.GIB):pass
        self.status["resident"]=[]
        self.resources["swap"]=1
        with self.assertRaisesRegex(AdmissionError,"TRAINING_MEMORY_RESERVATION_DENIED"):
            with self.acquire(reservation_bytes=30*tw.GIB):pass
        self.reclaim.assert_not_called()

    def test_decision_uses_live_limits_and_reclaims_on_recovery(self):
        self.resources.update(current=23*tw.GIB,owner_current=2*tw.GIB,owner_max=23*tw.GIB)
        with self.assertRaisesRegex(AdmissionError,"TRAINING_DECISION_RESOURCE_PAUSE"):
            with self.acquire(run_id="decision-live",reservation_bytes=None):
                raise AdmissionError(409,"TRAINING_DECISION_RESOURCE_PAUSE")
        self.reclaim.assert_not_called()
        with self.acquire(run_id="decision-live",reservation_bytes=None,recover=True) as w:
            self.assertEqual(w.record["epoch"],2)
            self.reclaim.assert_called_once_with(model="qwen35")
        self.resources["current"]=33*tw.GIB
        with self.assertRaisesRegex(AdmissionError,"TRAINING_MEMORY_RESERVATION_DENIED"):
            with self.acquire(run_id="decision-next",reservation_bytes=None):pass
        with self.assertRaisesRegex(AdmissionError,"TRAINING_OWNER_BINDING_INVALID"):
            with self.acquire(run_id="ordinary",reservation_bytes=None):pass

    def test_live_capacity_checks_only_actual_next_stage(self):
        s={"current":23*tw.GIB,"high":34*tw.GIB,"owner_current":2*tw.GIB,
           "owner_max":23*tw.GIB,"swap":0,"host_available":30*tw.GIB}
        self.assertTrue(tw.decision_live_memory_ready(s,8*tw.GIB))
        self.assertFalse(tw.decision_live_memory_ready(s,10*tw.GIB))
        self.assertFalse(tw.decision_live_memory_ready({**s,"owner_current":20*tw.GIB},2*tw.GIB))
        self.assertFalse(tw.decision_live_memory_ready({**s,"swap":1}))
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)/"base";root.mkdir()
            (root/"model.safetensors").write_bytes(b"x"*1024)
            root.with_name(root.name+".manifest.json").write_text('{"sha256":{"model.safetensors":"fixture"}}')
            self.assertEqual(tw.decision_model_load_bytes(root,"bfloat16"),1024)
            self.assertEqual(tw.decision_model_load_bytes(root,"float32"),2048)

    def test_gate_restart_fences_writer(self):
        with self.assertRaisesRegex(AdmissionError,"TRAINING_GATE_EPOCH_CHANGED"):
            with self.acquire() as w:
                self.status["instance"]="instance2"
                w.assert_current(w.record["writer_id"],w.record["epoch"])
    def test_orphan_requires_matching_recovery(self):
        with self.acquire() as w:
            previous=w.record.copy()
        tw.write_record(w.path,previous)
        with self.assertRaisesRegex(AdmissionError,"TRAINING_ORPHAN_RECOVERY_REQUIRED"):
            with self.acquire(): pass
        with self.assertRaises(AdmissionError):
            with self.acquire(recover=True,run_id="other"): pass
        with self.acquire(recover=True) as new:
            self.assertEqual(new.record["epoch"],previous["epoch"]+1)
            self.assertNotEqual(new.record["writer_id"],previous["writer_id"])
    def test_legacy_journal_migrates_without_resetting_epoch(self):
        path=self.folder/"training-writer-v1.json"
        old={"schema":tw.LEGACY_SCHEMA,"epoch":7,"writer_id":"old","run_id":"run1",
             "model":"qwen35","binding_sha256":"a"*64,"gate_instance":"instance1","state":"ACTIVE"}
        tw.write_record(path,old)
        self.assertEqual(tw.read_record(path),old)
        with self.acquire(recover=True) as w:
            self.assertEqual(w.record["schema"],tw.SCHEMA)
            self.assertEqual(w.record["generation"],8)
            self.assertNotEqual(w.record["writer_id"],"old")
        with self.assertRaisesRegex(AdmissionError,"RUN_ALREADY_COMPLETED"):
            with self.acquire():pass

    def test_sigkill_releases_kernel_lock_but_preserves_recovery_generation(self):
        import os,signal
        r,w=os.pipe()
        pid=os.fork()
        if pid==0:
            os.close(r)
            with self.acquire() as writer:
                os.write(w,b"1")
                os.kill(os.getpid(),signal.SIGKILL)
            os._exit(2)
        os.close(w)
        try:self.assertEqual(os.read(r,1),b"1")
        finally:os.close(r)
        _,status=os.waitpid(pid,0)
        self.assertTrue(os.WIFSIGNALED(status))
        previous=tw.read_record(self.folder/"training-writer-v1.json")
        self.assertEqual(previous["state"],"ACTIVE")
        with self.assertRaisesRegex(AdmissionError,"ORPHAN_RECOVERY_REQUIRED"):
            with self.acquire(run_id="other"):pass
        with self.acquire(recover=True) as newer:
            self.assertEqual(newer.record["generation"],previous["generation"]+1)
            with self.assertRaisesRegex(AdmissionError,"STALE_WRITER"):
                newer.assert_current(previous["writer_id"],previous["generation"])

    def test_atomic_write_failure_preserves_original(self):
        with self.acquire() as w:
            original=tw.read_record(w.path)
            with patch.object(tw.os,"replace",side_effect=OSError("fixture I/O loss")):
                with self.assertRaises(OSError):
                    tw.write_record(w.path,{**original,"state":"FAILED"})
            self.assertEqual(tw.read_record(w.path),original)
            self.assertFalse(list(self.folder.glob(".training-writer-*")))

    def test_failed_run_cannot_be_silently_replaced(self):
        with self.assertRaises(RuntimeError):
            with self.acquire():raise RuntimeError("fixture")
        with self.assertRaisesRegex(AdmissionError,"ORPHAN_RECOVERY_REQUIRED"):
            with self.acquire(run_id="other"):pass
        with self.acquire(recover=True) as w:
            self.assertEqual(w.record["generation"],2)

    def test_completed_id_cannot_replay_after_another_run(self):
        with self.acquire(expected_previous_generation=0):pass
        with self.acquire(run_id="run2",expected_previous_generation=1):pass
        with self.assertRaisesRegex(AdmissionError,"RUN_ALREADY_COMPLETED"):
            with self.acquire(expected_previous_generation=2):pass
        with self.assertRaisesRegex(AdmissionError,"PACKET_GENERATION_STALE"):
            with self.acquire(run_id="run3",expected_previous_generation=1):pass
        self.assertEqual(tw.read_record(self.folder/"training-writer-v1.json")["epoch"],2)

    def test_authorized_stop_fences_at_boundary_and_recovers_new_epoch(self):
        from runtime.training_control import TrainingControl
        import time
        from unittest.mock import Mock
        launch=Mock()
        control=TrainingControl(self.folder,lambda a,m,r:{**r,"action":a,"model":m,
                 "binding_sha256":"a"*64,"expires_at":int(time.time())+600},launch)
        with self.assertRaisesRegex(AdmissionError,"TRAINING_STOP_REQUESTED"):
            with self.acquire() as w:
                first=w.record.copy()
                req={"request_id":"stop-1","run_id":first["run_id"],"writer_id":first["writer_id"],
                     "expected_generation":first["epoch"],"packet_digest":"b"*64,"approval_digest":"c"*64}
                control.execute("stop","qwen35",req)
                w.assert_current(first["writer_id"],first["epoch"])
        self.assertEqual(tw.read_record(self.folder/"training-writer-v1.json")["state"],"STOPPED")
        with self.acquire(recover=True) as newer:
            self.assertEqual(newer.record["epoch"],first["epoch"]+1)
            with self.assertRaisesRegex(AdmissionError,"STALE_WRITER"):
                newer.assert_current(first["writer_id"],first["epoch"])
            self.assertTrue(newer.assert_current(newer.record["writer_id"],newer.record["epoch"]))
        launch.assert_not_called()

    def test_host_reserve_blocks_admission_before_lease_record(self):
        self.resources["host_available"]=13*tw.GIB
        with self.assertRaisesRegex(AdmissionError,"HOST_MEMORY_RESERVATION_DENIED"):
            with self.acquire():pass
        self.assertFalse((self.folder/"training-writer-v1.json").exists())

    def test_corrupt_journal_never_overwritten(self):
        path=self.folder/"training-writer-v1.json"
        path.write_text("corrupt")
        path.chmod(0o600)
        with self.assertRaisesRegex(AdmissionError,"TRAINING_WRITER_JOURNAL_INVALID"):
            with self.acquire(): pass
        self.assertEqual(path.read_text(),"corrupt")


class ScopedModelCacheTests(unittest.TestCase):
    def test_qwen_cache_release_does_not_touch_coder_files(self):
        import json,os,tempfile
        from pathlib import Path
        from unittest.mock import patch
        from runtime import training_writer as tw
        from runtime import run_teacher_sft_v1 as native
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);qwen=root/"qwen";coder=root/"coder"
            for base in (qwen,coder):
                base.mkdir()
                (base/"model.safetensors").write_bytes(b"fixture")
                base.with_name(base.name+".manifest.json").write_text(json.dumps({"sha256":{"model.safetensors":"a"*64}}))
            for name in ("Qwen3.5-4B-Q4_K_M.gguf","qwen2.5-coder-7b-instruct-q4_k_m.gguf"):
                (root/name).write_bytes(b"fixture")
            released=[]
            def advise(fd,*args):released.append(Path(os.readlink(f"/proc/self/fd/{fd}")))
            with patch.object(native,"BASE",qwen),patch.object(native,"CODER_BASE",coder),patch.object(tw.os,"posix_fadvise",side_effect=advise):
                tw.release_inactive_model_cache(model="qwen35")
                self.assertEqual(set(released),{qwen/"model.safetensors",root/"Qwen3.5-4B-Q4_K_M.gguf"})
                released.clear()
                tw.release_inactive_model_cache(model="coder")
                self.assertEqual(set(released),{coder/"model.safetensors",root/"qwen2.5-coder-7b-instruct-q4_k_m.gguf"})

if __name__=="__main__": unittest.main()
