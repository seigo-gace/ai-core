"""Deterministic reproduction of a stop consumed before acknowledgement."""
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch
from runtime import training_control as tc, training_writer as tw
from runtime.model_gate import AdmissionError

class OwnerStopRaceTests(unittest.TestCase):
    def test_same_writer_stops_before_ack_and_stale_writer_denied(self):
        for replacement in (False,True):
            with self.subTest(replacement=replacement),tempfile.TemporaryDirectory() as d:
                root=Path(d);journal=root/"training-writer-v1.json"
                record={"schema":tw.LEGACY_SCHEMA,"epoch":1,"writer_id":"writer-1",
                    "run_id":"run-1","model":"qwen35","binding_sha256":"c"*64,
                    "gate_instance":"gate-1","state":"ACTIVE"}
                tw.write_record(journal,record)
                request={"request_id":"stop-1","run_id":"run-1","expected_generation":1,
                    "packet_digest":"a"*64,"approval_digest":"b"*64,"writer_id":"writer-1"}
                approval={**request,"action":"stop","model":"qwen35","binding_sha256":"c"*64,
                    "expires_at":int(time.time())+60}
                control=tc.TrainingControl(root,lambda *_:approval,lambda *_:None)
                real_reserve=tc.reserve_intent
                def consume(path,value):
                    real_reserve(path,value)
                    tw.write_record(journal,{**record,"state":"STOPPED",
                        "writer_id":"writer-2" if replacement else "writer-1"})
                with patch.object(tc,"writer_status",return_value={"state":"ACTIVE","kernel_lock":"EXCLUSIVE_HELD"}),patch.object(tc,"reserve_intent",side_effect=consume):
                    if replacement:
                        with self.assertRaisesRegex(AdmissionError,"STALE_WRITER"):
                            control.execute("stop","qwen35",request)
                    else:
                        ack=control.execute("stop","qwen35",request)
                        self.assertEqual(ack["state"],"STOP_REQUESTED")
                        self.assertEqual(tw.read_record(journal)["state"],"STOPPED")
                        self.assertEqual(tc.read_intent(tc.stop_path(root,1))["writer_id"],"writer-1")
if __name__=="__main__":unittest.main()
