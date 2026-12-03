import unittest
from unittest.mock import patch
from runtime import run_teacher_sft_v1 as entry

class TeacherEntryBoundaryTests(unittest.TestCase):
    def test_direct_cli_cannot_read_candidates_or_train(self):
        with patch.object(entry, "run_sft") as trainer:
            with self.assertRaisesRegex(entry.DistillationError, "AUTHORIZED_READER_REQUIRED"):
                entry.main()
            trainer.assert_not_called()

    def test_reader_alone_does_not_grant_training(self):
        with patch.object(entry, "run_sft") as trainer:
            with self.assertRaisesRegex(entry.DistillationError, "INDEPENDENT_HOLDOUT_REQUIRED"):
                entry.main(read_authorized_verified_batch=lambda _: [])
            with self.assertRaisesRegex(entry.DistillationError, "OWNER_RUN_BINDING_REQUIRED"):
                entry.main(read_authorized_verified_batch=lambda _: [], holdout_rows=[("fixture",)])
            trainer.assert_not_called()

    def test_missing_gate_credentials_stop_before_read_or_model_load(self):
        from unittest.mock import Mock
        reader=Mock()
        with patch.dict(entry.os.environ,{"AI_CORE_API_KEY":""}), patch.object(entry,"run_sft") as trainer:
            with self.assertRaisesRegex(entry.DistillationError,"GATE_CREDENTIAL_REQUIRED"):
                entry.main(read_authorized_verified_batch=reader,holdout_rows=[("fixture",)],
                           owner_run_id="test",memory_reservation_bytes=1)
            reader.assert_not_called()
            trainer.assert_not_called()

    def test_arbitrary_checkpoint_callback_cannot_be_injected(self):
        with self.assertRaises(TypeError):
            entry.main(checkpoint_state={"assert_current":lambda *_: True})

if __name__=="__main__": unittest.main()

class PacketBindingTests(unittest.TestCase):
    def test_unique_run_paths_and_legacy_outputs_not_reused(self):
        from pathlib import Path
        for value in ("../old","a/b","",None):
            with self.assertRaises(entry.DistillationError):entry.run_paths(value)
        a,_=entry.run_paths("exec-1",Path("/fixture"))
        b,_=entry.run_paths("exec-2",Path("/fixture"))
        self.assertNotEqual(a,b)
        self.assertEqual(a.name,"qwen35-formal-exec-1")
    def test_packet_requires_exact_dataset_and_holdout_disjointness(self):
        def m(user,answer):
            return [{"role":"system","content":"test"},{"role":"user","content":user},{"role":"assistant","content":answer}]
        train_m=m("train","answer")
        train=[("train",entry.digest(train_m),train_m)]
        hold_m=m("holdout","answer")
        hold=[("eval",entry.digest(hold_m),hold_m)]
        self.assertEqual(entry.check_input_binding(train,hold,entry.digest(train),entry.digest(hold)),entry.digest(train))
        with self.assertRaisesRegex(entry.DistillationError,"PACKET_DIGEST_MISMATCH"):
            entry.check_input_binding(train,hold,"0"*64,entry.digest(hold))
        for leak in ([("train",entry.digest(hold_m),hold_m)],
                     [("other",entry.digest(train_m),train_m)]):
            with self.assertRaisesRegex(entry.DistillationError,"HOLDOUT_LEAKAGE"):
                entry.check_input_binding(train,leak,entry.digest(train),entry.digest(leak))
    def test_missing_approved_packet_never_loads_or_reads_dataset(self):
        from unittest.mock import Mock
        reader=Mock()
        with patch.dict(entry.os.environ,{"AI_CORE_API_KEY":"fixture-token-only"}),patch.object(entry,"run_sft") as trainer:
            with self.assertRaisesRegex(entry.DistillationError,"APPROVED_PACKET_REQUIRED"):
                entry.main(read_authorized_verified_batch=reader,holdout_rows=[("test",)],
                           owner_run_id="test",memory_reservation_bytes=1)
            reader.assert_not_called();trainer.assert_not_called()
