"""Existing owner CLI nontraining exit path, actual private filesystem/lock fixture only."""
import contextlib
import io
import json
import os
import unittest
from unittest.mock import patch
from runtime import training_owner_worker as worker
from runtime.model_gate import AdmissionError
from test_training_job import FormalJobTests

class FailedRetirementCLITests(unittest.TestCase):
    make_failed_retirement=FormalJobTests.make_failed_retirement
    setUp=FormalJobTests.setUp
    prepare=FormalJobTests.prepare
    make_prelease_failure=FormalJobTests.make_prelease_failure

    def _entry(self,argv):
        out=io.StringIO()
        with patch.dict(os.environ,{"AI_CORE_TRAINING_STATE_DIR":str(self.root)}),contextlib.redirect_stdout(out),patch.object(worker,"run_generation",side_effect=AssertionError("training forbidden")):
            rc=worker.main(argv)
        return rc,json.loads(out.getvalue())

    def test_owner_cli_exact_receipt_and_no_replay(self):
        args,raw,ep,ap=self.make_failed_retirement()
        expected=args["expected_writer_sha256"]
        old={p:p.read_bytes() for p in self.root.rglob("*") if p.is_file()}
        rc,created=self._entry(["--retire-failed-writer","1","--expected-writer-sha256",expected])
        self.assertEqual(rc,0)
        self.assertEqual(set(created),{"status","receipt_sha256"})
        self.assertEqual(created["status"],"FAILED_RETIREMENT_VERIFIED")
        self.assertEqual(self._entry(["--verify-failed-writer-retirement","1","--expected-writer-sha256",expected]),(0,created))
        self.assertEqual(self._entry(["--retire-failed-writer","1","--expected-writer-sha256",expected]),(0,created))
        self.assertTrue(all(p.read_bytes()==b for p,b in old.items()))
        self.assertEqual((self.root/"training-writer-v1.json").read_bytes(),raw)

    def test_cli_refuses_altered_or_missing_owner_proof(self):
        args,_,ep,ap=self.make_failed_retirement()
        with self.assertRaises(AdmissionError):
            self._entry(["--retire-failed-writer","1","--expected-writer-sha256","0"*64])
        ap.unlink()
        with self.assertRaises(AdmissionError):
            self._entry(["--retire-failed-writer","1","--expected-writer-sha256",args["expected_writer_sha256"]])
        self.assertFalse(ep.with_name("failed-writer-retirement-1.json").exists())

    def test_cli_has_no_other_effect_flags(self):
        args,_,ep,_=self.make_failed_retirement()
        for flags in (["--model-key","qwen35"],["--request-id","extra"],["--practice-next"],["--decision"]):
            with self.subTest(flags=flags),self.assertRaises(AdmissionError):
                self._entry(["--retire-failed-writer","1","--expected-writer-sha256",args["expected_writer_sha256"],*flags])
        self.assertFalse(ep.with_name("failed-writer-retirement-1.json").exists())

if __name__=="__main__":unittest.main()
