import subprocess,sys,unittest
from pathlib import Path
from unittest.mock import patch
from runtime import qwen_distillation,adapter_receipts

class ReceiptImportTests(unittest.TestCase):
    def test_package_uses_existing_receipt_publisher(self):
        with patch.object(adapter_receipts,"publish_trained_receipt",return_value="fixture") as pub:
            self.assertEqual(qwen_distillation.publish_training_receipt(1,2,3,4),"fixture")
            pub.assert_called_once_with(1,2,3,4)
    def test_direct_worker_uses_existing_receipt_publisher(self):
        root=Path(__file__).resolve().parents[1]/"runtime"
        code=("from unittest.mock import patch; import qwen_distillation as q, adapter_receipts as a;"
              "p=patch.object(a,'publish_trained_receipt',return_value='fixture'); m=p.start();"
              "assert q.publish_training_receipt(1,2,3,4)=='fixture';m.assert_called_once_with(1,2,3,4);p.stop()")
        r=subprocess.run([sys.executable,"-B","-c",code],cwd=root,capture_output=True,text=True,timeout=10)
        self.assertEqual(r.returncode,0,r.stderr)
