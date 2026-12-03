import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from runtime.llama_lora_conversion import reorder_columns, verify_converter

class Pair:
    def __init__(self, a, b):
        self.a, self.b = a, b
        self.shape = (b.shape[0], a.shape[-1])
    def get_lora_A_B(self):
        return self.a, self.b

def original(tensor, dim, k, v, h):
    shape = list(tensor.shape)
    if dim < 0:
        dim += len(shape)
    new_shape = shape[:dim] + [k, v, h] + shape[dim+1:]
    order = list(range(len(new_shape)))
    order[dim], order[dim+1] = order[dim+1], order[dim]
    return tensor.reshape(*new_shape).permute(*order).contiguous().reshape(*shape)

class LoraConversionTests(unittest.TestCase):
    def test_column_permutation_is_exact_low_rank_operation(self):
        g = torch.Generator().manual_seed(17)
        for rank,k,v,h in ((2,3,2,4),(4,2,3,5),(3,1,4,2)):
            a = torch.randn(rank,k*v*h,generator=g)
            b = torch.randn(7,rank,generator=g)
            for axis in (1,-1):
                result = reorder_columns(Pair(a,b),axis,k,v,h,original,lambda t:isinstance(t,Pair))
                aa,bb = result.get_lora_A_B()
                torch.testing.assert_close(bb@aa,original(b@a,axis,k,v,h))
                self.assertTrue(torch.equal(bb,b))
                self.assertEqual(aa.shape,a.shape)

    def test_non_lora_and_row_path_unchanged(self):
        t = torch.arange(24).reshape(6,4)
        result = reorder_columns(t,0,3,2,1,original,lambda _:False)
        self.assertTrue(torch.equal(result,original(t,0,3,2,1)))

    def test_invalid_lora_shape_rejected(self):
        with self.assertRaisesRegex(ValueError,"LORA_COLUMN_SHAPE_MISMATCH"):
            reorder_columns(Pair(torch.zeros(2,5),torch.zeros(7,2)),1,2,2,2,original,lambda _:True)

    def test_converter_tamper_and_extra_file_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            path = root/"converter.py"
            path.write_bytes(b"original")
            raw = json.dumps({"revision":"bd4f514db14d87fded667787a7a963bfbaa98e89",
                    "files":{"converter.py":hashlib.sha256(b"original").hexdigest()}}).encode()
            (root/"source-manifest.json").write_bytes(raw)
            with patch("runtime.llama_lora_conversion.MANIFEST_SHA256",hashlib.sha256(raw).hexdigest()):
                self.assertEqual(verify_converter(root),root.resolve())
                (root/"extra.py").write_text("unexpected")
                with self.assertRaisesRegex(ValueError,"CONVERTER_FILE_HASH_MISMATCH"):
                    verify_converter(root)
                (root/"extra.py").unlink()
                path.write_bytes(b"tamper")
                with self.assertRaisesRegex(ValueError,"CONVERTER_FILE_HASH_MISMATCH"):
                    verify_converter(root)
