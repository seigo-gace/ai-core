import importlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from runtime import mimo_lsp as m

class ReverseCoverageTest(unittest.TestCase):
    def test_missing_git_not_complete(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            target=root/"target.js"
            target.write_text("function test() {}")
            coverage={}
            self.assertEqual(m._reverse_candidates(root,target,"test",coverage),[])
            self.assertTrue(coverage["incomplete"])
            self.assertTrue(coverage["unknown"])

    def test_lookup_projection_distinguishes_failure_and_empty(self):
        try:
            repo=importlib.import_module("mimo_repository")
        except ModuleNotFoundError:
            repo=importlib.import_module("runtime.mimo_repository")
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            (root/"server/adapters").mkdir(parents=True)
            (root/"server/adapters/typescript-lsp.js").touch()
            (root/"node_modules/.bin").mkdir(parents=True)
            (root/"node_modules/.bin/tsc").touch()
            (root/"target.js").write_text("function test() {}")
            bridge=SimpleNamespace(returncode=0,stdout=json.dumps({"ok":True,"result":[],"definitions":[],"reverse":{"checked":0,"matched":0,"incomplete":False,"candidates":0}}))
            with patch.object(m.subprocess,"run",return_value=bridge):
                with patch.object(repo,"build_repo_map",side_effect=RuntimeError("no git")):
                    x=m.lookup_lsp(root,file_path="target.js",operation="references",symbol="test")
                self.assertTrue(x["reverse_coverage"]["incomplete"])
                self.assertTrue(x["reverse_coverage"]["unknown"])
                with patch.object(repo,"build_repo_map",return_value={"symbol_references":[]}):
                    y=m.lookup_lsp(root,file_path="target.js",operation="references",symbol="test")
                self.assertFalse(y["reverse_coverage"]["incomplete"])
                self.assertNotIn("unknown",y["reverse_coverage"])
