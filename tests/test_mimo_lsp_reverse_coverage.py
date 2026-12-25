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

    def test_truncated_repository_supply_is_not_complete(self):
        from runtime import mimo_repository as repo
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            target=root/"target.js";target.write_text("function test() {}")
            caller=root/"caller.js";caller.write_text("test();")
            item={"symbol":"test","target":"target.js","source":"caller.js",
                  "reference_kind":"call_syntax_candidate","binding_resolution":"direct_import_syntax",
                  "line":1,"column":1,"local_name":"test"}
            for rows in ([],[item]):
                with self.subTest(retained=len(rows)):
                    coverage={}
                    with patch.object(repo,"build_repo_map",return_value={"symbol_references":rows,"truncated":True}):
                        got=m._reverse_candidates(root,target,"test",coverage)
                    self.assertEqual(len(got),len(rows))
                    self.assertTrue(coverage.get("incomplete"))
                    self.assertTrue(coverage.get("unknown"))
                    self.assertEqual(coverage.get("reason"),"REVERSE_REPO_MAP_TRUNCATED")

    def test_stale_bound_candidate_does_not_become_verified_absence(self):
        from runtime import mimo_repository as repo
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            target=root/"target.js";target.write_text("function test() {}")
            caller=root/"caller.js";caller.write_text("changed();")
            item={"symbol":"test","target":"target.js","source":"caller.js",
                  "reference_kind":"call_syntax_candidate","binding_resolution":"direct_import_syntax",
                  "line":1,"column":1,"local_name":"test"}
            coverage={}
            with patch.object(repo,"build_repo_map",return_value={"symbol_references":[item],"truncated":False}):
                got=m._reverse_candidates(root,target,"test",coverage)
            self.assertEqual(got,[])
            self.assertTrue(coverage.get("incomplete"))
            self.assertTrue(coverage.get("unknown"))
            self.assertEqual(coverage.get("reason"),"REVERSE_CANDIDATE_UNAVAILABLE")

    def test_lookup_projection_distinguishes_failure_and_empty(self):
        # The package LSP must always use the same package repo map,
        # independent of test discovery order or script-path aliases.
        from runtime import mimo_repository as repo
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
                with patch.object(repo,"build_repo_map",return_value={"symbol_references":[],"truncated":True}):
                    z=m.lookup_lsp(root,file_path="target.js",operation="references",symbol="test")
                self.assertTrue(z["reverse_coverage"]["incomplete"])
                self.assertTrue(z["reverse_coverage"]["unknown"])
                self.assertEqual(z["reverse_coverage"]["reason"],"REVERSE_REPO_MAP_TRUNCATED")
