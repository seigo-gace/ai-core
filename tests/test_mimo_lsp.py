import tempfile
import unittest
from pathlib import Path

from runtime.mimo_lsp import lookup_lsp


class RepositoryLspTests(unittest.TestCase):
    def test_missing_typescript_dependency_is_explicit(self):
        with tempfile.TemporaryDirectory() as value:
            root = Path(value)
            (root / "server" / "adapters").mkdir(parents=True)
            (root / "server" / "adapters" / "typescript-lsp.js").write_text("module.exports={};", encoding="utf-8")
            (root / "src.cjs").write_text("function alpha() {}", encoding="utf-8")
            result = lookup_lsp(root, file_path="src.cjs", operation="documentSymbols")
            self.assertFalse(result["available"])
            self.assertEqual(result["reason"], "LSP_TYPESCRIPT_DEPENDENCY_UNAVAILABLE")

    def test_missing_adapter_is_explicit(self):
        with tempfile.TemporaryDirectory() as value:
            root = Path(value)
            (root / "src.cjs").write_text("function alpha() {}", encoding="utf-8")
            result = lookup_lsp(root, file_path="src.cjs", operation="documentSymbols")
            self.assertFalse(result["available"])
            self.assertEqual(result["reason"], "LSP_ADAPTER_UNAVAILABLE")

    def test_lsp_reference_kinds_keep_definition_import_and_noncall_separate(self):
        from runtime.mimo_lsp import _annotate_reference_kinds
        with tempfile.TemporaryDirectory() as value:
            root=Path(value)
            (root/"a.cjs").write_text('function alpha() {}\nmodule.exports={alpha};\n',encoding="utf-8")
            (root/"b.cjs").write_text('const {alpha: alias}=require("./a.cjs");\nconst value=alias;\nalias();\nconst text="alias()";\n',encoding="utf-8")
            def loc(file,line,start,end):
                return {"path":file,"range":{"start":{"line":line,"character":start},"end":{"line":line,"character":end}}}
            definition=loc("a.cjs",0,9,14)
            refs=[definition,loc("a.cjs",1,16,21),loc("b.cjs",0,14,19),loc("b.cjs",1,12,17),loc("b.cjs",2,0,5),loc("b.cjs",3,12,17)]
            got=_annotate_reference_kinds(root,refs,[definition])
            self.assertEqual([x["reference_kind"] for x in got],["definition","non_call_reference","import_binding","non_call_reference","call_syntax","unknown"])

    def test_lsp_position_uses_utf16_code_units(self):
        from runtime.mimo_lsp import _position_offset
        self.assertEqual(_position_offset("x😀alpha\n",{"line":0,"character":3}),2)
        self.assertIsNone(_position_offset("x😀alpha\n",{"line":0,"character":2}))

    def test_reverse_candidates_preserve_alias_and_utf16_offset(self):
        from runtime.mimo_lsp import _reverse_candidates
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as value:
            root=Path(value)
            target=root/"a.cjs";target.write_text("function alpha() {}")
            caller=root/"b.cjs";caller.write_text('const t="😀"; alias();\n',encoding="utf-8")
            line=caller.read_text()
            row={"symbol":"alpha","target":"a.cjs","reference_kind":"call_syntax_candidate","binding_resolution":"direct_import_syntax","source":"b.cjs","line":1,"column":line.index("alias")+1,"local_name":"alias"}
            with patch("runtime.mimo_repository.build_repo_map",return_value={"symbol_references":[row,{**row,"binding_resolution":"unresolved"},{**row,"source":"../outside.js"}]}):
                got=_reverse_candidates(root,target,"alpha")
            self.assertEqual(len(got),1)
            self.assertEqual(got[0]["symbol"],"alias")
            self.assertEqual(got[0]["offset"],len(line[:line.index("alias")].encode("utf-16-le"))//2)
            self.assertEqual(got[0]["range"]["start"]["character"],got[0]["offset"])

    def test_reverse_candidates_prioritize_production_before_test_budget(self):
        from runtime.mimo_lsp import _reverse_candidates
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as value:
            root=Path(value)
            target=root/"a.cjs";target.write_text("function alpha() {}")
            (root/"tests").mkdir()
            rows=[]
            for i in range(30):
                path=f"tests/{i:02}.test.cjs"
                (root/path).write_text("alpha();")
                rows.append({"symbol":"alpha","target":"a.cjs","reference_kind":"call_syntax_candidate","binding_resolution":"direct_import_syntax","source":path,"line":1,"column":1,"local_name":"alpha"})
            (root/"workflow.cjs").write_text("alpha();")
            rows.append({**rows[0],"source":"workflow.cjs"})
            with patch("runtime.mimo_repository.build_repo_map",return_value={"symbol_references":rows}):
                got=_reverse_candidates(root,target,"alpha")
            self.assertEqual(len(got),24)
            self.assertEqual(Path(got[0]["path"]).name,"workflow.cjs")

    def test_reverse_candidates_keep_package_binding_after_script_path_is_added(self):
        import sys
        from unittest.mock import patch
        runtime_dir = Path(__file__).resolve().parents[1] / "runtime"
        # Reproduce the mixed package/script path state of whole-suite
        # discovery without depending on which test module imported first.
        with patch.object(sys, "path", [str(runtime_dir), *sys.path]):
            self.test_reverse_candidates_preserve_alias_and_utf16_offset()
            self.test_reverse_candidates_prioritize_production_before_test_budget()

    def test_path_escape_is_rejected(self):
        with tempfile.TemporaryDirectory() as value:
            root = Path(value)
            (root / "src.cjs").write_text("function alpha() {}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "LSP_PATH_OUTSIDE_WORKSPACE"):
                lookup_lsp(root, file_path="../src.cjs", operation="documentSymbols")


if __name__ == "__main__":
    unittest.main()

class BridgeLanguageIdRegression(unittest.TestCase):
    def test_actual_bridge_language_ids_and_both_open_sites(self):
        import pathlib, subprocess, json, re, shutil
        source = (pathlib.Path(__file__).resolve().parents[1] / "runtime" / "mimo_lsp.py").read_text()
        start = source.index("const languageId = file => {")
        end = source.index("\n    };", start) + len("\n    };")
        helper = source[start:end]
        self.assertEqual(source.count("client.open(request.filePath, languageId(request.filePath));"), 1)
        self.assertEqual(source.count("client.open(item.path, languageId(item.path));"), 1)
        node = shutil.which("node")
        self.assertIsNotNone(node, "Node required for actual bridge language mapping")
        extensions = [".js", ".cjs", ".mjs", ".jsx", ".ts", ".cts", ".mts", ".tsx", ".JSX", ".TSX"]
        script = helper + chr(10) + "console.log(JSON.stringify(" + json.dumps(extensions) + ".map(ext=>languageId('sample'+ext))));"
        observed = json.loads(subprocess.check_output([node, "-e", script], text=True))
        self.assertEqual(observed, ["javascript", "javascript", "javascript", "javascriptreact", "typescript", "typescript", "typescript", "typescriptreact", "javascriptreact", "typescriptreact"])
