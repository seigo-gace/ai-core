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

    def test_path_escape_is_rejected(self):
        with tempfile.TemporaryDirectory() as value:
            root = Path(value)
            (root / "src.cjs").write_text("function alpha() {}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "LSP_PATH_OUTSIDE_WORKSPACE"):
                lookup_lsp(root, file_path="../src.cjs", operation="documentSymbols")


if __name__ == "__main__":
    unittest.main()
