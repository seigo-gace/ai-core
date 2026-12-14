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

    def test_path_escape_is_rejected(self):
        with tempfile.TemporaryDirectory() as value:
            root = Path(value)
            (root / "src.cjs").write_text("function alpha() {}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "LSP_PATH_OUTSIDE_WORKSPACE"):
                lookup_lsp(root, file_path="../src.cjs", operation="documentSymbols")


if __name__ == "__main__":
    unittest.main()
