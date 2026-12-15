import json
import subprocess
import tempfile
import unittest
from pathlib import Path

from runtime.mimo_repository import build_repo_map


class RepositoryMapTests(unittest.TestCase):
    def _repo(self) -> tuple[tempfile.TemporaryDirectory[str], Path]:
        holder = tempfile.TemporaryDirectory()
        root = Path(holder.name)
        (root / "src").mkdir()
        (root / "package.json").write_text(
            json.dumps({"name": "fixture", "dependencies": {"express": "^1.0.0"}, "scripts": {"test": "node test.js"}}),
            encoding="utf-8",
        )
        (root / "src" / "cache.cjs").write_text(
            "function keyFor(tenant, resource) { return tenant + resource; }\n"
            "module.exports = { keyFor };\n",
            encoding="utf-8",
        )
        (root / "src" / "roles.cjs").write_text(
            "function roleFor(role) { return role; }\n",
            encoding="utf-8",
        )
        (root / "src" / "access.cjs").write_text(
            'const { roleFor } = require("./roles.cjs");\nmodule.exports = { roleFor };\n',
            encoding="utf-8",
        )
        (root / "src" / "consumer.cjs").write_text(
            'const { keyFor } = require("./cache.cjs");\nmodule.exports = () => keyFor("a", "b");\n',
            encoding="utf-8",
        )
        subprocess.run(["git", "init", "-q"], cwd=root, check=True)
        subprocess.run(["git", "config", "user.email", "test@example.invalid"], cwd=root, check=True)
        subprocess.run(["git", "config", "user.name", "test"], cwd=root, check=True)
        subprocess.run(["git", "add", "."], cwd=root, check=True)
        subprocess.run(["git", "commit", "-qm", "fixture"], cwd=root, check=True)
        return holder, root

    def test_map_contains_revision_manifest_and_symbols(self):
        holder, root = self._repo()
        self.addCleanup(holder.cleanup)
        result = build_repo_map(root)
        self.assertRegex(result["revision"], r"^[0-9a-f]{40}$")
        self.assertEqual(result["manifests"][0]["dependencies"], ["express"])
        self.assertEqual(result["symbols"][0]["name"], "keyFor")
        self.assertFalse(result["truncated"])

    def test_query_limits_map_to_relevant_path(self):
        holder, root = self._repo()
        self.addCleanup(holder.cleanup)
        result = build_repo_map(root, query="cache")
        self.assertEqual([item["path"] for item in result["files"]], ["src/cache.cjs", "src/consumer.cjs"])
        self.assertTrue(result["symbols"])
    def test_query_reports_symbol_call_candidates(self):
        holder, root = self._repo()
        self.addCleanup(holder.cleanup)
        result = build_repo_map(root, query="cache")

        self.assertTrue(any(item["source"] == "src/consumer.cjs" and item["symbol"] == "keyFor" for item in result["symbol_references"]))
    def test_path_query_requires_all_path_tokens(self):
        holder, root = self._repo()
        self.addCleanup(holder.cleanup)
        result = build_repo_map(root, query="src/access.cjs")
        self.assertEqual([item["path"] for item in result["files"]], ["src/access.cjs", "src/roles.cjs"])
        self.assertEqual(result["impact"]["matched"], ["src/access.cjs"])
        self.assertEqual(result["impact"]["dependencies"], ["src/roles.cjs"])
        self.assertEqual(result["impact"]["dependents"], [])

    def test_typed_references_distinguish_alias_call_from_text_and_export(self):
        holder, root = self._repo()
        self.addCleanup(holder.cleanup)
        (root / "src" / "calls.cjs").write_text(
            'const { keyFor: alias } = require("./cache.cjs");\n'
            '// keyFor("comment");\n'
            'const text = "keyFor(fake)";\n'
            'const saved = alias;\n'
            'alias("t", "r");\n'
            'module.exports = { alias };\n', encoding="utf-8")
        (root / "src" / "unrelated.cjs").write_text(
            'const obj = {}; obj.keyFor("t", "r");\n', encoding="utf-8")
        result = build_repo_map(root, query="keyFor", max_chars=24000)
        refs = result["symbol_references"]
        calls = [r for r in refs if r["reference_kind"] == "call_syntax_candidate" and r["binding_resolution"] == "direct_import_syntax"]
        self.assertEqual([(r["source"], r["line"], r["local_name"]) for r in calls], [("src/calls.cjs", 5, "alias"), ("src/consumer.cjs", 2, "keyFor")])
        self.assertFalse(any(r["source"]=="src/calls.cjs" and r["line"] in (2,3) for r in refs))
        self.assertTrue(any(r["source"]=="src/calls.cjs" and r["line"]==6 and r["reference_kind"]=="non_call_reference" for r in refs))
        self.assertTrue(any(r["source"]=="src/unrelated.cjs" and r["reference_kind"]=="member_call_unknown" and r["binding_resolution"]=="unresolved" for r in refs))

    def test_output_is_bounded(self):
        holder, root = self._repo()
        self.addCleanup(holder.cleanup)
        result = build_repo_map(root, max_chars=2000)
        self.assertLessEqual(len(json.dumps(result, ensure_ascii=False, separators=(",", ":"))), 2000)
        self.assertIn("schema", result)


if __name__ == "__main__":
    unittest.main()

