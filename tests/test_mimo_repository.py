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

    def test_aider_reference_mapping_retains_repomap_ref_tags(self):
        try:
            import aider.repomap  # noqa: F401
        except (ImportError, OSError):
            self.skipTest("aider.repomap unavailable")

        holder, root = self._repo()
        self.addCleanup(holder.cleanup)
        result = build_repo_map(root, query="keyFor")
        matches = [
            item
            for item in result.get("aider_references", [])
            if item.get("name") == "keyFor"
            and item.get("source") == "aider-tree-sitter"
            and isinstance(item.get("line"), int)
            and item["line"] > 0
        ]
        self.assertTrue(matches)

    def test_map_contains_revision_manifest_and_symbols(self):
        holder, root = self._repo()
        self.addCleanup(holder.cleanup)
        result = build_repo_map(root)
        self.assertRegex(result["revision"], r"^[0-9a-f]{40}$")
        self.assertEqual(result["manifests"][0]["dependencies"], ["express"])
        self.assertEqual(result["symbols"][0]["name"], "keyFor")
        self.assertIn("Aider RepoMap", result["analysis"]["aider_basis"])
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

    def test_inline_require_member_is_a_bound_candidate_not_arbitrary_receiver(self):
        holder, root = self._repo()
        self.addCleanup(holder.cleanup)
        (root/"src"/"inline.cjs").write_text(
            'require("./cache.cjs").keyFor("t","r");\n'
            'const o={}; o.keyFor("t","r");\n'
            '// require("./cache.cjs").keyFor("t","r");\n'
            'require("./missing.cjs").keyFor("t","r");\n',encoding="utf-8")
        r=build_repo_map(root,query="keyFor",max_chars=24000)
        rows=[x for x in r["symbol_references"] if x["source"]=="src/inline.cjs"]
        bound=[x for x in rows if x["binding_resolution"]=="direct_require_member_syntax"]
        self.assertEqual([(x["line"],x["target"],x["reference_kind"]) for x in bound],[(1,"src/cache.cjs","call_syntax_candidate")])
        self.assertFalse(any(x["line"]==3 for x in rows))
        self.assertTrue(any(x["line"]==2 and x["binding_resolution"]=="unresolved" for x in rows))

    def test_explicit_symbol_is_not_lost_to_display_limit(self):
        from runtime.mimo_repository import _symbols
        holder, root = self._repo()
        self.addCleanup(holder.cleanup)
        f=root/"src"/"late.cjs"
        f.write_text("".join(f"const local{i} = {i};\n" for i in range(100))+"function lateTarget() { return 1; }\nmodule.exports={lateTarget};\n")
        self.assertFalse(any(x["name"]=="lateTarget" for x in _symbols(f,"src/late.cjs")))
        self.assertTrue(any(x["name"]=="lateTarget" and x["kind"]=="callable" for x in _symbols(f,"src/late.cjs",{"latetarget"})))
        (root/"src"/"late-caller.cjs").write_text('require("./late.cjs").lateTarget();\n')
        r=build_repo_map(root,query="lateTarget",max_chars=24000)
        self.assertTrue(any(x["source"]=="src/late-caller.cjs" and x["target"]=="src/late.cjs" and x["binding_resolution"]=="direct_require_member_syntax" for x in r["symbol_references"]))

    def test_large_impact_compact_result_respects_requested_cap(self):
        holder, root = self._repo()
        self.addCleanup(holder.cleanup)
        for index in range(500):
            (root / "src" / f"module_{index:04d}_implementation_example.py").write_text(
                "def example():\n    return None\n", encoding="utf-8"
            )
        subprocess.run(["git", "add", "."], cwd=root, check=True)
        subprocess.run(["git", "commit", "-qm", "large impact fixture"], cwd=root, check=True)

        for limit in (2_000, 12_000):
            result = build_repo_map(root, query="example", max_chars=limit)
            encoded = json.dumps(result, ensure_ascii=False, separators=(",", ":"))
            self.assertLessEqual(len(encoded), limit)
            self.assertTrue(result["truncated"])
            if "impact_counts" in result:
                self.assertEqual(result["impact_counts"]["matched"], 500)
            else:
                self.assertLessEqual(len(result["impact"]["matched"]), 96)
        long_query = build_repo_map(root, query="x" * 10_000, max_chars=2_000)
        long_encoded = json.dumps(long_query, ensure_ascii=False, separators=(",", ":"))
        self.assertLessEqual(len(long_encoded), 2_000)
        self.assertTrue(long_query["query_truncated"])


    def test_output_is_bounded(self):
        holder, root = self._repo()
        self.addCleanup(holder.cleanup)
        result = build_repo_map(root, max_chars=2000)
        self.assertLessEqual(len(json.dumps(result, ensure_ascii=False, separators=(",", ":"))), 2000)
        self.assertIn("schema", result)


if __name__ == "__main__":
    unittest.main()

