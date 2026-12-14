import tempfile
import unittest
from pathlib import Path

from runtime.mimo_capabilities import CapabilityCatalog, MAX_CONTENT_CHARS, MIMOCODE_REVISION


class CapabilityCatalogTests(unittest.TestCase):
    def test_exact_and_relevance_search_are_bounded(self):
        with tempfile.TemporaryDirectory() as root:
            catalog = CapabilityCatalog(root)
            exact = catalog.search("repository-debug")
            self.assertEqual(exact[0]["name"], "repository-debug")
            self.assertEqual(exact[0]["score"], 1.0)
            related = catalog.search("diagnose a regression and find the root cause")
            self.assertEqual(related[0]["name"], "root-cause-analysis")
            self.assertLessEqual(len(related), 4)

    def test_builtin_content_is_loaded_on_demand_with_revision(self):
        with tempfile.TemporaryDirectory() as root:
            item = CapabilityCatalog(root).load("test-and-verify")
            self.assertIsNotNone(item)
            self.assertEqual(item.revision, MIMOCODE_REVISION)
            self.assertIn("independent", item.content)

    def test_workspace_skill_is_discovered_and_bounded(self):
        with tempfile.TemporaryDirectory() as root:
            skill = Path(root) / ".agents" / "skills" / "local-check"
            skill.mkdir(parents=True)
            (skill / "SKILL.md").write_text(
                "name: local-check\ndescription: Check local repository contracts\n\n" + ("x" * 20_000),
                encoding="utf-8",
            )
            catalog = CapabilityCatalog(root)
            result = catalog.search("local repository contracts")
            self.assertEqual(result[0]["name"], "local-check")
            item = catalog.load("local-check")
            self.assertIsNotNone(item)
            self.assertEqual(item.source, "workspace SKILL.md")
            self.assertLessEqual(len(item.content), MAX_CONTENT_CHARS)
            self.assertTrue(item.path.startswith(str(Path(root))))


if __name__ == "__main__":
    unittest.main()
