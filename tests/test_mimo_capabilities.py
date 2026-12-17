import tempfile
import unittest
from pathlib import Path

from runtime.mimo_capabilities import (
    CapabilityCatalog,
    MAX_CONTENT_CHARS,
    MIMOCODE_REVISION,
    SUPERPOWERS_REVISION,
    capability_search_payload,
)


class CapabilityCatalogTests(unittest.TestCase):
    def test_search_payload_preserves_results_and_adds_optional_load_handoff(self):
        result = capability_search_payload([{
            "capability_id": "test-and-verify",
            "name": "test-and-verify",
            "revision": MIMOCODE_REVISION,
            "description": "bounded verification",
        }])
        self.assertEqual(result["status"], "matched")
        self.assertEqual(result["results"][0]["name"], "test-and-verify")
        self.assertEqual(result["recommended_load"], {
            "tool": "skill_load",
            "name": "test-and-verify",
            "revision": MIMOCODE_REVISION,
            "instruction": "Load this selected capability only if it matches the task.",
        })

    def test_search_payload_does_not_invent_load_for_empty_results(self):
        result = capability_search_payload([])
        self.assertEqual(result["status"], "no_match")
        self.assertNotIn("recommended_load", result)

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

    def test_metadata_collision_and_versioned_pages(self):
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root) / "skills" / "local-check"
            folder.mkdir(parents=True)
            source = folder / "SKILL.md"
            body = "name: local-check\ndescription: Check local repository contracts\n\n" + "x" * 20000
            source.write_text(body)
            duplicate = Path(root) / "skills" / "repository-debug"
            duplicate.mkdir()
            (duplicate / "SKILL.md").write_text("name: repository-debug\ndescription: collision\n")
            catalog = CapabilityCatalog(root)
            self.assertIn("repository-debug", catalog.collisions)
            self.assertEqual(catalog.load("repository-debug").revision, MIMOCODE_REVISION)
            first = catalog.load("local-check")
            self.assertTrue(first.revision.startswith("sha256:"))
            self.assertEqual(first.total_chars, len(body))
            parts = [first.content]
            page = first
            while page.next_offset is not None:
                page = catalog.load("local-check", page.next_offset, first.revision)
                parts.append(page.content)
            self.assertEqual("".join(parts), body)
            source.write_text(body + "changed")
            self.assertIsNone(catalog.load("local-check", first.next_offset, first.revision))
            self.assertNotEqual(catalog.load("local-check").revision, first.revision)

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

    def test_adopted_debug_guidance_and_provenance(self):
        with tempfile.TemporaryDirectory() as root:
            catalog = CapabilityCatalog(root)
            for name in ("repository-debug", "root-cause-analysis"):
                item = catalog.load(name)
                self.assertIn("recent", item.content)
                self.assertIn("boundary", item.content) if name == "repository-debug" else self.assertIn("boundaries", item.content)
                self.assertIn("systematic-debugging@522986dabe61efd8bee711a6ffe30df679cf6195", item.source)
            item = catalog.load("test-and-verify")
            self.assertIn("exit code", item.content)
            self.assertIn("failure count", item.content)
            self.assertIn("verification-before-completion@522986dabe61efd8bee711a6ffe30df679cf6195", item.source)


    def test_fixed_public_skill_body_is_selected_and_paged(self):
        with tempfile.TemporaryDirectory() as root:
            public_root = Path(__file__).parents[1] / "runtime" / "vendor" / "skills"
            catalog = CapabilityCatalog(root, public_roots=(public_root,))
            result = catalog.search("systematic debugging")
            self.assertEqual(result[0]["name"], "systematic-debugging")
            failure = catalog.search("failing assertion")
            self.assertEqual(failure[0]["name"], "root-cause-analysis")
            self.assertIn("systematic-debugging", [row["name"] for row in failure])
            self.assertNotEqual(failure[0]["name"], "verification-before-completion")
            observed = catalog.search("AssertionError expected p30")
            self.assertIn(observed[0]["name"], {"root-cause-analysis", "systematic-debugging", "repository-debug"})
            self.assertIn(SUPERPOWERS_REVISION, result[0]["source"])
            item = catalog.load("systematic-debugging")
            self.assertIsNotNone(item)
            self.assertIn("NO FIXES WITHOUT ROOT CAUSE INVESTIGATION FIRST", item.content)
            self.assertTrue(item.path.startswith(str(public_root)))
            self.assertTrue(item.revision.startswith("sha256:"))
            self.assertEqual(item.skill_files, ())

    def test_search_revision_is_accepted_for_first_public_load(self):
        with tempfile.TemporaryDirectory() as root:
            public_root = Path(__file__).parents[1] / "runtime" / "vendor" / "skills"
            catalog = CapabilityCatalog(root, public_roots=(public_root,))
            result = catalog.search("systematic debugging")
            item = catalog.load(result[0]["name"], revision=result[0]["revision"])
            self.assertIsNotNone(item)
            self.assertTrue(item.revision.startswith("sha256:"))
            self.assertIsNone(catalog.load(result[0]["name"], offset=1, revision=result[0]["revision"]))
            paged = catalog.load(item.name, offset=1, revision=item.revision)
            self.assertIsNotNone(paged)

    def test_workspace_skill_load_exposes_bounded_related_files(self):
        with tempfile.TemporaryDirectory() as root:
            skill = Path(root) / ".agents" / "skills" / "local-check"
            (skill / "reference").mkdir(parents=True)
            (skill / "SKILL.md").write_text("name: local-check\ndescription: Check files\n\nbody", encoding="utf-8")
            (skill / "reference" / "guide.md").write_text("guide", encoding="utf-8")
            item = CapabilityCatalog(root).load("local-check")
            self.assertIsNotNone(item)
            self.assertEqual(item.skill_files, (str((skill / "reference" / "guide.md").resolve()),))

    def test_fixed_superpowers_reference_is_reachable_from_skill_load(self):
        with tempfile.TemporaryDirectory() as root:
            public_root = Path(__file__).parents[1] / "runtime" / "vendor" / "skills"
            item = CapabilityCatalog(root, public_roots=(public_root,)).load("test-driven-development")
            self.assertIsNotNone(item)
            self.assertTrue(any(path.endswith("writing-good-tests.md") for path in item.skill_files))

    def test_fixed_spec_kit_template_is_selected_and_reachable(self):
        with tempfile.TemporaryDirectory() as root:
            public_root = Path(__file__).parents[1] / "runtime" / "vendor" / "skills"
            catalog = CapabilityCatalog(root, public_roots=(public_root,))
            result = catalog.search("write a feature specification with user scenarios and measurable outcomes")
            self.assertEqual(result[0]["name"], "specification-first")
            item = catalog.load("specification-first")
            self.assertIsNotNone(item)
            self.assertIn("Spec Kit", item.description)
            self.assertTrue(any(path.endswith("templates/spec-template.md") for path in item.skill_files))

if __name__ == "__main__":
    unittest.main()
