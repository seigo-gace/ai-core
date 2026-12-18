import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

_PREFLIGHT = ROOT / "runtime" / "mimo_harness.stage2-preflight.py"
_spec = importlib.util.spec_from_file_location("mimo_harness_stage2_preflight", _PREFLIGHT)
assert _spec and _spec.loader
stage2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(stage2)

from runtime.mimo_capabilities import CapabilityCatalog, MAX_CONTENT_CHARS


class Stage2PreflightBoundsTests(unittest.TestCase):
    def test_compaction_retry_includes_mimo_context_insufficient(self):
        self.assertIn("MIMO_CONTEXT_INSUFFICIENT", stage2.COMPACTION_RETRY_CODES)
        self.assertTrue(stage2._is_compaction_retryable("MIMO_CONTEXT_INSUFFICIENT"))

    def test_skill_load_page_respects_stage2_budget(self):
        with tempfile.TemporaryDirectory() as root:
            skill = Path(root) / ".agents" / "skills" / "large-skill"
            skill.mkdir(parents=True)
            (skill / "SKILL.md").write_text(
                "name: large-skill\ndescription: big\n\n" + ("x" * 20_000),
                encoding="utf-8",
            )
            catalog = CapabilityCatalog(root)
            item = catalog.load("large-skill", max_content_chars=stage2.STAGE2_SKILL_LOAD_PAGE_CHARS)
            self.assertIsNotNone(item)
            self.assertLessEqual(len(item.content), stage2.STAGE2_SKILL_LOAD_PAGE_CHARS)
            self.assertIsNotNone(item.next_offset)
            payload = {
                "schema": "ai-core.mimo-capability/v1",
                "name": item.name,
                "description": item.description,
                "source": item.source,
                "revision": item.revision,
                "content": item.content,
                "total_chars": item.total_chars,
                "next_offset": item.next_offset,
                "skill_files": [],
            }
            encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode()
            self.assertLessEqual(len(encoded), stage2.STAGE2_TOOL_OBSERVATION_MAX_BYTES)

    def test_catalog_default_page_unchanged_without_override(self):
        self.assertEqual(stage2.STAGE2_SKILL_LOAD_PAGE_CHARS, 3_200)
        self.assertGreater(MAX_CONTENT_CHARS, stage2.STAGE2_SKILL_LOAD_PAGE_CHARS)

    def test_grep_archive_bounds_model_visible_output(self):
        from types import SimpleNamespace
        from mimoagent.tools.base import ToolOutput

        with tempfile.TemporaryDirectory() as root:
            archive = stage2._BashObservationArchive(
                Path(root),
                preview_bytes=stage2.STAGE2_NATIVE_GREP_PREVIEW_BYTES,
            )
            grep_tool = SimpleNamespace(
                execute=lambda params, context=None: ToolOutput(
                    output="line\n" * 2_000,
                    success=True,
                    metadata={"matches": 2000},
                )
            )
            agent = SimpleNamespace(
                tool_registry=SimpleNamespace(get=lambda name: grep_tool if name == "grep" else None)
            )
            stage2._install_grep_observation_archive(agent, archive)
            tool = grep_tool
            out = tool.execute(
                {"pattern": "skill_search", "path": "/workspace"},
                {"env": SimpleNamespace(cwd="/workspace")},
            )
            self.assertLess(len(out.output.encode()), stage2.STAGE2_TOOL_OBSERVATION_MAX_BYTES)
            self.assertIn("native bash observation", out.output)


if __name__ == "__main__":
    unittest.main()