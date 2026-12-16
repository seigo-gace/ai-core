import tempfile
import unittest
from pathlib import Path

from runtime.mimo_public_context import MIMOCODE_REVISION, estimate_tokens, read_budgeted


class PublicBudgetedReadTests(unittest.TestCase):
    def test_under_budget_preserves_exact_text_and_provenance(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "short.md"
            path.write_text("## Overview\nsmall", encoding="utf-8")
            result = read_budgeted(path, 100, workspace=directory)
            self.assertFalse(result["truncated"])
            self.assertEqual(result["text"], "## Overview\nsmall")
            self.assertEqual(result["asset"]["revision"], MIMOCODE_REVISION)

    def test_section_aware_projection_keeps_structure_and_index_lines(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "design.md"
            path.write_text(
                "# Design\nintro\n## API\n_critical_\n- See api.md (12 lines)\n" + "body " * 400,
                encoding="utf-8",
            )
            result = read_budgeted(path, 80, workspace=directory, section_aware=True)
            self.assertTrue(result["truncated"])
            self.assertIn("## API", result["text"])
            self.assertIn("- See api.md (12 lines)", result["text"])
            self.assertIn("read(\"", result["text"])
            self.assertGreater(result["total_tokens"], 80)

    def test_plain_projection_is_bounded_and_reports_total(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "source.txt"
            text = "0123456789\n" * 400
            path.write_text(text, encoding="utf-8")
            result = read_budgeted(path, 64, workspace=directory, section_aware=False)
            self.assertTrue(result["truncated"])
            self.assertLess(len(result["text"]), len(text))
            self.assertEqual(result["total_tokens"], estimate_tokens(text))

    def test_workspace_escape_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory, tempfile.TemporaryDirectory() as outside:
            outside_path = Path(outside) / "secret.txt"
            outside_path.write_text("secret", encoding="utf-8")
            with self.assertRaises(ValueError):
                read_budgeted(outside_path, 64, workspace=directory)


if __name__ == "__main__":
    unittest.main()
