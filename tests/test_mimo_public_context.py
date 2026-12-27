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
            self.assertEqual(result["native_read"]["arguments"], {"file_path": str(path.resolve()), "offset": 1})
            self.assertEqual(result["native_read"]["offset_unit"], "LINE_1_INDEXED")
            self.assertLessEqual(estimate_tokens(result["text"]), 80)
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

    def test_later_structure_is_reserved_before_earlier_body(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "design.md"
            text = "# Design\n## First\n- See first.md (12 lines)\n" + "first detail " * 200 + "\n## Second\n- See second.md (34 lines)\n" + "second detail " * 200
            path.write_text(text, encoding="utf-8")
            result = read_budgeted(path, 96, workspace=directory)
            self.assertTrue(result["truncated"])
            for line in ("## First", "## Second", "- See first.md (12 lines)", "- See second.md (34 lines)"):
                self.assertIn(line, result["text"])
            self.assertLessEqual(estimate_tokens(result["text"]), 96)
            self.assertEqual(result["native_read"]["arguments"]["offset"], 1)
            self.assertEqual(path.read_text(encoding="utf-8"), text)

    def test_oversized_structure_and_tiny_unicode_budget_are_explicit(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "design.md"
            text = "".join(f"## 要件{i:03d} " + "詳細" * 30 + "\n- See r{i:03d}.md (12 lines)\n" for i in range(200))
            path.write_text(text, encoding="utf-8")
            for budget in (1, 16, 80, 2048):
                with self.subTest(budget=budget):
                    result = read_budgeted(path, budget, workspace=directory)
                    self.assertTrue(result["truncated"])
                    self.assertLessEqual(len(result["text"]), budget * 4)
                    self.assertLessEqual(estimate_tokens(result["text"]), budget)
                    self.assertEqual(result["native_read"]["arguments"]["offset"], 1)
                    self.assertEqual(result["native_read"]["arguments"]["file_path"], str(path.resolve()))
            self.assertEqual(path.read_text(encoding="utf-8"), text)

    def test_plain_continuation_cannot_skip_partial_line(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "source.txt"
            text = "line-one " * 100 + "\nnext line\nlast line"
            path.write_text(text, encoding="utf-8")
            result = read_budgeted(path, 64, workspace=directory, section_aware=False)
            self.assertTrue(result["truncated"])
            self.assertEqual(result["native_read"]["arguments"]["offset"], 1)
            self.assertLessEqual(len(result["text"]), 64 * 4)
            self.assertEqual(path.read_text(encoding="utf-8"), text)

    def test_plain_projection_newline_offsets_preserve_normalized_display(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "source.txt"
            for raw, expected in (
                (b"first\rsecond\r" + b"x" * 300, 1),
                (b"first\rsecond\nthird\r" + b"x" * 300, 1),
                (b"first\r\nsecond\r\nthird\r\n" + b"x" * 300, 4),
            ):
                path.write_bytes(raw)
                result = read_budgeted(path, 32, workspace=directory, section_aware=False)
                self.assertEqual(result["native_read"]["arguments"]["offset"], expected)
                self.assertTrue(result["truncated"])
                self.assertIn("first\nsecond\n", result["text"])
                self.assertEqual(path.read_bytes(), raw)

    def test_workspace_escape_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory, tempfile.TemporaryDirectory() as outside:
            outside_path = Path(outside) / "secret.txt"
            outside_path.write_text("secret", encoding="utf-8")
            with self.assertRaises(ValueError):
                read_budgeted(outside_path, 64, workspace=directory)


if __name__ == "__main__":
    unittest.main()
