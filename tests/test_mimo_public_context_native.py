"""Existing pinned tool registry and native exact read, no model or remote action."""
import json
import os
from pathlib import Path
import tempfile
import unittest

from runtime.mimo_public_context import estimate_tokens


@unittest.skipUnless(os.environ.get("MIMO_BUDGETED_READ_NATIVE_FIXTURE") == "1", "isolated /workspace native-tool fixture only")
class NativeBudgetedReadTests(unittest.TestCase):
    def test_registered_tool_respects_text_bound_and_native_line_retrieval(self):
        from runtime.mimo_harness import _register_capability_tools
        from mimoagent.tools import mimocode as mimo_tools, ToolException
        from mimoagent.tools.mimocode.read import ReadTool
        from mimoagent.environments.local import LocalEnvironment

        self.assertIn("read_budgeted", _register_capability_tools())
        tool = mimo_tools.MIMOCODE_TOOL_CLASSES["read_budgeted"]({})
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            root = Path(directory).resolve()
            self.assertIn(Path("/workspace"), root.parents)
            path = root / "large.md"
            structural = "# Complete design\n" + "".join(
                f"## Section {i:03d} {'long structure '*6}\n- See reference-{i:03d}.md (42 lines)\nbody-{i:03d}\n"
                for i in range(60))
            path.write_text(structural, encoding="utf-8")
            result = json.loads(tool.execute({"file_path": str(path), "budget_tokens": 80}).output)
            print("NATIVE_BUDGETED_READ", json.dumps({"requested": 80, "returned_text_estimate": estimate_tokens(result["text"]), "truncated": result["truncated"]}))
            self.assertLessEqual(estimate_tokens(result["text"]), 80)
            self.assertTrue(result["truncated"])
            self.assertEqual(result["native_read"]["arguments"]["offset"], 1)
            self.assertEqual(result["native_read"]["offset_unit"], "LINE_1_INDEXED")
            self.assertEqual(path.read_text(encoding="utf-8"), structural)
            # Plain prefix must resume at the first not-fully-preserved line
            # (or overlap one), never treat character count as line offset.
            plain = "".join(f"line-{i:02d} {'source-content '*4}\n" for i in range(1, 25))
            path.write_text(plain, encoding="utf-8")
            output = json.loads(tool.execute({"file_path": str(path), "budget_tokens": 64, "section_aware": False}).output)
            self.assertLessEqual(estimate_tokens(output["text"]), 64)
            self.assertTrue(output["truncated"])
            native = output["native_read"]
            self.assertEqual(native["tool"], "read")
            self.assertEqual(native["offset_unit"], "LINE_1_INDEXED")
            offset = native["arguments"]["offset"]
            self.assertGreaterEqual(offset, 1)
            self.assertLess(offset, len(plain.splitlines()))
            for earlier in plain.splitlines()[:offset-1]:
                self.assertIn(earlier, output["text"])
            # Execute ONLY the pinned public read's fixed file/line commands on
            # this temporary fixture through its existing isolated local env.
            exact = ReadTool({}).execute({**native["arguments"], "limit": 2},
                {"env": LocalEnvironment(cwd=str(root), timeout=5)})
            self.assertTrue(exact.success, exact.output)
            self.assertIn(plain.splitlines()[offset-1], exact.output)
            self.assertEqual(path.read_text(encoding="utf-8"), plain)
            self.assertEqual(tool.get_function_parameters()["properties"]["budget_tokens"]["maximum"], 2048)
            for invalid in (2049, True, "64", 64.5):
                with self.subTest(invalid=invalid), self.assertRaises(ToolException):
                    tool.execute({"file_path": str(path), "budget_tokens": invalid})
            print("NATIVE_READ_CONTINUATION", json.dumps({"estimate": estimate_tokens(output["text"]), "offset": offset, "exact_original_line_observed": True}))

    def test_native_line_continuation_with_crlf_and_bare_cr(self):
        from runtime.mimo_harness import _register_capability_tools
        from mimoagent.tools import mimocode as mimo_tools
        from mimoagent.tools.mimocode.read import ReadTool
        from mimoagent.environments.local import LocalEnvironment

        _register_capability_tools()
        tool = mimo_tools.MIMOCODE_TOOL_CLASSES["read_budgeted"]({})
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            root = Path(directory).resolve()
            self.assertIn(Path("/workspace"), root.parents)
            path = root / "newlines.txt"
            for name, raw, expected_offset, expected_text in (
                ("cr_only", b"first\rsecond\r" + b"x" * 300, 1, "first"),
                ("mixed", b"first\rsecond\nthird\r" + b"x" * 300, 1, "first"),
                ("crlf", b"first\r\nsecond\r\nthird\r\n" + b"x" * 300, 4, "x" * 40),
            ):
                with self.subTest(newlines=name):
                    path.write_bytes(raw)
                    result = json.loads(tool.execute({"file_path": str(path), "budget_tokens": 32, "section_aware": False}).output)
                    offset = result["native_read"]["arguments"]["offset"]
                    # The actual native read uses LF-delimited ranges. Even
                    # where it renders bare CR as extra display lines, we
                    # cannot use these as source offsets.
                    exact = ReadTool({}).execute({**result["native_read"]["arguments"], "limit": 2},
                        {"env": LocalEnvironment(cwd=str(root), timeout=5)})
                    print("NATIVE_NEWLINE_CONTINUATION", json.dumps({"case": name, "offset": offset, "expected": expected_offset, "success": exact.success}))
                    self.assertEqual(offset, expected_offset)
                    self.assertTrue(exact.success, exact.output)
                    self.assertIn(expected_text, exact.output)
                    self.assertTrue(result["truncated"])
                    self.assertLessEqual(estimate_tokens(result["text"]), 32)
                    self.assertEqual(path.read_bytes(), raw)
