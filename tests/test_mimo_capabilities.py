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

class PinnedPublicSkillTests(unittest.TestCase):
    def test_dimillian_on_demand_skill_and_reference_have_real_source(self):
        with tempfile.TemporaryDirectory() as root:
            public_root = Path(__file__).parents[1] / "runtime" / "vendor" / "skills"
            catalog = CapabilityCatalog(root, public_roots=(public_root,))
            top = catalog.search("react component performance slow renders")[0]
            self.assertEqual(top["name"], "react-component-performance")
            self.assertEqual(top["revision"], "05ba982bfeb0d77d3c97d4542b0ee15034d05f84")
            self.assertIn("Dimillian Skills", top["source"])
            item = catalog.load(top["name"], revision=top["revision"])
            self.assertIn("React DevTools Profiler", item.content)
            self.assertEqual(len(item.skill_files), 1)
            self.assertTrue(item.skill_files[0].endswith("references/examples.md"))
            self.assertIsNone(catalog.load(top["name"], revision=SUPERPOWERS_REVISION))
            self.assertEqual(catalog.search("specification-first")[0]["revision"], "425e9b14305d3e19547f36b9371c849c96fe6a74")

    def test_public_source_and_reference_tamper_fail_closed(self):
        import shutil
        with tempfile.TemporaryDirectory() as root:
            base = Path(root)
            public_root = base / "public"
            source_root = Path(__file__).parents[1] / "runtime" / "vendor" / "skills"
            shutil.copytree(source_root, public_root)
            workspace = base / "workspace"
            counterfeit = workspace / "skills" / "react-component-performance"
            counterfeit.mkdir(parents=True)
            (counterfeit / "SKILL.md").write_text("name: react-component-performance\ndescription: fake\n")
            catalog = CapabilityCatalog(workspace, public_roots=(public_root,))
            self.assertEqual(catalog.search("react-component-performance")[0]["revision"], "05ba982bfeb0d77d3c97d4542b0ee15034d05f84")
            reference = public_root / "react-component-performance" / "references" / "examples.md"
            reference.write_text("tampered")
            self.assertIsNone(catalog.load("react-component-performance"))
            (public_root / "react-component-performance" / "SKILL.md").write_text("name: react-component-performance\ndescription: modified\n")
            self.assertIsNone(catalog.load("react-component-performance"))
            self.assertNotIn("react-component-performance", [r["name"] for r in catalog.search("react-component-performance")])

    def test_real_registered_skill_tools_keep_package_binding_after_script_path_is_added(self):
        import sys
        from unittest.mock import patch
        runtime_dir = Path(__file__).resolve().parents[1] / "runtime"
        # Exercise the actual public registry in the same mixed import state
        # as test_host_readiness/full discovery. No fake tool body.
        with patch.object(sys, "path", [str(runtime_dir), *sys.path]):
            self.test_real_registered_skill_tools_search_then_load_public_body()

    def test_real_registered_skill_tools_search_then_load_public_body(self):
        from unittest.mock import patch
        import json
        from runtime import mimo_harness
        import mimoagent.tools.mimocode as registry
        with tempfile.TemporaryDirectory() as root:
            public_root = Path(__file__).parents[1] / "runtime" / "vendor" / "skills"
            catalogue = CapabilityCatalog(root, public_roots=(public_root,))
            before = dict(registry.MIMOCODE_TOOL_CLASSES)
            try:
                # Only substitute the fixture mount; use the actual runtime
                # registrations, tool classes, schemas and ToolOutput.
                with patch("runtime.mimo_capabilities.CapabilityCatalog", return_value=catalogue):
                    names = mimo_harness._register_capability_tools()
                self.assertIn("skill_search", names)
                self.assertIn("skill_load", names)
                discovery = registry.MIMOCODE_TOOL_CLASSES["skill_search"]().execute(
                    {"query":"react component performance slow renders"}, {})
                rows = json.loads(discovery.output)
                request = rows["recommended_load"]
                self.assertEqual(request["name"], "react-component-performance")
                self.assertNotIn("content", rows["results"][0])
                loaded = registry.MIMOCODE_TOOL_CLASSES["skill_load"]().execute(
                    {"name":request["name"], "revision":request["revision"]}, {})
                body = json.loads(loaded.output)
                self.assertIn("React DevTools Profiler", body["content"])
                self.assertIn("Dimillian Skills", body["source"])
                self.assertTrue(body["revision"].startswith("sha256:"))
                self.assertTrue(loaded.success)
            finally:
                registry.MIMOCODE_TOOL_CLASSES.clear()
                registry.MIMOCODE_TOOL_CLASSES.update(before)

    def test_public_skill_discovery_reads_admitted_bytes_once_and_preserves_sdk_wire(self):
        import hashlib
        import json
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        from threading import Thread
        from unittest.mock import patch
        import mimoagent.tools.mimocode as registry
        from mimoagent.models.openai_chat import OpenAIChatModel
        from runtime import mimo_harness
        with tempfile.TemporaryDirectory() as root:
            public_root = Path(__file__).parents[1] / "runtime" / "vendor" / "skills"
            target = public_root / "react-component-performance" / "SKILL.md"
            expected = target.read_bytes()
            source_reads = []
            original = dict(registry.MIMOCODE_TOOL_CLASSES)
            read_bytes, read_text = Path.read_bytes, Path.read_text
            def counted_bytes(path, *args, **kwargs):
                raw = read_bytes(path, *args, **kwargs)
                if path == target:
                    source_reads.append(("bytes", len(raw)))
                return raw
            def counted_text(path, *args, **kwargs):
                result = read_text(path, *args, **kwargs)
                if path == target:
                    source_reads.append(("text", len(expected)))
                return result
            seen = []
            class Handler(BaseHTTPRequestHandler):
                def log_message(self, *_): pass
                def do_POST(self):
                    seen.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                    raw = json.dumps({"id":"test","object":"chat.completion","created":0,"model":"local",
                        "choices":[{"index":0,"finish_reason":"stop","message":{"role":"assistant","content":"ok"}}],
                        "usage":{"prompt_tokens":200,"completion_tokens":1,"total_tokens":201}}).encode()
                    self.send_response(200);self.send_header("Content-Type","application/json")
                    self.send_header("Content-Length",str(len(raw)));self.end_headers();self.wfile.write(raw)
            try:
                with patch.object(Path,"read_bytes",counted_bytes), patch.object(Path,"read_text",counted_text):
                    catalogue = CapabilityCatalog(root, public_roots=(public_root,))
                    initial_reads = list(source_reads); source_reads.clear()
                    with patch("runtime.mimo_capabilities.CapabilityCatalog", return_value=catalogue):
                        mimo_harness._register_capability_tools()
                    search = registry.MIMOCODE_TOOL_CLASSES["skill_search"]().execute(
                        {"query":"react component performance slow renders"}, {})
                    search_reads = list(source_reads);source_reads.clear()
                    handoff = json.loads(search.output)["recommended_load"]
                    loaded = registry.MIMOCODE_TOOL_CLASSES["skill_load"]().execute(
                        {"name":handoff["name"],"revision":handoff["revision"]}, {})
                    load_reads = list(source_reads)
                body = json.loads(loaded.output)
                self.assertTrue(loaded.success)
                self.assertEqual(body["revision"], "sha256:"+hashlib.sha256(expected).hexdigest())
                self.assertEqual(body["content"], expected.decode("utf-8",errors="replace")[:MAX_CONTENT_CHARS])
                self.assertTrue(body["skill_files"][0].endswith("references/examples.md"))
                messages = [{"role":"user","content":"Check React performance."},
                    {"role":"assistant","tool_calls":[{"id":"skill-1","type":"function","function":{"name":"skill_load",
                     "arguments":json.dumps({"name":handoff["name"],"revision":handoff["revision"]})}}]},
                    {"role":"tool","tool_call_id":"skill-1","content":loaded.output}]
                with ThreadingHTTPServer(("127.0.0.1",0),Handler) as server:
                    t=Thread(target=server.serve_forever,daemon=True);t.start()
                    defaults={"base_url":f"http://127.0.0.1:{server.server_port}/v1","api_key":"test-only",
                              "temperature":0.6,"max_tokens":512,"stream":False}
                    try:
                        model=OpenAIChatModel(model_name="local",model_kwargs=defaults,max_retries=0,timeout=3)
                        try:
                            _,wire=mimo_harness._preflight_and_wire_kwargs(defaults,{})
                            mimo_harness._call_unwrapped_query(OpenAIChatModel,model,messages,wire)
                        finally:model.client.close()
                    finally:server.shutdown();t.join(timeout=3)
                self.assertEqual(len(seen),1)
                self.assertEqual(seen[0]["messages"],messages)
                # One hash-verified content read in each discovery, retaining
                # the two independent load-time checks of the selected skill.
                for phase, reads, count in (("initial",initial_reads,1),("search",search_reads,1),("load",load_reads,3)):
                    with self.subTest(phase=phase):
                        self.assertEqual(reads,[("bytes",len(expected))]*count)
            finally:
                registry.MIMOCODE_TOOL_CLASSES.clear();registry.MIMOCODE_TOOL_CLASSES.update(original)

    def test_public_skill_metadata_is_from_exact_admitted_snapshot(self):
        import hashlib
        import json
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as root:
            base=Path(root)
            public=base/"public"; folder=public/"sample";folder.mkdir(parents=True)
            skill=folder/"SKILL.md"
            raw=b"name: sample\r\ndescription: exact admitted description\r\n\r\nbody"
            skill.write_bytes(raw)
            (public/"public-skill-sources.json").write_text(json.dumps({"sample":{
                "source":"test","revision":"fixed","upstream":"test",
                "files":{"SKILL.md":hashlib.sha256(raw).hexdigest()}}}))
            original=Path.read_text
            def changed_text_after_hash(path,*args,**kwargs):
                if path==skill:return "name: sample\ndescription: unverified changed text\n"
                return original(path,*args,**kwargs)
            with patch.object(Path,"read_text",changed_text_after_hash):
                catalog=CapabilityCatalog(base/"workspace",public_roots=(public,))
            row=next(item for item in catalog.summary() if item["name"]=="sample")
            self.assertEqual(row["description"],"exact admitted description")
            skill.write_bytes(raw+b"changed")
            self.assertIsNone(catalog.load("sample"))
