"""Exact existing Gate HTTP/owner association regression. No Docker/model dispatch."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from urllib import request,error

from runtime import model_gate as gate
try:
    from runtime import model_gate_before as before
except ImportError:
    before = None
try:
    from runtime import model_gate_race_before as race_before
except ImportError:
    race_before = None

class OwnerCapacityTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.path = Path(self.dir.name)/"canonical.yml"
        self.capacity=14336;self.count=10000;self.events=[];self.slots=1
        outer=self
        class Backend(BaseHTTPRequestHandler):
            def log_message(self,*args): pass
            def send(self,data):
                wire=json.dumps(data).encode()
                self.send_response(200); self.send_header("Content-Length",str(len(wire)))
                self.end_headers();self.wfile.write(wire)
            def do_GET(self):
                outer.events.append((self.path,None))
                if self.path=="/props":
                    self.send({"default_generation_settings":{"n_ctx":outer.capacity},"total_slots":outer.slots,
                               "model_meta":{"n_ctx_train":262144}})
                elif self.path=="/health":self.send({"status":"ok"})
                else:self.send({})
            def do_POST(self):
                data=json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.events.append((self.path,data))
                if self.path=="/v1/chat/completions/input_tokens":
                    self.send({"input_tokens":outer.count})
                else:
                    raise AssertionError("GENERATION_FORBIDDEN_IN_FIXTURE")
        self.backend=self.server(Backend)
        self.model="mimo9b"
        self.policy={"models":{self.model:{"warm":True,"gate_port":18800}}}
        self.key="LOCAL_FIXTURE_ONLY_0123456789"
        self.port=self.backend.server_address[1]
    def server(self,handler):
        obj=ThreadingHTTPServer(("127.0.0.1",0),handler)
        t=threading.Thread(target=obj.serve_forever,daemon=True);t.start()
        def cleanup():obj.shutdown();obj.server_close();t.join(timeout=2)
        self.addCleanup(cleanup)
        return obj
    def setup_owner(self,mod=gate,loaded=14336,actual=14336,associated=True,flag="-c"):
        cfg={"services":{self.model:{"command":["-m","/models/fixture.gguf",flag,str(loaded),"--cache-ram","2048","-np","1"],"ports":[f"127.0.0.1:{self.port}:8080"],"mem_limit":"9g","cpus":6}}}
        self.path.write_text(json.dumps(cfg))
        specs=mod.model_specs_from_compose(self.path,self.policy)
        driver=mod.ExistingContainerDriver(self.path)
        command=["-m","/models/fixture.gguf",flag,str(actual),"--cache-ram","2048","-np","1"]
        record={"Name":"/ai-"+self.model,"Id":"a"*64,
                "Config":{"Cmd":command,"Labels":{"com.docker.compose.project":"ai-core","com.docker.compose.service":self.model,
                   "com.docker.compose.project.config_files":str(self.path.resolve()) if associated else str(self.path.with_name("canonical-host.yml"))}},
                "State":{"Running":True,"Pid":4123,"StartedAt":"2026-01-01T00:00:00Z","Health":{"Status":"healthy"}},
                "HostConfig":{"RestartPolicy":{"Name":"no"},"CgroupParent":"ai-core.slice","Memory":9*1024**3,
                  "NanoCpus":6*10**9,"PortBindings":{"8080/tcp":[{"HostIp":"127.0.0.1","HostPort":str(self.port)}]}}}
        driver._run=lambda *args: json.dumps([record]) if args==("inspect","ai-"+self.model) else self.fail("Unexpected Docker command")
        coord=mod.Coordinator(specs,driver,max_loaded=1,max_active=1)
        http=self.server(mod.make_handler(coord,self.model,self.key))
        self.base=f"http://127.0.0.1:{http.server_address[1]}"
        payload={"model":"/models/fixture.gguf","messages":[{"role":"user","content":"keep exact original fixture task"}],"max_tokens":4096,"stream":False}
        return record,coord,payload
    def call(self,payload,path="/v1/chat/completions/input_tokens"):
        req=request.Request(self.base+path,data=json.dumps(payload).encode(),headers={"Content-Type":"application/json","Authorization":"Bearer "+self.key,"X-AI-Core-Client":"mimo-harness"})
        try:r=request.urlopen(req,timeout=5)
        except error.HTTPError as exc:r=exc
        with r:
            h=r.headers.get("X-AI-Core-Context-Owner-Capacity")
            return r.code,json.load(r),json.loads(h) if h else None
    def check_no_generation(self,coord):
        self.assertEqual(coord.active[self.model],0)
        self.assertFalse(any(p=="/v1/chat/completions" for p,_ in self.events))
    def test_explicit_8_12_14_context_and_exact_headroom(self):
        for ctx in (8192,12288,14336):
            with self.subTest(ctx=ctx):
                self.capacity=ctx;self.count=ctx-4096-32
                rec,coord,body=self.setup_owner(loaded=ctx,actual=ctx)
                status,data,meta=self.call(body)
                self.assertEqual(status,200,data)
                self.assertEqual(data["context_tokens"],ctx)
                self.assertEqual(data["effective_max_tokens"],4096)
                self.assertEqual(meta["capacity_status"],"SOURCE_COMMAND_PROVIDER_MATCH")
                self.assertEqual(meta["provider_allocated_context_tokens"],ctx)
                self.assertEqual(meta["logical_context_tokens"],ctx)
                self.assertEqual(meta["source_bound_context_tokens"],ctx)
                self.assertEqual(meta["source_association"],"MATCH")
                self.assertEqual(meta["loaded_source_sha256"],hashlib.sha256(self.path.read_bytes()).hexdigest())
                self.assertEqual(meta["max_input_tokens_for_full_request"],self.count)
                self.assertTrue(meta["full_request_fits"])
                self.assertFalse(meta["resize_authorized"])
                self.assertFalse(meta["larger_capacity_qualified"])
                self.assertEqual(meta["trained_context_status"],"NOT_MEASURED_BY_PREFLIGHT")
                self.assertEqual(self.events[-1][0],"/v1/chat/completions/input_tokens")
                self.assertEqual(self.events[-1][1],body)
                self.assertNotIn(str(self.path),json.dumps(meta))
                self.check_no_generation(coord)
    def test_stale_embedded_source_preserves_actual_admission_unknown(self):
        self.capacity=14336;self.count=10000
        rec,coord,body=self.setup_owner(loaded=8192,actual=14336,associated=False)
        status,data,meta=self.call(body)
        self.assertEqual(status,200,data)
        self.assertEqual(data["context_tokens"],14336)
        self.assertEqual(meta["capacity_status"],"OBSERVED_PROVIDER_CONTEXT_OWNER_UNBOUND")
        self.assertEqual(meta["loaded_source_context_tokens"],8192)
        self.assertEqual(meta["runtime_command_context_tokens"],14336)
        self.assertEqual(meta["provider_allocated_context_tokens"],14336)
        self.assertIsNone(meta["source_bound_context_tokens"])
        self.assertIsNone(meta["loaded_source_sha256"])
        self.check_no_generation(coord)
    def test_actual_owner_command_mismatch_before_backend(self):
        rec,coord,body=self.setup_owner(loaded=12288,actual=14336)
        self.events.clear()
        status,data,meta=self.call(body)
        self.assertEqual((status,data["error"]["code"]),(409,"BACKEND_CONTEXT_OWNER_COMMAND_MISMATCH"))
        self.assertEqual(self.events,[]);self.assertIsNone(meta);self.check_no_generation(coord)
    def test_associated_provider_ctx_mismatch_before_token_count_or_generation(self):
        self.capacity=16384
        rec,coord,body=self.setup_owner(loaded=14336,actual=14336)
        for path in ("/v1/chat/completions/input_tokens","/v1/chat/completions"):
            self.events.clear()
            status,data,meta=self.call(body,path)
            self.assertEqual((status,data["error"]["code"]),(503,"LOCAL_CHAT_CONTEXT_OWNER_MISMATCH"))
            self.assertEqual(meta["capacity_status"],"OWNER_CONTEXT_MISMATCH")
            self.assertIsNone(meta["source_bound_context_tokens"])
            self.assertEqual(meta["provider_allocated_context_tokens"],16384)
            self.assertFalse(any(p=="/v1/chat/completions/input_tokens" for p,_ in self.events))
            self.check_no_generation(coord)
    def test_exact_source_changed_after_startup_fails(self):
        rec,coord,body=self.setup_owner()
        self.path.write_text(self.path.read_text()+"\n")
        self.events.clear()
        status,data,meta=self.call(body)
        self.assertEqual((status,data["error"]["code"]),(409,"BACKEND_CONTEXT_OWNER_SOURCE_CHANGED"))
        self.assertEqual(self.events,[]);self.check_no_generation(coord)
    def test_multi_slot_unverified_unchanged(self):
        self.slots=2
        rec,coord,body=self.setup_owner()
        status,data,meta=self.call(body)
        self.assertEqual((status,data["error"]["code"]),(503,"LOCAL_CHAT_CONTEXT_UNVERIFIED"))
        self.assertIsNone(meta);self.check_no_generation(coord)
    def test_flag_parser_does_not_guess_default_or_duplicates(self):
        for cmd in (["-c","0"],["--ctx-size","-1"],["-c"],["-c","8192","--ctx-size","14336"],[],["-c","true"]):
            with self.subTest(cmd=cmd):self.assertIsNone(gate.explicit_context_command_tokens(cmd))
        self.assertEqual(gate.explicit_context_command_tokens(["--ctx-size","14336"]),14336)
        self.assertEqual(gate.explicit_context_command_tokens(["--ctx-size=12288"]),12288)
        rec,coord,body=self.setup_owner()
        rec["Config"]["Cmd"]+=["--ctx-size","14336"]
        status,data,meta=self.call(body)
        self.assertEqual((status,data["error"]["code"]),(409,"BACKEND_CONTEXT_OWNER_COMMAND_MISMATCH"))
        self.check_no_generation(coord)
    def test_owner_bound_refusal_includes_exact_measured_arithmetic(self):
        self.capacity=14336;self.count=14100
        rec,coord,body=self.setup_owner()
        status,data,meta=self.call(body)
        self.assertEqual((status,data["error"]["code"]),(422,"LOCAL_CHAT_CONTEXT_INSUFFICIENT"))
        self.assertEqual(meta["input_tokens"],14100)
        self.assertEqual(meta["output_tokens_available"],204)
        self.assertEqual(meta["effective_max_tokens"],0)
        self.assertFalse(meta["full_request_fits"])
        self.assertEqual(meta["input_reduction_required_tokens"],3892)
        self.check_no_generation(coord)
    def race_status_inspect_during_admitted_context(self,mod):
        self.capacity=16384
        rec,coord,body=self.setup_owner(mod=mod,loaded=14336,actual=14336)
        driver=coord.driver
        entered=threading.Event();resume=threading.Event();status_errors=[]
        original_read=Path.read_bytes
        def status_read(path):
            if threading.current_thread() is status_thread and path==self.path:
                entered.set()
                if not resume.wait(3):
                    raise AssertionError("STATUS_BARRIER_TIMEOUT")
            return original_read(path)
        def status_task():
            try:self.assertTrue(driver.running(coord.specs[self.model]))
            except BaseException as exc:status_errors.append(exc)
        status_thread=threading.Thread(target=status_task,daemon=True)
        reader=driver.context_owner_observation
        def race_reader(*args):
            # The prior implementation dropped its shared observation just
            # before this file read; status is physically concurrent with
            # the admitted lease, not a sequential imitation.
            status_thread.start()
            try:
                self.assertTrue(entered.wait(3))
                return reader(*args)
            finally:
                resume.set();status_thread.join(3)
        driver.context_owner_observation=race_reader
        try:
            with patch.object(Path,"read_bytes",status_read):
                result=self.call(body)
        finally:
            resume.set()
            if status_thread.ident is not None:status_thread.join(3)
        self.assertFalse(status_thread.is_alive())
        self.assertEqual(status_errors,[])
        self.check_no_generation(coord)
        return result
    def test_concurrent_status_inspect_cannot_erase_admitted_owner(self):
        status,data,meta=self.race_status_inspect_during_admitted_context(gate)
        self.assertEqual((status,data["error"]["code"]),(503,"LOCAL_CHAT_CONTEXT_OWNER_MISMATCH"))
        self.assertEqual(meta["source_association"],"MATCH")
        self.assertEqual(meta["capacity_status"],"OWNER_CONTEXT_MISMATCH")
        self.assertFalse(any(p=="/v1/chat/completions/input_tokens" for p,_ in self.events))
    @unittest.skipIf(race_before is None,"prior comparison module not present")
    def test_previous_shared_observation_race_reproduces_unsafe_admission(self):
        status,data,meta=self.race_status_inspect_during_admitted_context(race_before)
        self.assertEqual(status,200,data)
        self.assertEqual(meta["capacity_status"],"OBSERVED_PROVIDER_CONTEXT_OWNER_UNBOUND")
        self.assertTrue(any(p=="/v1/chat/completions/input_tokens" for p,_ in self.events))
    def test_source_changed_after_readiness_before_lease_receipt_fails(self):
        rec,coord,body=self.setup_owner()
        driver=coord.driver
        reader=driver.context_owner_observation
        original=self.path.read_bytes()
        def changed_source(*args):
            self.path.write_bytes(original+b"\\n")
            return reader(*args)
        driver.context_owner_observation=changed_source
        self.events.clear()
        status,data,meta=self.call(body)
        self.assertEqual((status,data["error"]["code"]),(409,"BACKEND_CONTEXT_OWNER_SOURCE_CHANGED"))
        self.assertEqual(self.events,[]);self.check_no_generation(coord)
        # No stale admission capture survives the failed lease. A later
        # independently admitted request must revalidate the restored source.
        driver.context_owner_observation=reader
        self.path.write_bytes(original)
        status,data,meta=self.call(body)
        self.assertEqual(status,200,data)
        self.assertEqual(meta["source_association"],"MATCH")
        self.check_no_generation(coord)
    def test_no_readiness_capture_does_not_downgrade_to_unknown(self):
        rec,coord,body=self.setup_owner()
        driver=coord.driver
        genuine=driver.running_for_admission
        driver.running_for_admission=lambda spec: True
        self.events.clear()
        status,data,meta=self.call(body)
        self.assertEqual((status,data["error"]["code"]),(503,"BACKEND_CONTEXT_OWNER_ADMISSION_UNVERIFIED"))
        self.assertEqual(self.events,[]);self.check_no_generation(coord)
        driver.running_for_admission=genuine
        status,data,meta=self.call(body)
        self.assertEqual(status,200,data)
        self.assertEqual(meta["source_association"],"MATCH")
        self.check_no_generation(coord)
    @unittest.skipIf(before is None,"baseline comparison module not present")
    def test_baseline_accepts_associated_provider_mismatch_without_owner_receipt(self):
        self.capacity=16384
        rec,coord,body=self.setup_owner(mod=before,loaded=14336,actual=14336)
        status,data,meta=self.call(body)
        self.assertEqual(status,200,data)
        self.assertEqual(data["context_tokens"],16384);self.assertIsNone(meta)
        self.check_no_generation(coord)

if __name__=="__main__":
    unittest.main(verbosity=2)
