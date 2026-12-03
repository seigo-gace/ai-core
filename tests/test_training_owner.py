"""Real local Unix RPC and OS child/lock lifecycle. No model/optimizer.
Resource limits are fixture-injected in the child, not actual cgroup admission.
"""
import hashlib,json,os,sys,tempfile,threading,time,unittest,urllib.request,urllib.error
from pathlib import Path
from http.server import ThreadingHTTPServer
from unittest.mock import patch
from runtime import training_owner as own,training_control as tc,training_writer as tw
from runtime.model_gate import AdmissionError,Coordinator,load_policy,DEFAULT_POLICY,make_handler,model_resource_lock
from runtime.run_teacher_sft_v1 import INITIAL_SFT_PARAMS

KEY="ISOLATED_TEST_GATE_KEY_ONLY"
class EmptyDriver:
    def running(self,spec):return False

def worker(generation):
    root=Path(os.environ["TEST_TRAINING_STATE"])
    a=tc.read_intent(tc.dispatch_path(root,generation))
    args=dict(request_id=a["request_id"],packet_digest=a["packet_digest"],run_id=a["run_id"],
              model=a["model"],binding_sha256=a["binding_sha256"],previous_generation=generation,
              recover=a["action"]=="recovery")
    tc.verify_dispatch(root,**args)
    # This child has no trainer imports/calls, model path or provider. Only the
    # real lease/fence and actual HTTP Gate readback execute. Synthetic resource
    # snapshot is confined to the test process.
    actual_live=tw.live_status
    with patch.object(tw,"live_status",side_effect=lambda port,key:actual_live(int(os.environ["TEST_GATE_PORT"]),key)), \
         patch.object(tw,"resource_snapshot",return_value={"high":34*tw.GIB,"current":0,"swap":0,"oom":0,"oom_kill":0,"host_available":48*tw.GIB}):
        try:
            with tw.acquire_training_writer(gate_state_dir=root,model=a["model"],api_key=KEY,run_id=a["run_id"],
                      binding_sha256=a["binding_sha256"],reservation_bytes=1024*1024,
                      recover=args["recover"],expected_previous_generation=generation) as w:
                tc.verify_dispatch(root,**args)
                until=time.monotonic()+12
                while time.monotonic()<until:
                    w.assert_current(w.record["writer_id"],w.record["epoch"])
                    time.sleep(.05)
                raise RuntimeError("CONTROL_TEST_DEADLINE")
        except AdmissionError as exc:
            if exc.code!="TRAINING_STOP_REQUESTED":raise

class OwnerIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(prefix="ai-core-owner-")
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.approvals=self.root/"approvals";self.approvals.mkdir(mode=0o700)
        self.reader=own.PrivateApprovalReader(self.approvals)
        policy=load_policy(DEFAULT_POLICY)
        specs={name:{"service":name,"model_id":name,"gate_port":x["gate_port"],"warm":False} for name,x in policy["models"].items()}
        self.coord=Coordinator(specs,EmptyDriver())
        self.coord.configure_recovery(self.root)
        self.client=own.connect_training_owner(self.root,str(os.geteuid()))
        self.gate=ThreadingHTTPServer(("127.0.0.1",0),make_handler(self.coord,"qwen35",KEY,training_owner=self.client))
        self.gt=threading.Thread(target=self.gate.serve_forever,daemon=True);self.gt.start()
        self.addCleanup(self.close_gate)
        env={**os.environ,"TEST_TRAINING_STATE":str(self.root),"TEST_GATE_PORT":str(self.gate.server_port),"PYTHONPATH":str(Path.cwd())}
        script=Path(__file__).resolve()
        self.dispatcher=own.ProcessDispatcher(self.root,[sys.executable,"-B",str(script),"--worker"],cwd=Path.cwd(),env=env,
             worker_identity=(script,hashlib.sha256(script.read_bytes()).hexdigest()))
        self.addCleanup(self.close_workers)
        self.owner=own.owner_server(self.root,os.geteuid(),self.reader,self.dispatcher)
        self.ot=threading.Thread(target=self.owner.serve_forever,daemon=True);self.ot.start()
        self.addCleanup(self.close_owner)

    def close_gate(self):
        self.gate.shutdown();self.gate.server_close();self.gt.join()
    def close_owner(self):
        self.owner.shutdown();self.owner.server_close();self.ot.join()
    def close_workers(self):
        for proc in self.dispatcher.children.values():
            if proc.poll() is None:proc.terminate()
            try:proc.wait(timeout=3)
            except Exception:proc.kill();proc.wait(timeout=3)
    def http(self,path,body=None,auth=True):
        h={"Authorization":"Bearer "+KEY} if auth else {}
        req=urllib.request.Request("http://127.0.0.1:%d/internal/training/"%self.gate.server_port+path,
                data=None if body is None else json.dumps(body).encode(),headers=h)
        try:
            with urllib.request.urlopen(req,timeout=8) as r:return r.status,json.load(r)
        except urllib.error.HTTPError as exc:return exc.code,json.load(exc)
    def approve(self,action,g,request_id,writer=None):
        req={"request_id":request_id,"run_id":"control-only-run","expected_generation":g,
             "packet_digest":"a"*64,"approval_digest":"b"*64}
        if writer is not None:req["writer_id"]=writer
        tc.reserve_intent(self.approvals/(request_id+".json"),{**req,"action":action,"model":"qwen35",
                         "binding_sha256":"c"*64,"expires_at":int(time.time())+90})
        return req
    def wait_state(self,state,g):
        until=time.monotonic()+8
        while time.monotonic()<until:
            code,v=self.http("status")
            if code==200 and v["writer"]["state"]==state and v["writer"]["record"]["epoch"]==g:
                if state!="STOPPED" or v["writer"]["kernel_lock"]=="SHARED_AVAILABLE":return v["writer"]
            time.sleep(.05)
        self.fail("writer state did not arrive: "+repr((state,g,code,v)))
    def test_actual_owner_start_status_stop_recovery(self):
        self.assertIsNone(own.connect_training_owner(self.root,None))
        self.assertEqual(self.http("status",auth=False)[0],401)
        req=self.approve("start",0,"start-1")
        self.assertEqual(self.http("start",{**req,"approval_digest":"d"*64})[0],403)
        code,ack=self.http("start",req);self.assertEqual(code,202,ack)
        self.assertEqual(ack["state"],"DISPATCH_ACKNOWLEDGED")
        first=self.wait_state("ACTIVE",1)
        self.assertEqual(first["kernel_lock"],"EXCLUSIVE_HELD")
        duplicate_code,duplicate=self.http("start",req)
        self.assertEqual(duplicate_code,429)
        self.assertEqual(duplicate["error"]["code"],"MODEL_RESOURCE_LEASE_BUSY")
        self.assertEqual(len(list(self.root.glob("training-owner-spawn-*.json"))),1)
        bad=self.approve("stop",1,"stale-stop","other-writer")
        self.assertEqual(self.http("stop",bad)[0],409)
        stop=self.approve("stop",1,"stop-1",first["record"]["writer_id"])
        self.assertEqual(self.http("stop",stop)[0],202)
        self.wait_state("STOPPED",1)
        recover=self.approve("recovery",1,"recover-1")
        self.assertEqual(self.http("recovery",recover)[0],202)
        second=self.wait_state("ACTIVE",2)
        self.assertNotEqual(first["record"]["writer_id"],second["record"]["writer_id"])
        self.assertEqual(self.http("stop",stop)[0],409)
        stop2=self.approve("stop",2,"stop-2",second["record"]["writer_id"])
        code,body=self.http("stop",stop2);self.assertEqual(code,202,body)
        self.wait_state("STOPPED",2)
        self.assertEqual(len(list(self.root.glob("training-owner-spawn-*.json"))),2)
        self.assertFalse(list(self.root.rglob("trained-receipt.json")))
    def test_worker_source_change_blocks_dispatch(self):
        script=self.root/"worker.py";script.write_text("raise RuntimeError('never execute')")
        dispatcher=own.ProcessDispatcher(self.root,[sys.executable,str(script)],cwd=self.root,env={},
                      worker_identity=(script,"0"*64))
        with self.assertRaisesRegex(AdmissionError,"WORKER_HASH_MISMATCH"):
            dispatcher({"expected_generation":0,"request_id":"bad"})
        self.assertFalse(dispatcher.children)
        self.assertFalse(list(self.root.glob("training-owner-launch-*.json")))

    def test_owner_absent_and_unapproved_formal_worker(self):
        with self.assertRaisesRegex(AdmissionError,"FORMAL_OWNER_NOT_CONNECTED"):
            own.execute_formal_worker(self.root,0,read_job=None,read_authorized_verified_batch=None,read_dev_holdout=None)
        self.assertEqual(INITIAL_SFT_PARAMS["max_length"],2048)
        self.assertEqual(INITIAL_SFT_PARAMS["accumulation"],4)
        self.assertFalse(list(self.root.glob("training-dispatch-*.json")))
if __name__=="__main__":
    if "--worker" in sys.argv:worker(int(sys.argv[sys.argv.index("--generation")+1]))
    else:unittest.main()


class OwnerImportPreflightTests(unittest.TestCase):
    def test_import_deadline_has_cpu_host_headroom_without_loading_weights(self):
        with patch.object(own.subprocess,"run") as run:
            own.preflight_training_imports(sys.executable)
        self.assertEqual(run.call_args.args[0],[sys.executable,"-B","-c","import torch,transformers,peft"])
        self.assertEqual(run.call_args.kwargs["timeout"],90)
        self.assertTrue(run.call_args.kwargs["check"])

    def test_timeout_and_actual_import_failure_are_distinct(self):
        for error,expected in (
                (own.subprocess.TimeoutExpired(["python"],90),"TRAINING_MODEL_OR_VENV_IMPORT_TIMEOUT"),
                (own.subprocess.CalledProcessError(1,["python"]),"TRAINING_MODEL_OR_VENV_UNAVAILABLE")):
            with patch.object(own.subprocess,"run",side_effect=error):
                with self.assertRaises(AdmissionError) as caught:
                    own.preflight_training_imports(sys.executable)
                self.assertEqual(caught.exception.code,expected)
