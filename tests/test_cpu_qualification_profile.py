import contextlib,io,json,os,sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import yaml
from runtime import model_gate as g
from runtime.personal_inference_profile import personal_capacity_observation,personal_lease_conflict

ROOT=Path(__file__).resolve().parents[1]
ASSET=ROOT/"docs/candidates/contabo-personal-resource"
class Tests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.p=Path(self.tmp.name)
        self.cfg=yaml.safe_load((ASSET/"compose.runtime.contabo-8c.source-only.yml").read_text())
        self.pol=yaml.safe_load((ASSET/"model-policy.contabo-8c.normal-source-only.yaml").read_text())
        self.c=self.p/"compose.yml";self.policy=self.p/"policy.yml";self.parent=self.p/"ai-core.slice";self.parent.mkdir()
        for name,v in {"cpu.max":"800000 100000","cpuset.cpus.effective":"0-7","memory.high":str(34*2**30),"memory.max":str(36*2**30)}.items():(self.parent/name).write_text(v)
    def prepare(self,profile):
        self.pol["shared_parent_profile"]=profile
        limits=g.CONTABO_CPU_QUALIFICATIONS.get(profile,{"mimo9b":6,"deepseek4b":3,"qwen38":3,"dasd4b":3})
        for name,n in limits.items():
            s=self.cfg["services"][name];s["cpus"]=n;c=s["command"];c[c.index("-t")+1]=str(n)
        return self.read()
    def read(self):
        self.c.write_text(yaml.safe_dump(self.cfg));self.policy.write_text(yaml.safe_dump(self.pol))
        return g.model_specs_from_compose(self.c,g.load_policy(self.policy))
    def verify(self,s):return g.verify_parent_budget(s,self.pol,cgroup_root=self.p,control_group="/ai-core.slice")
    def test_distinct_profiles(self):
        for profile,limits in g.CONTABO_CPU_QUALIFICATIONS.items():
            specs=self.prepare(profile);self.assertEqual({k:v["cpu_limit"] for k,v in specs.items()},limits)
            self.assertEqual(self.verify(specs)["parent_cpu_cores"],8)
            obs=personal_capacity_observation(specs,max_resident=4,max_active=2)
            self.assertEqual(obs["active_cpu_upper_bound"],8)
            self.assertTrue(all("mimo9b" not in x or len(x)==1 for x in obs["permitted_active_sets"]))
            self.assertFalse(specs["dasd4b"]["warm"])
    def test_legacy_mimo8_denied(self):
        self.prepare(g.CONTABO_SHARED_PARENT_PROFILE);self.cfg["services"]["mimo9b"]["cpus"]=8
        with self.assertRaisesRegex(ValueError,"SHARED_CPU_LIMIT_MISMATCH"):self.read()
    def test_bad_cpu_and_threads(self):
        self.prepare(g.CONTABO_MIMO8_QUALIFICATION);self.cfg["services"]["mimo9b"]["cpus"]=7
        with self.assertRaisesRegex(ValueError,"SHARED_CPU_LIMIT_MISMATCH"):self.read()
        self.cfg["services"]["mimo9b"]["cpus"]=8;c=self.cfg["services"]["mimo9b"]["command"];c[c.index("-t")+1]="6"
        with self.assertRaisesRegex(ValueError,"THREAD_COMMAND"):self.read()
    def test_batch_override_denied(self):
        self.prepare(g.CONTABO_SMALL4_QUALIFICATION);self.cfg["services"]["qwen38"]["command"]+=["-tb","6"]
        with self.assertRaisesRegex(ValueError,"THREAD_COMMAND"):self.read()
    def test_parent_drift_denied(self):
        specs=self.prepare(g.CONTABO_MIMO8_QUALIFICATION);(self.parent/"cpu.max").write_text("600000 100000")
        with self.assertRaises(g.AdmissionError):self.verify(specs)
    def test_memory_drift_denied(self):
        specs=self.prepare(g.CONTABO_SMALL4_QUALIFICATION);(self.parent/"memory.high").write_text(str(35*2**30))
        with self.assertRaises(g.AdmissionError):self.verify(specs)
    def test_benchmark_mixing_denied(self):
        self.prepare(g.CONTABO_SMALL4_QUALIFICATION);self.pol["small_model_benchmark_max_requests"]=2
        with self.assertRaisesRegex(ValueError,"INVALID_SHARED_PARENT"):self.read()
    def test_qualification_serve_requires_flag_and_mount(self):
        self.prepare(g.CONTABO_MIMO8_QUALIFICATION)
        args=["--compose",str(self.c),"--policy",str(self.policy),"--serve","--exclusive-traffic","--state-dir",str(self.p)]
        for extra in ([],["--isolated-full-cpu-qualification"]):
            with contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit),patch.object(g,"run_servers",side_effect=AssertionError("dispatch forbidden")):g.main(args+extra)
    def test_old_serve_rejects_new_flag(self):
        self.prepare(g.CONTABO_SHARED_PARENT_PROFILE)
        with contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):g.main(["--compose",str(self.c),"--policy",str(self.policy),"--serve","--exclusive-traffic","--isolated-full-cpu-qualification"])
    def test_lease_exclusion(self):
        self.prepare(g.CONTABO_MIMO8_QUALIFICATION)
        self.assertEqual(personal_lease_conflict("mimo9b",["qwen38"],[],[]),"GLOBAL_CONCURRENCY_LIMIT")
        self.assertEqual(personal_lease_conflict("deepseek4b",["mimo9b"],[],[]),"GLOBAL_CONCURRENCY_LIMIT")
        self.assertIsNone(personal_lease_conflict("qwen38",["deepseek4b"],[],[]))
        self.assertEqual(personal_lease_conflict("dasd4b",["qwen38","deepseek4b"],[],[]),"GLOBAL_CONCURRENCY_LIMIT")
    def container(self,s):
        cmd=list(s["_cpu_qualification_command"])
        return {"Name":"/ai-"+s["service"],"Id":"a"*64,"Config":{"Cmd":cmd,"Labels":{"com.docker.compose.project":"ai-core","com.docker.compose.service":s["service"],"com.docker.compose.project.config_files":str(self.c)},"Env":[]},"HostConfig":{"RestartPolicy":{"Name":"no"},"CgroupParent":"ai-core.slice","Memory":s["memory_limit_bytes"],"MemorySwap":s["memory_limit_bytes"],"NanoCpus":int(s["cpu_limit"]*10**9),"CpusetCpus":"0-7","PortBindings":{}},"Mounts":[{"Type":"volume","Name":"ai-core-backend-bus","Destination":"/run/ai-core-backend"}],"State":{"Running":True,"Pid":123}}
    def test_actual_readback_and_negatives(self):
        s=self.prepare(g.CONTABO_MIMO8_QUALIFICATION)["mimo9b"];d=g.ExistingContainerDriver(self.c);record=self.container(s)
        with patch.object(d,"_run",return_value=json.dumps([record])):self.assertEqual(d._inspect(s)["Name"],"/ai-mimo9b")
        for field in ("cmd","label","env"):
            record=self.container(s)
            if field=="cmd":record["Config"]["Cmd"][record["Config"]["Cmd"].index("-t")+1]="6"
            if field=="label":record["Config"]["Labels"]["com.docker.compose.project.config_files"]="/stale.yml"
            if field=="env":record["Config"]["Env"]=["LLAMA_ARG_THREADS_BATCH=6"]
            with patch.object(d,"_run",return_value=json.dumps([record])),self.assertRaises(g.AdmissionError):d._inspect(s)
    def test_inherited_cold_headroom_both_profiles(self):
        class Driver:
            def __init__(self):self.loaded={"deepseek4b","qwen38","mimo9b"};self.ops=[]
            def running(self,s):return s["service"] in self.loaded
            def healthy(self,s):return self.running(s)
            def start(self,s):self.ops.append(("start",s["service"]));self.loaded.add(s["service"])
            def stop(self,s):self.ops.append(("stop",s["service"]));self.loaded.remove(s["service"])
        (self.parent/"memory.current").write_text(str(29*2**30))
        (self.parent/"memory.stat").write_text("file 0\nfile_mapped 0\nfile_dirty 0\nfile_writeback 0\nshmem 0\n")
        for profile in g.CONTABO_CPU_QUALIFICATIONS:
            specs=self.prepare(profile);d=Driver()
            c=g.Coordinator(specs,d,max_loaded=4,max_active=2,restore_warm=True,personal_model_resource_profile=True)
            with patch.object(g,"parent_cgroup_folder",return_value=self.parent):
                with self.assertRaisesRegex(g.AdmissionError,"COLD_START_INSUFFICIENT_LIVE_HEADROOM"):c.acquire("dasd4b")
                self.assertEqual(d.ops,[]);self.assertFalse(c.transitioning);self.assertEqual(sum(c.active.values()),0)
                with c.lease("qwen38"):self.assertEqual(c.active["qwen38"],1)
                self.assertEqual(d.ops,[])
    def test_changed_source_denied(self):
        s=self.prepare(g.CONTABO_SMALL4_QUALIFICATION)["qwen38"];d=g.ExistingContainerDriver(self.c);r=self.container(s)
        self.c.write_text(self.c.read_text()+"\n")
        with patch.object(d,"_run",return_value=json.dumps([r])),self.assertRaises(g.AdmissionError):d._inspect(s)
if __name__=="__main__":unittest.main(verbosity=2)
