"""PR12 shared-parent reuse, narrowed to Round3 owner opt-in and 9B guard.

Mock Docker inspection and fixture cgroup files only. Never start host models.
"""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import yaml

from runtime.model_gate import (
    AdmissionError, Coordinator, ExistingContainerDriver, TRAINING_LOCK_SCOPES,
    load_policy, main, model_resource_lock, model_specs_from_compose,
    verify_parent_budget,
)
from runtime.personal_inference_profile import PERSONAL_IDENTITIES

GIB=1024**3
WARM={"deepseek4b","qwen38","mimo9b"}


def fixture_policy():
    return {"schema":"ai-core/model-policy/v1","max_resident":4,"max_active":2,
            "parent_cpu_shared":True,"personal_model_resource_profile":True,
            "shared_parent_profile":"historical-pr12-6c-v1",
            "idle_seconds":120,"restore_warm":True,
            "models":{m:{"gate_port":p,"warm":m in WARM}
                      for m,(_,p) in PERSONAL_IDENTITIES.items()}}


def fixture_compose():
    # Exact recorded PR12 profile fields involved in this gate test, not
    # statements of actual Host resource values or an image pull.
    services={}
    for m,(model_id,_) in PERSONAL_IDENTITIES.items():
        services[m]={"cgroup_parent":"ai-core.slice","cpuset":"0-5","cpus":3,
                     "mem_limit":"9216m" if m=="mimo9b" else "6144m",
                     "memswap_limit":"9216m" if m=="mimo9b" else "6144m",
                     "command":["-m",model_id,"--cache-ram","1024","--host",
                                f"/run/ai-core-backend/{m}.sock","--port","8080"],
                     "volumes":["ai-core-backend-bus:/run/ai-core-backend"]}
    return {"services":services}


def fixture_specs():
    return {m:{"service":m,"model_id":md,"gate_port":port,"warm":m in WARM,
               "memory_limit_bytes":(9 if m=="mimo9b" else 6)*GIB,
               "cpu_limit":3.0,"parent_cpu_shared":True,
               "shared_parent_profile":"historical-pr12-6c-v1",
               "backend_socket":f"/run/ai-core-backend/{m}.sock"}
            for m,(md,port) in PERSONAL_IDENTITIES.items()}


class FakeDriver:
    def __init__(self,loaded=()):
        self.loaded=set(loaded);self.ops=[]
    def running(self,spec):return spec["service"] in self.loaded
    def healthy(self,spec):return self.running(spec)
    def start(self,spec):
        self.ops.append(("start",spec["service"]));self.loaded.add(spec["service"])
    def stop(self,spec):
        self.ops.append(("stop",spec["service"]));self.loaded.remove(spec["service"])


def make_coord(driver, **kwargs):
    return Coordinator(fixture_specs(),driver,max_loaded=4,max_active=2,
                       restore_warm=True,personal_model_resource_profile=True,**kwargs)


class SharedProfileTests(unittest.TestCase):
    def test_exact_pr12_shape_with_narrowed_active_guard_passes_source_preflight(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"policy.yaml";c=Path(tmp)/"compose.yml"
            p.write_text(yaml.safe_dump(fixture_policy()))
            c.write_text(yaml.safe_dump(fixture_compose()))
            policy=load_policy(p); specs=model_specs_from_compose(c,policy)
            self.assertEqual(set(specs),set(PERSONAL_IDENTITIES))
            self.assertTrue(all(s["parent_cpu_shared"] for s in specs.values()))
            self.assertEqual({m for m,s in specs.items() if s["warm"]},WARM)
            self.assertEqual(sum(s["memory_limit_bytes"] for s in specs.values()),27*GIB)
            self.assertEqual(sum(s["cpu_limit"] for s in specs.values()),12)
            self.assertEqual(main(["--preflight","--policy",str(p),"--compose",str(c)]),0)

    def test_raw_pr12_four_active_not_accepted_or_silent_owner_opt_in(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"policy.yaml"
            for key,value in (("max_active",4),("personal_model_resource_profile",False),
                              ("max_resident",3),("parent_cpu_shared","true")):
                with self.subTest(key=key):
                    bad=fixture_policy();bad[key]=value;p.write_text(yaml.safe_dump(bad))
                    with self.assertRaisesRegex(ValueError,"INVALID_(?:SHARED_PARENT_CPU_POLICY|PERSONAL_RESOURCE_PROFILE)"):
                        load_policy(p)
            bad=fixture_policy();bad["models"]["dasd4b"]["warm"]=True
            p.write_text(yaml.safe_dump(bad))
            with self.assertRaisesRegex(ValueError,"INVALID_SHARED_PARENT_CPU_POLICY"):
                load_policy(p)

    def test_exact_cpuset_parent_private_socket_and_no_swap_source_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            c=Path(tmp)/"compose.yml"
            for key,value in (("cpuset","0-7"),("cgroup_parent","other.slice"),("memswap_limit","8192m")):
                with self.subTest(key=key):
                    bad=fixture_compose();bad["services"]["qwen38"][key]=value;c.write_text(yaml.safe_dump(bad))
                    with self.assertRaisesRegex(ValueError,"SHARED_CPU_"):
                        model_specs_from_compose(c,fixture_policy())
            bad=fixture_compose();svc=bad["services"]["qwen38"]
            svc["command"][svc["command"].index("--host")+1]="localhost"
            svc["ports"]=["127.0.0.1:20188:8080"];c.write_text(yaml.safe_dump(bad))
            with self.assertRaisesRegex(ValueError,"SHARED_CPU_BACKEND_NOT_PARENT_BOUND"):
                model_specs_from_compose(c,fixture_policy())

    def test_real_cgroup_files_parent_exact_numeric_quota_and_ram_high(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)/"ai-core.slice";folder.mkdir()
            def write(cpu="600000 100000",high=34*GIB,maximum=36*GIB):
                (folder/"cpu.max").write_text(cpu)
                (folder/"memory.high").write_text(str(high))
                (folder/"memory.max").write_text(str(maximum))
            def read():
                return verify_parent_budget(fixture_specs(),fixture_policy(),cgroup_root=Path(tmp),control_group="/ai-core.slice")
            write();out=read()
            self.assertEqual(out["parent_cpu_cores"],6)
            self.assertEqual(out["selected_cpu_ceiling"],6)
            self.assertEqual(out["selected_memory_ceiling"],27*GIB)
            # Actual parent 8-core cannot silently pretend to be qualified
            # under the earlier PR12 six-core contract.
            for cpu,high,maximum in (("800000 100000",34*GIB,36*GIB),
                                     ("300000 100000",34*GIB,36*GIB),
                                     ("600000 100000",26*GIB,36*GIB),
                                     ("600000 100000",35*GIB,36*GIB),
                                     ("600000 100000",34*GIB,37*GIB)):
                with self.subTest(cpu=cpu,high=high,maximum=maximum):
                    write(cpu,high,maximum)
                    with self.assertRaisesRegex(AdmissionError,"SHARED_PARENT_BUDGET_INVALID"):
                        read()
            write("max 100000")
            with self.assertRaisesRegex(AdmissionError,"PARENT_BUDGET_UNAVAILABLE"):
                read()
            write()
            too_large=fixture_specs();too_large["mimo9b"]["cpu_limit"]=8
            with self.assertRaisesRegex(AdmissionError,"SHARED_PARENT_BUDGET_INVALID"):
                verify_parent_budget(too_large,fixture_policy(),cgroup_root=Path(tmp),control_group="/ai-core.slice")

    def test_default_old_parent_rule_does_not_skip_resident_ceilings(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)
            (p/"cpu.max").write_text("600000 100000")
            (p/"memory.high").write_text(str(34*GIB))
            (p/"memory.max").write_text(str(36*GIB))
            specs=fixture_specs()
            for s in specs.values():s.pop("parent_cpu_shared")
            with self.assertRaisesRegex(AdmissionError,"CONFIGURED_RESIDENTS_EXCEED_PARENT_BUDGET"):
                verify_parent_budget(specs,{"max_resident":4},cgroup_root=p,control_group="/")

    def test_driver_actual_inspect_contract_is_checked_before_any_real_effect(self):
        spec=fixture_specs()["mimo9b"]
        d=ExistingContainerDriver("/nonexistent/fixture-compose.yml")
        observed={"Name":"/ai-mimo9b","HostConfig":{"RestartPolicy":{"Name":"no"},
                  "CgroupParent":"ai-core.slice","Memory":spec["memory_limit_bytes"],
                  "NanoCpus":3_000_000_000,"CpusetCpus":"0-5","MemorySwap":spec["memory_limit_bytes"],
                  "PortBindings":{}},
                  "Config":{"Labels":{"com.docker.compose.project":"ai-core","com.docker.compose.service":"mimo9b"},
                  "Cmd":["-m",spec["model_id"],"--host",spec["backend_socket"]]},
                  "Mounts":[{"Type":"volume","Name":"ai-core-backend-bus","Destination":"/run/ai-core-backend"}],
                  "State":{"Running":True}}
        with patch.object(d,"_run",return_value=json.dumps([observed])):
            self.assertTrue(d.running(spec))
        for key,value,code in (("CgroupParent","other.slice","BACKEND_CGROUP_NOT_PROTECTED"),
                               ("Memory",1,"BACKEND_MEMORY_LIMIT_MISMATCH"),
                               ("NanoCpus",6_000_000_000,"BACKEND_CPU_LIMIT_MISMATCH"),
                               ("CpusetCpus","0-7","BACKEND_CPUSET_MISMATCH"),
                               ("MemorySwap",2*spec["memory_limit_bytes"],"BACKEND_MEMORY_SWAP_LIMIT_MISMATCH")):
            with self.subTest(key=key):
                bad=copy.deepcopy(observed);bad["HostConfig"][key]=value
                with patch.object(d,"_run",return_value=json.dumps([bad])),self.assertRaisesRegex(AdmissionError,code):
                    d.running(spec)

    def test_retired_backend_or_training_owner_refuses_cutover(self):
        d=ExistingContainerDriver("/nonexistent/fixture-compose.yml")
        with patch.object(d,"_run",return_value="ai-mimo9b\nai-qwen38"):
            d.assert_retired_backends_stopped(fixture_specs())
        for found,code in (("ai-core-training-owner","TRAINING_OWNER_STILL_RUNNING"),
                           ("ai-coder","RETIRED_BACKEND_STILL_RUNNING"),
                           ("cursor-lord-mimo9b-dev","EXTERNAL_MIMO_OWNER_STILL_RUNNING"),
                           ("ai-qwen35","RETIRED_BACKEND_STILL_RUNNING")):
            with self.subTest(found=found):
                with patch.object(d,"_run",return_value="ai-mimo9b\n"+found),self.assertRaisesRegex(AdmissionError,code):
                    d.assert_retired_backends_stopped(fixture_specs())

    def test_shared_profile_all_resident_does_not_relax_9b_two_4b_bound(self):
        d=FakeDriver(WARM)
        c=make_coord(d)
        # All four may reside, but only two different 4B inferences at once.
        with c.lease("dasd4b"),c.lease("qwen38"):
            self.assertEqual(set(d.loaded),set(PERSONAL_IDENTITIES))
            self.assertEqual(sum(c.active.values()),2)
            with self.assertRaisesRegex(AdmissionError,"GLOBAL_CONCURRENCY_LIMIT"):
                c.acquire("mimo9b")
        with c.lease("mimo9b"):
            self.assertEqual(sum(c.active.values()),1)
            with self.assertRaisesRegex(AdmissionError,"GLOBAL_CONCURRENCY_LIMIT"):
                c.acquire("deepseek4b")
        # Real resident status is unchanged in this fixture; actual physical
        # resident capacity on Host is separate from software admission.
        self.assertEqual(d.ops,[("start","dasd4b")])
        self.assertEqual(sum(c.active.values()),0)
        with self.assertRaisesRegex(ValueError,"INVALID_SHARED_PARENT_CPU_POLICY"):
            Coordinator(fixture_specs(),d,max_loaded=4,max_active=4)

    def test_existing_writer_scope_shared_exclusion_no_new_model_lock(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            for scope in TRAINING_LOCK_SCOPES:
                with model_resource_lock(folder,initialize=True,scope=scope):pass
            coord=make_coord(FakeDriver(WARM))
            coord.configure_recovery(folder)
            with coord.lease("deepseek4b"),coord.lease("qwen38"):
                self.assertEqual(sum(coord.active.values()),2)
                with self.assertRaisesRegex(AdmissionError,"MODEL_RESOURCE_LEASE_BUSY"):
                    with model_resource_lock(folder,exclusive=True,scope="writer"):pass
            with model_resource_lock(folder,exclusive=True,scope="writer"):
                with self.assertRaisesRegex(AdmissionError,"MODEL_RESOURCE_LEASE_BUSY"):
                    coord.acquire("deepseek4b")
            self.assertEqual(sorted(p.name for p in folder.glob("model-resource-*-v2.lock")),
                             ["model-resource-coder-v2.lock","model-resource-qwen35-v2.lock","model-resource-writer-v2.lock"])
            with patch("runtime.training_control.pending_training_model",return_value="coder"),self.assertRaisesRegex(AdmissionError,"TRAINING_DISPATCH_PENDING"):
                coord.acquire("deepseek4b")
