"""Exercise the existing paired refresh readiness functions with a fake Docker."""
import os, pathlib, subprocess, tempfile, unittest

class RefreshReadinessTests(unittest.TestCase):

    def test_candidate_pin_uses_existing_release_overlay_and_preserves_baseline(self):
        root=pathlib.Path(__file__).resolve().parents[1]
        script=(root/"scripts"/"host_gate_refresh.sh").read_text()
        source=script[script.index("image_overlay() {"):script.index('valid_image_ref "$old_gate_ref"')]
        with tempfile.TemporaryDirectory() as d:
            p=pathlib.Path(d)/"overlay-functions.sh";p.write_text(source)
            test=r'''
set -Eeuo pipefail
source "$1"
decision_run=""; decision_manifest=""
old=ai-core-model-gate:offline-abcdef0
pin=decision-123abc; hash="$(printf 'a%.0s' {1..64})"
persist_overlay "$2/old.yml" "$old" "$old"
matches_release_overlay "$2/old.yml" "$old" "$old"
persist_overlay "$2/new.yml" "$old" "$old" "$pin" "$hash"
matches_release_overlay "$2/new.yml" "$old" "$old"
[[ "$decision_run" == "$pin" && "$decision_manifest" == "$hash" ]]
persist_overlay "$2/new.yml" "$old" "$old" "$pin" "$hash"
if persist_overlay "$2/new.yml" "$old" "$old" "$pin" "$(printf 'b%.0s' {1..64})"; then exit 2; fi
printf '    unexpected: "not allowed"\n' >> "$2/new.yml"
if matches_release_overlay "$2/new.yml" "$old" "$old"; then exit 3; fi
if persist_overlay "$2/invalid.yml" "$old" "$old" "$pin" "invalid"; then exit 4; fi
[[ ! -e "$2/invalid.yml" ]]
'''
            result=subprocess.run(["bash","-c",test,"bash",str(p),d],capture_output=True,text=True,timeout=10)
            self.assertEqual(result.returncode,0,result.stdout+result.stderr)

    def test_baseline_absence_distinct_from_unknown_and_new_ready(self):
        root=pathlib.Path(__file__).resolve().parents[1]
        script=(root/"scripts"/"host_gate_refresh.sh").read_text()
        functions=script[script.index("owner_probe_state() {"):script.index('[[ "$(docker run --rm')]
        with tempfile.TemporaryDirectory() as d:
            path=pathlib.Path(d)/"probe.sh"
            path.write_text(functions)
            test=r'''
source "$1"
owner=owner-fixture
old_id=old-id
docker() { if [[ "$1" == inspect ]]; then printf '%s\n' "$IMAGE"; else return 99; fi; }
timeout() { if [[ "$MODE" == UNKNOWN ]]; then return 1; fi; printf '%s\n' "$MODE"; }
sleep() { :; }
IMAGE=old-id MODE=KB_ABSENT
[[ "$(owner_probe_state old-id idle)" == KB_ABSENT ]] || exit 1
old_peer_state=KB_ABSENT
baseline_owner_restored || exit 2
old_peer_state=KB_READY
if baseline_owner_restored >/dev/null; then exit 3; fi
if owner_ready old-id; then exit 4; fi
MODE=KB_READY
if owner_ready old-id; then exit 8; fi
MODE=KB_NATIVE_READY
owner_ready old-id || exit 5
MODE=UNKNOWN
if owner_probe_state old-id idle; then exit 6; fi
IMAGE=other-id MODE=KB_READY
if owner_probe_state old-id idle; then exit 7; fi
'''
            result=subprocess.run(["bash","-c",test,"bash",str(path)],capture_output=True,text=True,timeout=10)
            self.assertEqual(result.returncode,0,result.stdout+result.stderr)
    def test_idle_failure_is_not_hidden_by_conditional_function_call(self):
        root=pathlib.Path(__file__).resolve().parents[1]
        script=(root/"scripts"/"host_gate_refresh.sh").read_text()
        source=script[script.index("idle() {"):script.index("# Preserve the exact old images")]
        with tempfile.TemporaryDirectory() as d:
            p=pathlib.Path(d)/"idle.sh"
            p.write_text(source)
            test=r'''
source "$1"
owner=owner-fixture
gate=gate-fixture
docker() {
    if [[ "$1" == exec && "$2" == "$owner" ]]; then
        [[ "$MODE" != OWNER_FAIL ]]
    elif [[ "$1" == exec && "$2" == "$gate" ]]; then
        [[ "$MODE" != GATE_FAIL && ( "$MODE" != SLOTS_FAIL || "${*: -1}" != qwen35 ) ]]
    elif [[ "$1" == ps ]]; then
        [[ "$MODE" != PS_FAIL ]] || return 1
        printf '%s\n' ai-qwen35
    else return 99
    fi
}
for MODE in OWNER_FAIL GATE_FAIL PS_FAIL SLOTS_FAIL; do
    if idle; then exit 1; fi
done
MODE=OK
idle || exit 2
'''
            result=subprocess.run(["bash","-c",test,"bash",str(p)],capture_output=True,text=True,timeout=10)
            self.assertEqual(result.returncode,0,result.stdout+result.stderr)
    def test_idle_probe_uses_each_actual_endpoint_contract(self):
        import copy
        import io
        import json
        from unittest.mock import patch
        root=pathlib.Path(__file__).resolve().parents[1]
        script=(root/"scripts"/"host_gate_refresh.sh").read_text()
        start=script.index("import json,os,urllib.request",script.index("idle() {"))
        end=script.index("\n' || return 1",start)
        probe=compile(script[start:end],"<idle-probe>","exec")
        idle={"active":{"coder":0,"qwen35":0},"recovery_pending":[]}
        handoff={**idle,"handoff":None,"resident":["coder"]}
        resources={**idle,"queued":0,"admission_inflight":0,"transitioning":[]}
        def run(a,b):
            # The resources endpoint intentionally has no handoff key.
            with patch.dict(os.environ,{"AI_CORE_API_KEY":"fixture"}),patch(
                    "urllib.request.urlopen",side_effect=[
                        io.BytesIO(json.dumps(a).encode()),
                        io.BytesIO(json.dumps(b).encode())]) as calls:
                exec(probe,{})
                self.assertEqual(calls.call_count,2)
        run(handoff,resources)
        for which,key,value in (
                (0,"active",{"qwen35":1}),(0,"handoff",{"to":"coder"}),
                (0,"recovery_pending",["coder"]),(1,"active",{"coder":1}),
                (1,"recovery_pending",["qwen35"]),(1,"queued",1),
                (1,"admission_inflight",1),(1,"transitioning",["coder"])):
            values=copy.deepcopy([handoff,resources])
            values[which][key]=value
            with self.assertRaises(AssertionError):
                run(*values)
        missing=copy.deepcopy(resources)
        del missing["admission_inflight"]
        with self.assertRaises(KeyError):
            run(handoff,missing)

    def test_readonly_probe_retries_unknown_once_and_requires_native_operations(self):
        from unittest.mock import Mock,patch
        from runtime.model_gate import AdmissionError
        root=pathlib.Path(__file__).resolve().parents[1]
        script=(root/"scripts"/"host_gate_refresh.sh").read_text()
        start=script.index("import os,sys",script.index("owner_probe_state() {"))
        end=script.index("\n' \"$require_idle\"",start)
        probe=compile(script[start:end],"<owner-probe>","exec")
        unavailable=AdmissionError(503,"TRAINING_KB_SESSION_UNAVAILABLE")
        unknown=AdmissionError(503,"TRAINING_KB_OUTCOME_UNKNOWN")
        denied=AdmissionError(403,"TRAINING_KB_OWNER_DENIED")
        ordinary={"state":"OWNER_READERS_CONFIGURED","operations":["read_teacher_case_input"]}
        legacy_native={"state":"OWNER_READERS_CONFIGURED","operations":["read_teacher_case_input","read_next_native_training",
            "prepare_formal_batch","read_authorized_verified_batch","read_dev_holdout"]}
        native={**legacy_native,"operations":legacy_native["operations"]+[
            "read_next_native_training_interleaved","read_next_native_training_alternate"]}
        def run(seq,expected=None):
            fn=Mock(side_effect=seq)
            with patch("sys.argv",["probe","idle"]),patch("runtime.training_control.writer_status",
                    return_value={"state":"RELEASED","dispatch":None,"kernel_lock":"SHARED_AVAILABLE"}), \
                 patch("runtime.training_kb_transport.call",fn),patch("builtins.print") as output:
                if expected is None:
                    with self.assertRaises(AdmissionError):exec(probe,{})
                    output.assert_not_called()
                else:
                    exec(probe,{})
                    output.assert_called_once_with(expected)
            self.assertEqual(fn.call_count,len(seq))
        run([unknown,unavailable],"KB_ABSENT")
        run([unknown,native],"KB_NATIVE_READY")
        run([ordinary],"KB_READY")
        run([legacy_native],"KB_READY")
        run([unknown,unknown])
        run([denied])
    def test_script_syntax_and_rollback_protection(self):
        path=pathlib.Path(__file__).resolve().parents[1]/"scripts"/"host_gate_refresh.sh"
        script=path.read_text()
        self.assertEqual(subprocess.run(["bash","-n",str(path)],capture_output=True).returncode,0)
        self.assertLess(script.index("if ! idle; then"),script.index("AI_CORE_TRAINING_WORKER_SHA256=\"$old_worker\" \"${args[@]}\" up"))
        self.assertIn('owner_ready "$new_id"\nif [[ -n "$paused_run" ]]',script)
        self.assertIn('stop_requested(folder,r)',script)
        self.assertIn('resource-pause-%d.json',script)
        self.assertIn('AI_CORE_PAUSED_CHECKPOINT_RETAINED_OR_ADVANCED',script)
        self.assertIn('hashlib.file_digest(stream,"sha256").hexdigest()==sys.argv[2]',script)
        self.assertIn('3000000000|0-5|24696061952|24696061952',script)

    def test_preflight_uses_scratch_overlays_and_exits_before_recreate(self):
        path=pathlib.Path(__file__).resolve().parents[1]/"scripts"/"host_gate_refresh.sh"
        script=path.read_text()
        self.assertIn('overlay_dir="$(mktemp -d)"',script)
        self.assertIn('baseline_overlay="$overlay_dir/',script)
        self.assertIn('candidate_overlay="$overlay_dir/',script)
        start=script.index('if $preflight; then\n  old_peer_state=')
        end=script.index('trap release_cutover_fence EXIT',start)
        fragment=script[start:end]
        for preflight,idle_ok,expected in (("true","true",0),("true","false",1),("false","true",42)):
            proc=subprocess.run(["bash","-ec",
                'preflight="$1"; old_id=fixture; head=fixture; idle_ok="$2"; owner_probe_state() { echo KB_ABSENT; }; idle() { "$idle_ok"; }; '+fragment+'\nexit 42',
                "bash",preflight,idle_ok],capture_output=True,text=True,timeout=5)
            # The fragment's idle function uses the fixture's second argument,
            # not a function argument. See corrected binding below.
            self.assertEqual(proc.returncode,expected,proc.stdout+proc.stderr)
            self.assertEqual("AI_CORE_PAIR_PREFLIGHT=PASS" in proc.stdout,preflight=="true" and idle_ok=="true")

    def test_cutover_cleanup_survives_closed_child_pipe(self):
        root=pathlib.Path(__file__).resolve().parents[1]
        script=(root/"scripts"/"host_gate_refresh.sh").read_text()
        release=script[script.index("release_cutover_fence() {"):script.index("acquire_cutover_fence() {")]
        # Duplicate the coprocess descriptor so its closed read end remains
        # observable even after bash unsets the coprocess array. No Docker.
        body=r'''
set -Eeuo pipefail
coproc CHILD { read -r ignored; exit 1; }
cutover_fence_pid="$CHILD_PID"
exec {cutover_fence_in}>&"${CHILD[1]}"
printf 'finish\n' >&"$cutover_fence_in"
wait "$cutover_fence_pid" || true
release_cutover_fence
[[ -z "$cutover_fence_pid" ]]
echo CLEANUP_RETURNED
'''
        result=subprocess.run(["bash","-c",release+body],capture_output=True,text=True,timeout=5)
        self.assertEqual(result.returncode,0,result.stdout+result.stderr)
        self.assertIn("CLEANUP_RETURNED",result.stdout)

    def test_cutover_uses_existing_common_lease_before_stopping_gate(self):
        root=pathlib.Path(__file__).resolve().parents[1]
        script=(root/"scripts"/"host_gate_refresh.sh").read_text()
        self.assertIn("with model_resource_lock(folder,exclusive=True):",script)
        self.assertIn("read_intent(dispatch_path(folder,g)) is not None",script)
        self.assertLess(script.index("idle fenced"),script.index('docker stop --time 15 "$gate"'))
        self.assertLess(script.index('docker stop --time 15 "$gate"'),script.index("idle writer-only"))
        self.assertLess(script.index('docker stop --time 15 "$owner"'),script.index('release "$image" "$new_worker" up -d'))
        self.assertIn("trap release_cutover_fence EXIT",script)
        self.assertIn("assert ready and sys.stdin.readline().strip()",script)


if __name__=="__main__":unittest.main()
