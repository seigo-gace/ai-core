"""Exercise the existing paired refresh readiness functions with a fake Docker."""
import os, pathlib, subprocess, tempfile, unittest

class RefreshReadinessTests(unittest.TestCase):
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
owner_ready old-id || exit 5
MODE=UNKNOWN
if owner_probe_state old-id idle; then exit 6; fi
IMAGE=other-id MODE=KB_READY
if owner_probe_state old-id idle; then exit 7; fi
'''
            result=subprocess.run(["bash","-c",test,"bash",str(path)],capture_output=True,text=True,timeout=10)
            self.assertEqual(result.returncode,0,result.stdout+result.stderr)
    def test_script_syntax_and_rollback_protection(self):
        path=pathlib.Path(__file__).resolve().parents[1]/"scripts"/"host_gate_refresh.sh"
        script=path.read_text()
        self.assertEqual(subprocess.run(["bash","-n",str(path)],capture_output=True).returncode,0)
        self.assertLess(script.index("if ! idle; then"),script.index("AI_CORE_TRAINING_WORKER_SHA256=\"$old_worker\" \"${args[@]}\" up"))
        self.assertIn('owner_ready "$new_id"\ntrap - ERR',script)

if __name__=="__main__":unittest.main()
