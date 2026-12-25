"""Bounded actual localhost native HTTP + injected Docker log snapshots only."""
import hashlib,json,subprocess,tempfile,threading,unittest
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
from runtime.mimo_stage1_dynamic_budget_measurement_runner import (
    _B13409_IMAGE_DIGEST,_LEAD_AUTH_ENV,MeasurementRefusedError,
    execute_per_request_reasoning_budget_token_check,
    prepare_per_request_reasoning_budget_token_check_dry_run)
from runtime.mimo_stage1_reasoning_observer import (
    build_reasoning_observation,build_request_reasoning_diagnostic)
CID='a'*64

def trace(budget, effect='forced'):
    base=(f"srv    eval_llama_c: reasoning budget: tokens={budget}, generation_prompt='synthetic', start=1 toks, end=1 seqs, forced=2 toks\n"
          f"cmn    common_reaso: activated, budget={budget} tokens\n"
          "common_sampler_init: reasoning-budget accepted prefill token (42)\n")
    if effect=='natural':return base+"cmn    common_reaso: deactivated (natural end)\n"
    return base+"cmn    common_reaso: budget exhausted, forcing end sequence\ncmn    common_reaso: forced sequence complete, done\n"

class RequestDiagnosticTests(unittest.TestCase):
    def setUp(self):
        self.posts=[];self.raws=[];self.log='startup synthetic marker\n';self.commands=[];self.gets=[];self.slot_busy=False;outer=self
        class Native(BaseHTTPRequestHandler):
            def log_message(self,*_):pass
            def do_GET(self):
                outer.gets.append(self.path)
                if self.path=='/health':self.reply({'status':'ok'})
                elif self.path=='/props':self.reply({'total_slots':1})
                elif self.path=='/slots':self.reply([{'id':0,'is_processing':outer.slot_busy}])
                else:raise AssertionError(self.path)
            def do_POST(self):
                raw=self.rfile.read(int(self.headers['Content-Length']));body=json.loads(raw);outer.raws.append(raw);outer.posts.append(body)
                budget=body['reasoning_budget_tokens'];outer.log+=trace(budget,'natural' if budget==1024 else 'forced')
                self.reply({'id':f'chatcmpl-fixture-{budget}','choices':[{'finish_reason':'stop','message':{'content':'fixture','reasoning_content':'not an internal token count'}}],
                    'usage':{'prompt_tokens':60,'completion_tokens':20,'total_tokens':80}})
            def reply(self,body):
                raw=json.dumps(body).encode();self.send_response(200);self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(raw)));self.end_headers();self.wfile.write(raw)
        self.server=ThreadingHTTPServer(('127.0.0.1',0),Native);self.thread=threading.Thread(target=self.server.serve_forever,daemon=True);self.thread.start()
    def tearDown(self):self.server.shutdown();self.server.server_close();self.thread.join()
    def docker(self,argv,**kwargs):
        self.commands.append(argv)
        if argv[1]=='run':return subprocess.CompletedProcess(argv,0,CID+'\n','')
        if argv[1]=='inspect':return subprocess.CompletedProcess(argv,0,f'{CID} {_B13409_IMAGE_DIGEST}'+(' true' if 'State.Running' in argv[3] else '')+'\n','')
        if argv[1]=='ps':return subprocess.CompletedProcess(argv,0,'','')
        if argv[1]=='logs':return subprocess.CompletedProcess(argv,0,'',self.log)
        if argv[1]=='rm':return subprocess.CompletedProcess(argv,0,'','')
        raise AssertionError(argv)
    def execute(self,root,enabled):
        return execute_per_request_reasoning_budget_token_check(env={_LEAD_AUTH_ENV:'1'},
            evidence_dir=root,docker_cmd_runner=self.docker,host_port=self.server.server_address[1],trace_diagnostics=enabled)
    def test_actual_http_binds_each_trace_without_extra_generation(self):
        with tempfile.TemporaryDirectory() as d:
            result=self.execute(Path(d),True);self.assertEqual(len(self.posts),2)
            self.assertEqual(sum(c[1]=='logs' for c in self.commands),4)
            self.assertEqual(sum(c[1]=='inspect' for c in self.commands),5)
            self.assertEqual([c for c in self.commands if c[1]=='rm'],[['docker','rm','-f',CID]])
            run=next(c for c in self.commands if c[1]=='run');self.assertEqual(run[run.index('--log-verbosity')+1],'5')
            for i,row in enumerate(result['probe_results']):
                diag=row['reasoning_diagnostic'];self.assertEqual(diag['request_body_sha256'],hashlib.sha256(self.raws[i]).hexdigest())
                self.assertEqual(diag['generated_stage_trace_effect'],'natural_end' if i==0 else 'budget_forced_end')
                self.assertEqual(diag['request_attribution_status'],'OWNER_DISPOSABLE_WINDOW_CONDITIONAL')
                self.assertFalse(diag['request_attribution_verified']);self.assertFalse(diag['claimed_applied']);self.assertFalse(diag['formal_acceptance_claimed'])
                self.assertIsNone(diag['thinking_tokens']);self.assertIsNone(diag['provider_reported_reasoning_tokens'])
                path=Path(d)/f'reasoning_diagnostic_tokens_{row["reasoning_budget_tokens"]}.json';self.assertEqual(json.loads(path.read_text()),diag)
                self.assertNotIn('synthetic marker',path.read_text());self.assertNotIn('not an internal token count',path.read_text())
    def test_default_does_not_collect_logs_or_slots(self):
        with tempfile.TemporaryDirectory() as d:
            result=self.execute(Path(d),False);self.assertEqual(len(self.posts),2)
            self.assertFalse(any(c[1] in ('inspect','logs') for c in self.commands));self.assertNotIn('/slots',self.gets);self.assertNotIn('/props',self.gets)
            self.assertFalse(any('reasoning_diagnostic' in r for r in result['probe_results']))
    def test_busy_native_slot_refuses_before_any_post(self):
        self.slot_busy=True
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(MeasurementRefusedError,'no submission'):self.execute(Path(d),True)
        self.assertEqual(self.posts,[])
        self.assertEqual([c for c in self.commands if c[1]=='rm'],[['docker','rm','-f',CID]])
    def test_existing_disposable_name_never_removed_or_started(self):
        def occupied(argv,**kwargs):
            self.commands.append(argv)
            return subprocess.CompletedProcess(argv,0,'unknown-owner-id\n','')
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(MeasurementRefusedError,'name occupied'):
                execute_per_request_reasoning_budget_token_check(env={_LEAD_AUTH_ENV:'1'},evidence_dir=Path(d),
                    docker_cmd_runner=occupied,host_port=self.server.server_address[1],trace_diagnostics=True)
        self.assertEqual([c[1] for c in self.commands],['ps']);self.assertEqual(self.posts,[])
    def test_arbitrary_prompt_does_not_enable_debug(self):
        with self.assertRaises(MeasurementRefusedError):prepare_per_request_reasoning_budget_token_check_dry_run(verbatim_question='private task',trace_diagnostics=True)
        self.assertEqual(self.commands,[]);self.assertEqual(self.posts,[])

class StrictEvidenceTests(unittest.TestCase):
    def diagnostic(self,logs,*,before=None,response=None):
        if before is None:
            before=('','startup\n');logs=(logs[0],'startup\n'+logs[1])
        return build_request_reasoning_diagnostic(body={'stream':False,'reasoning_budget_tokens':128},
            response=response or {'id':'chatcmpl-fixture','choices':[{'finish_reason':'stop'}]},status=200,
            container_id=CID,before=before,after=logs,idle_before=True,idle_after=True,default_http_transport=True)
    def test_legacy_partial_exhaustion_not_a_terminal(self):
        r=build_reasoning_observation(['activated, budget=128 tokens','budget exhausted, forcing end sequence'],
            request_identity={'probe_count':1},single_request_container=True,requested_budget_tokens=128)
        self.assertFalse(r['control_effect_observed']);self.assertIsNone(r['terminal_effect'])
    def test_rotated_split_or_partial_trace_remains_unknown(self):
        cases=[(('',trace(128)),('','missing prefix\n')),
            ((trace(128).split('common_sampler_init')[0], 'common_sampler_init'+trace(128).split('common_sampler_init')[1]),('','')),
            (('',trace(128).replace('cmn    common_reaso: forced sequence complete, done\n','')),('',''))]
        for logs,before in cases:
            with self.subTest(logs=logs):self.assertIsNone(self.diagnostic(logs,before=before)['generated_stage_trace_effect'])
    def test_actual_prefill_terminal_does_not_prove_generation(self):
        text=trace(128).replace('common_sampler_init: reasoning-budget accepted prefill token (42)\n','')+'common_sampler_init: reasoning-budget accepted prefill token (42)\n'
        r=self.diagnostic(('',text));self.assertTrue(r['trace_budget_matches_request']);self.assertIsNone(r['generated_stage_trace_effect']);self.assertFalse(r['claimed_applied'])
    def test_multiple_blocks_are_not_total_budget(self):
        text=trace(128)+"cmn    common_reaso: re-activated on new start tag, budget=128 tokens\ncmn    common_reaso: deactivated (natural end)\n"
        r=self.diagnostic(('',text));self.assertIsNone(r['generated_stage_trace_effect']);self.assertIsNone(r['thinking_tokens']);self.assertEqual(r['trace_block_count'],2);self.assertEqual(r['application_status'],'MULTIPLE_BLOCKS_TRACE_NOT_TOTAL_BUDGET')
    def test_reported_provider_reasoning_counter_distinct_from_internal(self):
        response={'id':'chatcmpl-fixture','choices':[{'finish_reason':'stop'}], 'usage':{'prompt_tokens':10,'completion_tokens':5,'total_tokens':15,'completion_tokens_details':{'reasoning_tokens':3}}}
        r=self.diagnostic(('',trace(128)),response=response);self.assertEqual(r['provider_reported_reasoning_tokens'],3);self.assertIsNone(r['thinking_tokens']);self.assertFalse(r['claimed_applied'])
if __name__=='__main__':unittest.main()
