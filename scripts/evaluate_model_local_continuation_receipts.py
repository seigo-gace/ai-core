#!/usr/bin/env python3
"""Offline arithmetic/identity cross-check for existing MiMo continuation.
No model dispatch, raw transcript/answer, owner authentication, ratio or adoption.
Caller supplies independently captured, content-free actual Gate receipt pair and
original anchor digests; equality is conditional, never physical resumption.
"""
import argparse,hashlib,json,re,sys
from pathlib import Path
from runtime.model_local_continuation import SCHEMA as CONTINUATION_SCHEMA, MAX_TURNS
from runtime.model_gate import INFERENCE_SUPPORT_SCHEMA, CONTINUATION_PURPOSE, native_cache_observation
from runtime.personal_inference_profile import PERSONAL_IDENTITIES
SCHEMA='gace.ai-core.model-local-continuation-observation/v1'
PAIR='gace.ai-core.model-local-continuation-receipt-pair/v1'
ANCHORS=('transcript_sha256','continuation_sha256','unprojected_wire_messages_sha256','wire_messages_sha256')
PLAN_KEYS={'schema','mode',*ANCHORS,'replacement_count','protected_turns_exact','original_message_count','wire_message_count','cache_prompt_requested','physical_resume_verified','semantic_verified','formal_acceptance_claimed','context_tokens','input_tokens_before_projection','input_tokens','input_tokens_reduced','requested_max_tokens','effective_max_tokens','full_request_fits','dispatch_status'}
OUT_KEYS={'output_status','gate_single_dispatch_observed','provider_prompt_tokens_alignment','visible_output_sha256'}
def need(v,code):
 if v is not True:raise ValueError(code)
def number(v,minimum=0):
 return type(v) is int and minimum<=v<=2**63-1
def hx(v):return type(v) is str and re.fullmatch('[0-9a-f]{64}',v) is not None
def digest(x):return hashlib.sha256(json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def observe(pair):
 """A positive result is only arithmetic and receipt consistency. No quality."""
 need(type(pair) is dict and set(pair)=={'schema','anchor','preflight','generation'} and pair['schema']==PAIR,'PAIR_SHAPE_INVALID')
 anchor,p,g=pair['anchor'],pair['preflight'],pair['generation']
 need(type(anchor) is dict and set(anchor)==set(ANCHORS) and all(hx(v) for v in anchor.values()),'ANCHOR_INVALID')
 need(type(p) is dict and set(p)=={'http_status','body'} and type(p['http_status']) is int and p['http_status']==200 and type(p['body']) is dict,'PREFLIGHT_NOT_OBSERVED')
 need(type(g) is dict and set(g)=={'http_status','continuation','support','local_budget','native_cache','usage','visible_output_sha256','finish_reason'} and type(g['http_status']) is int and g['http_status']==200,'GENERATION_NOT_OBSERVED_NO_RETRY')
 b=p['body'];need(set(b)=={'object','model','context_tokens','input_tokens','output_tokens_available','requested_max_tokens','effective_max_tokens','margin_tokens','ai_core_inference','ai_core_continuation'},'PREFLIGHT_BODY_SHAPE_INVALID')
 plan=b.get('ai_core_continuation');out=g['continuation'];support=b.get('ai_core_inference')
 need(type(plan) is dict and set(plan)==PLAN_KEYS and type(out) is dict and set(out)==(PLAN_KEYS|OUT_KEYS),'CONTINUATION_RECEIPT_SHAPE_INVALID')
 need(plan['schema']==CONTINUATION_SCHEMA and plan['dispatch_status']=='NOT_EXECUTED' and out['dispatch_status']=='GENERATION_RESPONSE_OBSERVED' and out['gate_single_dispatch_observed'] is True,'CONTINUATION_DISPATCH_MISMATCH')
 need(digest({k:plan[k] for k in PLAN_KEYS-{'dispatch_status'}})==digest({k:out[k] for k in PLAN_KEYS-{'dispatch_status'}}),'PREFLIGHT_GENERATION_RECEIPT_DRIFT')
 need(all(plan[k]==anchor[k] for k in ANCHORS),'CONTINUATION_ANCHOR_MISMATCH')
 need(all(plan[k] is False for k in ('cache_prompt_requested','physical_resume_verified','semantic_verified','formal_acceptance_claimed')) and plan['protected_turns_exact'] is True and plan['full_request_fits'] is True,'CONTINUATION_CLAIM_OR_CACHE_MISMATCH')
 orig,wire,rep=map(plan.get,('original_message_count','wire_message_count','replacement_count'))
 need(number(orig,2) and orig<=MAX_TURNS and number(wire,2) and wire in (orig,orig+1) and number(rep) and rep<orig,'CONTINUATION_MESSAGE_COUNTS_INVALID')
 ctx,before,inp,reduced,cap,eff=map(plan.get,('context_tokens','input_tokens_before_projection','input_tokens','input_tokens_reduced','requested_max_tokens','effective_max_tokens'))
 need(all(number(x,1) for x in (ctx,before,inp,cap,eff)) and number(reduced) and cap==eff and inp+cap+32<=ctx and before-inp==reduced,'CONTINUATION_NATIVE_TOKEN_ARITHMETIC_INVALID')
 if plan['mode']=='exact':
  need(rep==0 and reduced==0 and anchor['unprojected_wire_messages_sha256']==anchor['wire_messages_sha256'],'EXACT_MODE_ALTERED')
 elif plan['mode']=='owner_projection':
  need(rep>0 and reduced>0 and before+cap+32>ctx and anchor['unprojected_wire_messages_sha256']!=anchor['wire_messages_sha256'],'PROJECTION_NOT_REQUIRED_OR_NOT_REDUCED')
 else:raise ValueError('CONTINUATION_MODE_INVALID')
 need(b.get('object')=='chat.completion.input_tokens' and b.get('model')==PERSONAL_IDENTITIES['mimo9b'][0] and all(type(b.get(k)) is int and b[k]==v for k,v in {'context_tokens':ctx,'input_tokens':inp,'requested_max_tokens':cap,'effective_max_tokens':eff,'margin_tokens':32,'output_tokens_available':ctx-inp-32}.items()),'PREFLIGHT_TOP_LEVEL_BINDING_MISMATCH')
 need(type(support) is dict and type(g['support']) is dict and digest(support)==digest(g['support']) and support.get('schema')==INFERENCE_SUPPORT_SCHEMA and support.get('gate_model')=='mimo9b' and support.get('model')==b['model'] and support.get('purpose')==CONTINUATION_PURPOSE and support.get('budget_mode')=='explicit' and support.get('cache_prompt_requested') is False and support.get('full_request_fits') is True and support.get('weight_identity_status')=='NOT_VERIFIED' and support.get('settings_application_status')=='UNCONFIRMED' and all(type(support.get(k)) is int and support[k]==v for k,v in {'context_tokens':ctx,'input_tokens':inp,'requested_max_tokens':cap,'effective_max_tokens':eff,'margin_tokens':32}.items()),'INFERENCE_SUPPORT_BINDING_MISMATCH')
 reserve=support.get('answer_reserve_tokens');budget=support.get('reasoning_budget_tokens');requested=support.get('requested_answer_reserve_tokens')
 need(number(reserve,1) and number(requested,1) and requested<=reserve<=cap and (budget is None or number(budget) and budget<=cap-reserve) and support.get('reasoning_budget_status')==('NOT_REQUESTED' if budget is None else 'UNCONFIRMED'),'INFERENCE_SUPPORT_RESERVE_MISMATCH')
 need(type(g['local_budget']) is dict and digest(g['local_budget'])==digest({'context_tokens':ctx,'effective_max_tokens':eff}),'GENERATION_LOCAL_BUDGET_MISMATCH')
 u=g['usage']
 need(type(u) is dict and set(u) in ({'prompt_tokens','completion_tokens'},{'prompt_tokens','completion_tokens','total_tokens'}) and number(u.get('prompt_tokens'),1) and number(u.get('completion_tokens'),1) and u['completion_tokens']<=eff and u['prompt_tokens']==inp and out['provider_prompt_tokens_alignment']=='MATCH','PROVIDER_PROMPT_OR_COMPLETION_MISMATCH')
 if 'total_tokens' in u:need(number(u['total_tokens'],1) and u['total_tokens']==u['prompt_tokens']+u['completion_tokens'],'PROVIDER_TOTAL_TOKEN_CONTRADICTION')
 cache=g['native_cache']
 need(type(cache) is dict,'NATIVE_CACHE_RECEIPT_MISSING')
 rebuilt=native_cache_observation(False,inp,{'prompt_tokens':u['prompt_tokens'],'output_tokens':u['completion_tokens'],'_provider_usage_cache_n':cache.get('provider_usage_cached_tokens'),'_provider_cache_n':cache.get('provider_timing_cached_tokens'),'_provider_prompt_n':cache.get('provider_prefill_processed_tokens'),'_provider_predicted_n':cache.get('provider_timing_output_tokens')})
 need(digest(cache)==digest(rebuilt) and rebuilt['status']!='CONTRADICTORY' and rebuilt['cache_intent_status']!='OFF_POSITIVE_REPORTED','PROVIDER_CACHE_ACCOUNTING_CONTRADICTION')
 finish=g['finish_reason'];sha=g['visible_output_sha256']
 need(finish in ('stop','length') and hx(sha) and sha==out['visible_output_sha256'] and out['output_status']==('VISIBLE_STOP' if finish=='stop' else 'VISIBLE_OUTPUT_LIMIT'),'VISIBLE_OUTPUT_BINDING_MISMATCH')
 return {'schema':SCHEMA,'result':'NATIVE_TOKEN_PROTOCOL_RECEIPTS_CONSISTENT_NOT_QUALIFIED','pair_sha256':digest(pair),'mode':plan['mode'],'measured_input_tokens_before_projection':before,'measured_input_tokens':inp,'measured_input_tokens_reduced':reduced,'requested_max_tokens':cap,'effective_max_tokens':eff,'answer_reserve_tokens':reserve,'provider_prompt_tokens':u['prompt_tokens'],'provider_completion_tokens':u['completion_tokens'],'provider_total_tokens':u.get('total_tokens'),'cache_observation_status':rebuilt['status'],'cache_intent_status':rebuilt['cache_intent_status'],'visible_output_status':out['output_status'],'independent_owner_binding_verified':False,'quality_or_semantic_verified':False,'physical_resume_verified':False,'physical_cache_verified':False,'reasoning_application_verified':False,'speed_ratio':None,'formal_acceptance_claimed':False,'retry_authorized':False}
def main(argv=None):
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('receipt_pair',type=Path);args=p.parse_args(argv)
 try:
  with args.receipt_pair.open('rb') as f:raw=f.read(1048577)
  need(len(raw)<=1048576,'PAIR_FILE_LIMIT')
  def pairs(items):
   out={}
   for k,v in items:need(k not in out,'PAIR_DUPLICATE_JSON_KEY');out[k]=v
   return out
  def no_constant(_):raise ValueError('PAIR_NONFINITE_JSON')
  pair=json.loads(raw,object_pairs_hook=pairs,parse_constant=no_constant)
  result=observe(pair);print(json.dumps(result,sort_keys=True,separators=(',',':')));return 0
 except (ValueError,TypeError,KeyError,OSError,OverflowError,RecursionError):
  # No input-derived raw strings in failure output, no retry authority.
  print(json.dumps({'schema':SCHEMA,'result':'RECEIPT_PAIR_UNVERIFIED_NO_RETRY','formal_acceptance_claimed':False,'retry_authorized':False,'speed_ratio':None},sort_keys=True,separators=(',',':')));return 3
if __name__=='__main__':sys.exit(main())
