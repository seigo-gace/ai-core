"""Stateless visible-message continuation; no model, filesystem or Run owner.

A caller may explicitly offer replacements for older visible assistant turns.
All system/user messages and latest assistant turn are immutable. This does NOT
prove meaning preservation or a physical continuation of hidden model state.
"""
import hashlib
import hmac
import json
import re

SCHEMA = 'gace.ai-core.model-local-continuation/v1'
MAX_TURNS = 128
MAX_VISIBLE_BYTES = 512 * 1024
MAX_TAIL_BYTES = 8192


def append_continuation_tail(messages, tail):
    """Existing Stage1 append-once behavior, retaining every original turn."""
    projected = [dict(message) for message in messages]
    if not (projected and projected[-1].get('role') == 'user' and projected[-1].get('content') == tail):
        projected.append({'role': 'user', 'content': tail})
    return projected


def text_bytes(text, bound=MAX_VISIBLE_BYTES):
    if not isinstance(text,str) or not text.strip():
        raise ValueError('MODEL_LOCAL_CONTINUATION_TEXT_INVALID')
    try:
        raw = text.encode('utf-8')
    except UnicodeEncodeError as error:
        raise ValueError('MODEL_LOCAL_CONTINUATION_TEXT_INVALID') from error
    if len(raw) > bound:
        raise ValueError('MODEL_LOCAL_CONTINUATION_TEXT_LIMIT')
    return raw


def digest_bytes(raw):
    return hashlib.sha256(raw).hexdigest()


def transcript_bytes(messages):
    return json.dumps(messages,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode('utf-8')


def require_digest(raw, expected):
    if not isinstance(expected,str) or not re.fullmatch(r'[a-f0-9]{64}',expected):
        raise ValueError('MODEL_LOCAL_CONTINUATION_BINDING_INVALID')
    if not hmac.compare_digest(digest_bytes(raw),expected):
        raise ValueError('MODEL_LOCAL_CONTINUATION_BINDING_MISMATCH')


def prepare_visible_continuation(messages, extension):
    if not isinstance(extension,dict) or set(extension) != {'schema','mode','transcript_sha256','continuation_user','continuation_sha256','replacements'} or extension['schema'] != SCHEMA or extension['mode'] not in ('exact','owner_projection'):
        raise ValueError('MODEL_LOCAL_CONTINUATION_REQUEST_INVALID')
    if not isinstance(messages,list) or not 2 <= len(messages) <= MAX_TURNS:
        raise ValueError('MODEL_LOCAL_CONTINUATION_TRANSCRIPT_INVALID')
    # No tools, hidden reasoning fields, multimodal, or slot identity. This
    # is a visible text conversation only, not general WorkGraph compaction.
    for index,row in enumerate(messages):
        if not isinstance(row,dict) or set(row) != {'role','content'} or row['role'] not in ('system','user','assistant') or (row['role']=='system' and index!=0):
            raise ValueError('MODEL_LOCAL_CONTINUATION_TRANSCRIPT_INVALID')
        text_bytes(row['content'])
    if next((row['role'] for row in messages if row['role']!='system'),None)!='user' or not any(row['role']=='assistant' for row in messages):
        raise ValueError('MODEL_LOCAL_CONTINUATION_TRANSCRIPT_INVALID')
    original = [dict(row) for row in messages]
    raw = transcript_bytes(original)
    if len(raw)>MAX_VISIBLE_BYTES:
        raise ValueError('MODEL_LOCAL_CONTINUATION_TEXT_LIMIT')
    require_digest(raw,extension['transcript_sha256'])
    tail = extension['continuation_user']
    require_digest(text_bytes(tail,MAX_TAIL_BYTES),extension['continuation_sha256'])
    # The caller should explicitly submit a new continuation of an assistant
    # turn, or supply an already-appended exact tail. Never remove duplicate
    # user turns, even if they look like a continuation marker.
    if original[-1]['role'] != 'assistant' and not (original[-1]['role']=='user' and original[-1]['content']==tail and original[-2]['role']=='assistant'):
        raise ValueError('MODEL_LOCAL_CONTINUATION_TAIL_INVALID')
    replacements = extension['replacements']
    if not isinstance(replacements,list) or (extension['mode']=='exact' and replacements) or (extension['mode']=='owner_projection' and not replacements) or len(replacements)>MAX_TURNS:
        raise ValueError('MODEL_LOCAL_CONTINUATION_REQUEST_INVALID')
    latest_assistant = max(i for i,row in enumerate(original) if row['role']=='assistant')
    projected = [dict(row) for row in original]
    seen = set()
    for item in replacements:
        if not isinstance(item,dict) or set(item) != {'index','original_sha256','replacement'}:
            raise ValueError('MODEL_LOCAL_CONTINUATION_PROJECTION_INVALID')
        index = item['index']
        if type(index) is not int or not 0 <= index < latest_assistant or index in seen or original[index]['role']!='assistant':
            raise ValueError('MODEL_LOCAL_CONTINUATION_PROTECTED_TURN')
        seen.add(index)
        old = text_bytes(original[index]['content'])
        require_digest(old,item['original_sha256'])
        replacement = text_bytes(item['replacement'])
        if len(replacement)>=len(old):
            raise ValueError('MODEL_LOCAL_CONTINUATION_PROJECTION_NOT_SMALLER')
        projected[index]['content'] = item['replacement']
    original_wire = append_continuation_tail(original,tail)
    projected_wire = append_continuation_tail(projected,tail)
    receipt = {'schema':SCHEMA,'mode':extension['mode'],
        'transcript_sha256':extension['transcript_sha256'],
        'continuation_sha256':extension['continuation_sha256'],
        'unprojected_wire_messages_sha256':digest_bytes(transcript_bytes(original_wire)),
        'wire_messages_sha256':digest_bytes(transcript_bytes(projected_wire)),
        'replacement_count':len(seen),'protected_turns_exact':True,
        'original_message_count':len(original),'wire_message_count':len(projected_wire),
        'cache_prompt_requested':False,'physical_resume_verified':False,
        'semantic_verified':False,'formal_acceptance_claimed':False}
    return original_wire,projected_wire,receipt
