"""Read-only, bounded container cgroup interval observation; never resource authority.

No model/provider call, Docker operation, PID-namespace guessing or persistent
store. An exact inspected container cgroup can include work other than the
request; its interval is never exclusive request CPU or a memory peak.
"""
from pathlib import Path
import os
import re
import stat

SCHEMA = 'gace.ai-core.lane-resource-observation/v1'
ATTRIBUTION = 'CONTAINER_CGROUP_DURING_GATE_LEASE_NOT_EXCLUSIVE_REQUEST'
LANE_RESOURCE_FIELDS = (
    'lane_cpu_usage_usec_delta','lane_cpu_throttled_usec_delta','lane_cpu_nr_throttled_delta',
    'lane_memory_current_before_bytes','lane_memory_current_after_bytes',
    'lane_swap_current_before_bytes','lane_swap_current_after_bytes','lane_oom_kill_delta',
)


def resource_number(value):
    return type(value) is int and 0 <= value <= 2**63-1


def inspect_identity(container):
    """Reuse already verified Docker metadata; no raw Env/command retained."""
    state = container.get('State',{})
    ident = container.get('Id')
    pid = state.get('Pid')
    started = state.get('StartedAt')
    if (state.get('Running') is not True or not isinstance(ident,str) or not re.fullmatch(r'[a-f0-9]{64}',ident)
            or type(pid) is not int or pid <= 0 or not isinstance(started,str) or not started or len(started)>64):
        return None
    return ident,pid,started


def _small_read(fd,name):
    child=os.open(name,os.O_RDONLY|os.O_NOFOLLOW,dir_fd=fd)
    with os.fdopen(child,'rb') as stream:
        raw=stream.read(4097)
    if len(raw)>4096:
        raise ValueError('RESOURCE_READ_LIMIT')
    return raw.decode('ascii')


def _number(raw):
    if not re.fullmatch(r'[0-9]{1,19}',raw):
        raise ValueError('RESOURCE_NUMBER_INVALID')
    value=int(raw)
    if not resource_number(value):
        raise ValueError('RESOURCE_NUMBER_INVALID')
    return value


def _table(raw):
    result={}
    for line in raw.splitlines():
        key,value=line.split()
        if key in result:
            raise ValueError('RESOURCE_FIELD_DUPLICATE')
        result[key]=_number(value)
    return result


def snapshot(parent, identity):
    """The Gate mounts real host cgroups read-only, not the host PID namespace.

    Resolve only exact Docker systemd-scope or cgroupfs child of the already
    protected parent. Missing, ambiguous, symlink or recycled scopes remain
    unverified. Never infer the path using the host PID in container /proc.
    """
    if identity is None:
        return None
    try:
        parent=Path(parent).resolve(strict=True)
        cid=identity[0]
        if not re.fullmatch(r'[a-f0-9]{64}',cid):
            return None
        paths=[p for p in (parent/('docker-'+cid+'.scope'),parent/cid) if p.exists() or p.is_symlink()]
        if len(paths)!=1 or paths[0].is_symlink():
            return None
        fd=os.open(paths[0],os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW)
        try:
            st=os.fstat(fd)
            if not stat.S_ISDIR(st.st_mode) or _table(_small_read(fd,'cgroup.events')).get('populated')!=1:
                return None
            cpu=_table(_small_read(fd,'cpu.stat'))
            memory=_number(_small_read(fd,'memory.current').strip())
            swap=_number(_small_read(fd,'memory.swap.current').strip())
            oom=_table(_small_read(fd,'memory.events'))['oom_kill']
            final=os.fstat(fd)
            current=paths[0].stat(follow_symlinks=False)
            fingerprint=lambda x:(x.st_dev,x.st_ino,x.st_ctime_ns)
            if (fingerprint(st)!=fingerprint(final) or fingerprint(st)!=fingerprint(current)
                    or _table(_small_read(fd,'cgroup.events')).get('populated')!=1):
                return None
            return {'binding':(identity,str(paths[0]),*fingerprint(st)),
                    'cpu_usage':cpu['usage_usec'],'cpu_throttled':cpu['throttled_usec'],
                    'nr_throttled':cpu['nr_throttled'],'memory':memory,'swap':swap,'oom_kill':oom}
        finally:
            os.close(fd)
    except (OSError,ValueError,TypeError,KeyError,IndexError,OverflowError):
        return None


def interval(before, after):
    result={'schema':SCHEMA,'status':'NOT_VERIFIED','attribution':ATTRIBUTION,'metrics':{}}
    if before is None or after is None or before['binding']!=after['binding']:
        return result
    counters={'cpu_usage':'lane_cpu_usage_usec_delta','cpu_throttled':'lane_cpu_throttled_usec_delta',
              'nr_throttled':'lane_cpu_nr_throttled_delta','oom_kill':'lane_oom_kill_delta'}
    metrics={name:after[key]-before[key] for key,name in counters.items()}
    metrics.update(lane_memory_current_before_bytes=before['memory'],lane_memory_current_after_bytes=after['memory'],
                   lane_swap_current_before_bytes=before['swap'],lane_swap_current_after_bytes=after['swap'])
    if not all(resource_number(v) for v in metrics.values()):
        return result
    return {**result,'status':'LANE_INTERVAL_OBSERVED','metrics':metrics}


def validate_receipt(value):
    """Content-free projection for existing owner probe; never accept extra fields."""
    if (not isinstance(value,dict) or set(value)!={'schema','status','attribution','metrics'}
            or value['schema']!=SCHEMA or value['attribution']!=ATTRIBUTION
            or not isinstance(value['metrics'],dict)):
        return interval(None,None)
    if value['status']=='LANE_INTERVAL_OBSERVED' and set(value['metrics'])==set(LANE_RESOURCE_FIELDS) and all(resource_number(v) for v in value['metrics'].values()):
        return {'schema':SCHEMA,'status':value['status'],'attribution':ATTRIBUTION,'metrics':dict(value['metrics'])}
    return interval(None,None)
