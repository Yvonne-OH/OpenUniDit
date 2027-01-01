"""Process-level counter deltas for future isolated experiments. No paths or samples in reports."""
from pathlib import Path
from time import perf_counter_ns
import resource
KEYS=('rchar','syscr','read_bytes','write_bytes')
def parse(text):
    rows=dict(line.split(':',1) for line in text.splitlines())
    return tuple(int(rows[k]) for k in KEYS)
def snapshot():
    t=perf_counter_ns()
    try:
        data=parse(Path('/proc/self/io').read_text(encoding='ascii'))
    except (OSError,KeyError,ValueError,UnicodeError):
        data=None
    r=resource.getrusage(resource.RUSAGE_SELF)
    return (data,r.ru_majflt,r.ru_minflt,r.ru_inblock,r.ru_oublock,perf_counter_ns()-t)
def delta(a,b):
    io=a[0] is not None and b[0] is not None
    keys=('majflt','minflt','inblock','oublock')
    vals=[v-u for u,v in zip(a[1:5],b[1:5],strict=True)]
    if io:
        keys+=KEYS
        vals.extend(v-u for u,v in zip(a[0],b[0],strict=True))
    valid=all(x>=0 for x in vals)
    return dict(valid=valid,io_available=io,probe_ns=a[-1]+b[-1],counts=dict(zip(keys,vals,strict=True)) if valid else {})
