"""Read-only launch telemetry. Publish only a validated projection of private control data."""
import json
import os
import re
import time
from datetime import datetime, timezone, timedelta
from pathlib import Path

PHASES = {"check","launch","running","drain","halt","done"}
REASONS = {"startup","recheck","admitted","workers","manual","lost_supervisor","barrier",
           "no_probe","too_few","no_master","checkpoint","shards","non_ib","complete",
           "mixed_exit","drain_timeout","ib_fault","retry_limit"}


def platform_name(name):
    return re.sub(r"-ibg[0-9a-f]{10}r[1-6]$", "", name)


def attempt_nodes(jdir):
    path = Path(jdir) / "ib_members.json"
    if not path.is_file():
        return None
    data = json.loads(path.read_text())
    if not isinstance(data,list) or not data or not all(type(i) is int and 0<=i<256 for i in data) or data!=sorted(set(data)):
        raise ValueError("bad IB membership")
    return data


def summary(c):
    def event(row):
        if row["phase"] not in PHASES or row["reason"] not in REASONS:
            raise ValueError("bad state")
        return dict(phase=row["phase"],reason=row["reason"],time=int(row["time"]),
                    attempt=int(row["attempt"]),excluded=[int(n) for n in row["excluded"]])
    d=event(c)
    d.update({k:int(c[k]) for k in ("total","seen","minimum","limit","since","wait")})
    d["active"] = [int(n) for n in c["active"]]
    d["history"] = [event(e) for e in c["history"][-10:]]
    d["errors"] = {str(int(k)):[s for s in v if isinstance(s,str) and
                   re.fullmatch(r"mlx5_[0-7]:1/(down|rate|layer|missing)|unstable|repeated|port_error",s)]
                   for k,v in c["excluded"].items()}
    if c.get("plan"):
        d["plan"] = {k:int(c["plan"][k]) for k in ("step","shards","weights_only")}
    return d


def previous_world(jdir, head):
    # Restrict comparisons to the immediately preceding session of this training family.
    runs = re.findall(r"(?m)^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d+).*?distributed world_size=(\d+)", head)
    if len(runs)>1:
        return int(runs[-2][1])
    family = re.match(r"(multi_pretrain-[\w.-]+-stream-\d+-copy)\d+", jdir.name)
    if not family or not runs:
        return None
    old=[]
    for p in jdir.parent.glob(family[1]+"*-master-0_23456/train.log"):
        if p.parent==jdir or not re.fullmatch(re.escape(family[1])+r"\d+(?:-ibg[a-f0-9]{10}r\d+)?-master-0_23456",p.parent.name):
            continue
        try:
            old.append((p.stat().st_mtime,p))
        except OSError:
            continue
    for _,p in sorted(old,reverse=True):
        try:
            with p.open("rb") as f:
                text=f.read(8192).decode(errors="replace")
        except OSError:
            continue
        m=re.search(r"(?m)^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d+).*?distributed world_size=(\d+)",text)
        if m and m[1]<runs[-1][0]:
            return int(m[2])
    return None


def publish(jdir, dest):
    jdir=Path(jdir)
    root=jdir.parent
    latest=max((f.stat().st_mtime for f in (jdir/"train.log",jdir/"console.node-0.log") if f.is_file()),default=0)
    current=re.sub(r"-ibg[0-9a-f]{10}r[1-6](?=-master-0_)", "", jdir.name)
    paths=list((root/".ib-guard").glob("multi_pretrain-*-master-0_23456/control.json"))
    data={"observed":int(time.time()),"managed":False}
    if paths:
        path=max(paths,key=lambda p:p.stat().st_mtime)
        c=json.loads(path.read_text())
        if path.stat().st_mtime>=latest or (path.parent.name==current and c.get("log")==jdir.name):
            current=path.parent.name
            data.update(summary(c),managed=True)
            if c.get("log")!=jdir.name or c["phase"]=="check":
                jdir=None
    alias=re.search(r"stream-(\d+-copy\d+)",current)
    data["job"]=alias[1] if alias else "—"
    if jdir and (jdir/"train.log").exists():
        with (jdir/"train.log").open("rb") as f:
            head=f.read(450000).decode(errors="replace")
            f.seek(max(0,os.fstat(f.fileno()).st_size-150000))
            tail=f.read().decode(errors="replace")
        worlds=list(re.finditer(r"distributed world_size=(\d+)",head))
        if worlds:
            data["world"]=int(worlds[-1][1])
            data["previous_world"]=previous_world(jdir, head)
            head=head[worlds[-1].start():]
        fallback=re.search(r"STATE_FALLBACK .*?step-(\d+) ZeRO-2 optimizer 分片数=(\d+), 当前 world_size=(\d+)",head)
        if fallback and int(fallback[3])==data.get("world"):
            data["state_shards"]=int(fallback[2])
            data["state_step"]=int(fallback[1])
        if "已降级为纯权重恢复" in head:
            data["restore"]="weights"
        elif "已恢复完整 DeepSpeed checkpoint" in head:
            data["restore"]="state"
        elif "STATE_FALLBACK" in head:
            data["restore"]="fallback"
        steps=re.findall(r"(?m)^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d),\d+ .* DATA_IO step=(\d+) rank=0 ",tail)
        if steps:
            t,s=steps[-1]
            data["step"]=int(s)
            data["at"]=int(datetime.strptime(t,"%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone(timedelta(hours=8))).timestamp())
            data["moving"]=len(steps)>1 and int(steps[-2][1])+1==int(s)
    dest=Path(dest)/"ib_guard.json"
    tmp=dest.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data,allow_nan=False,ensure_ascii=False))
    os.replace(tmp,dest)
