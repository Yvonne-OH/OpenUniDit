"""Multi-node IB supervisor for the stage-1 5B launcher. One copy per AIHC pod.
Only the original node 0 coordinates. All control traffic uses the shared PFS.
No job mutations, no SSH, no privileged operations, no GPU probing.
"""
import argparse
import fcntl
import ipaddress
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import time
import uuid
import tempfile

HERE = Path(__file__).resolve().parent
LAUNCH = HERE.parents[1] / "training_7hd_copy17/scripts/train/train_giga_exp_stage_1_5b_qwen35_9b_tar.sh"
CONFIG = HERE.parents[1] / "configs/stage_1_5b_qwen35_9b_tar_7hd_copy17.yaml"
SYS = Path("/sys/class/infiniband")
TICK = 3
LEASE = 90
BOOT = 300
DRAIN = 120
STABLE = 3
STOP = False


def read_init_path(path, python=None):
    """Read only initialization settings. Platform plugins may print to stdout."""
    if python is None:
        try:
            import yaml
        except ModuleNotFoundError:
            python = HERE.parents[3] / "env/gwp/bin/python"
        else:
            training = yaml.safe_load(path.read_text(encoding="utf-8"))["training"]
    if python is not None:
        script = """
import json, sys, yaml
with open(sys.argv[1], encoding="utf-8") as f:
    training = yaml.safe_load(f)["training"]
with open(sys.argv[2], "x", encoding="utf-8") as f:
    json.dump({k: training[k] for k in ("init_from", "initial_resume_from", "resume_mode") if k in training}, f)
"""
        with tempfile.TemporaryDirectory(prefix="ib-guard-") as folder:
            result = Path(folder) / "settings.json"
            subprocess.run([str(python), "-c", script, str(path), str(result)],
                           check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=60)
            training = json.loads(result.read_text(encoding="utf-8"))
    if (training.get("resume_mode") != "state" or training.get("init_from") is not None
            or training.get("initial_resume_from") is not None):
        raise ValueError("copy17 requires strict state resume")
    return None


def read_output_dir(path):
    text = path.read_text(encoding="utf-8")
    try:
        import yaml
    except ModuleNotFoundError:
        # Some supervisors run in the base image before gwp is activated.
        matches = re.findall(r"(?m)^output_dir:[ \t]+(/\S+)[ \t]*(?:#.*)?$", text)
        value = matches[0] if len(matches) == 1 else None
    else:
        cfg = yaml.safe_load(text)
        value = cfg.get("output_dir") if isinstance(cfg, dict) else None
    if not isinstance(value, str) or not Path(value).is_absolute():
        raise ValueError(f"{path}: expected an absolute output_dir")
    return Path(value)


def read(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def write(path, obj):
    tmp = path.with_name("." + path.name + "." + str(os.getpid()))
    tmp.write_text(json.dumps(obj, separators=(",", ":")))
    os.replace(tmp, path)


def probe(root=SYS, count=8):
    bad = []
    for i in range(count):
        dev = f"mlx5_{i}"
        p = root / dev / "ports/1"
        try:
            state, phys, rate, layer = [(p / k).read_text().strip() for k in
                                        ("state", "phys_state", "rate", "link_layer")]
            if layer != "InfiniBand":
                reason = "layer"
            elif state.split(":")[0] != "4" or phys.split(":")[0] != "5":
                reason = "down"
            elif float(rate.split()[0]) != 400 or "Gb/sec" not in rate:
                reason = "rate"
            else:
                continue
        except (OSError, ValueError, IndexError):
            reason = "missing"
        bad.append(dev + ":1/" + reason)
    return bad


def startup_plan(out, world, init_path=None):
    # Only accept the most recent published full state, including NFS fallback.
    roots = (out, Path('/mnt/nfs/users/zhanqian.wu/exp/giga_exp_image') / out.name)
    ready = [p for p in roots if (p / 'checkpoints/state/latest').is_file()]
    if world != 256:
        raise ValueError('copy17 requires 32 nodes')
    if not ready or init_path:
        raise ValueError("copy17 requires a published full state, no fresh start")
    root = max(ready, key=lambda p: int((p/'checkpoints/state/latest').read_text().strip().removeprefix('step-')))
    plan = checkpoint(root, world)
    if plan['step'] < 10000 or plan['weights_only'] or plan['step'] % 2000:
        raise ValueError('incomplete copy17 resume')
    return plan


def checkpoint(out, world):
    base = out / "checkpoints"
    folder = base / "state"
    tag = (folder / "latest").read_text().strip()
    if not re.fullmatch(r"step-\d+", tag):
        raise ValueError("invalid state pointer")
    step = int(tag[5:])
    if any(int(p.name[5:])>step for p in folder.glob("step-*")
           if p.name[5:].isdigit() and p.is_dir()
           and not ((p / ".previous-latest").is_file() and (p / ".previous-latest").read_text() == tag)):
        raise ValueError("newer recovery directory does not match latest")
    shards = set()
    for p in (folder / tag).glob("*_optim_states.pt"):
        m = re.fullmatch(r"(?:bf16_)?zero_pp_rank_(\d+)_mp_rank_00_optim_states.pt", p.name)
        if m and p.stat().st_size:
            shards.add(int(m[1]))
    weights = base / "weights" / f"step-{step:08d}.safetensors"
    if not shards or shards != set(range(len(shards))):
        raise ValueError("invalid optimizer shards")
    same = len(shards) == world
    if same:
        sd = folder / tag
        if not (sd/"mp_rank_00_model_states.pt").stat().st_size or not all(
                (sd/f"ema-rank-{i:05d}.safetensors").stat().st_size for i in shards):
            raise ValueError("invalid model or EMA shards")
    if not same and (not weights.is_file() or not weights.stat().st_size or
                     any(int(p.stem[5:]) > step for p in weights.parent.glob("step-*.safetensors")
                         if p.stem[5:].isdigit())):
        raise ValueError("missing recovery weights")
    return dict(step=step, shards=len(shards), weights_only=not same)


def endpoint(master):
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect((master, 23456))
            addr = s.getsockname()[0]
            if not ipaddress.ip_address(addr).is_loopback:
                return addr
    except OSError:
        pass
    return ""


def log_flags(path, offset):
    try:
        with path.open("rb") as f:
            f.seek(max(offset, os.fstat(f.fileno()).st_size - 512000))
            chunk = f.read()
            pos = max(offset, f.tell() - 240)
    except OSError:
        return offset, False, False
    port = re.search(rb"NCCL WARN NET/IB[^\n]{0,220}port error\b", chunk, re.I)
    return pos, bool(port), bool(re.search(rb"out of memory|OutOfMemoryError|SIGKILL|KeyboardInterrupt", chunk, re.I))


def owned(marker):
    # torchrun can create grandchildren in their own process groups.
    tag = b"IB_GUARD_CHILD=" + marker.encode()
    found = []
    for f in Path("/proc").glob("[0-9]*/environ"):
        try:
            if tag in f.read_bytes().split(b"\0"):
                found.append(int(f.parent.name))
        except (OSError, ValueError):
            pass
    return found


def stop_children(proc, marker):
    if proc is None:
        return True
    for sig, seconds in ((signal.SIGTERM, 30), (signal.SIGKILL, 10)):
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, sig)
            except ProcessLookupError:
                pass
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            pids = owned(marker)
            if not pids and proc.poll() is not None:
                return True
            if sig == signal.SIGKILL or proc.poll() is not None:
                for pid in pids:
                    try:
                        os.kill(pid, sig)
                    except ProcessLookupError:
                        pass
            time.sleep(.3)
    return False


def initial(total, args):
    return dict(epoch=uuid.uuid4().hex, total=total, phase="check", attempt=0,
                active=[], excluded={}, history=[], since=time.time(), reason="startup",
                minimum=args.min_nodes, wait=args.wait, limit=args.retries, seen=0)


def transition(c, phase, reason, now):
    c.update(phase=phase, reason=reason, since=now)
    c["history"] = (c["history"] + [dict(time=now, phase=phase, reason=reason,
                                       attempt=c["attempt"], excluded=sorted(map(int,c["excluded"])))])[-16:]
    print("IB_GUARD", phase, reason, "attempt", c["attempt"], "nodes", c["active"],
          "excluded", c["excluded"], flush=True)


def decide(c, reports, now, args, out, master, base):
    """Single writer. A stopped acknowledgement is required from every supervisor."""
    phase, attempt = c["phase"], c["attempt"]
    age = now - c["since"]
    def change(p, why):
        transition(c, p, why, now)
    rows = {i:r for i,r in reports.items() if r.get("epoch")==c["epoch"] and
            abs(now-r.get("time",0)) <= LEASE}
    c["seen"] = len(rows)
    if any(r.get("manual") for r in rows.values()):
        return change("halt", "manual")
    if len(rows) != c["total"]:
        if phase=="check" and not attempt and age < BOOT:
            return
        if phase!="check" and age < LEASE:
            return
        return change("halt", "lost_supervisor")
    if phase == "check":
        if not all(r["phase"]=="check" and r["attempt"]==attempt for r in rows.values()):
            if age > BOOT:
                change("halt", "barrier")
            return
        bad = {str(i):r["bad"] or ["unstable"] for i,r in rows.items() if r["good"] < STABLE}
        for key,count in c.get("faults",{}).items():
            if count >= 2:
                bad.setdefault(key,["repeated"])
        c["excluded"] = bad
        if bad and now - c.setdefault("all_seen",now) < args.wait:
            return
        if any("missing" in x for v in bad.values() for x in v) and len(bad)==c["total"]:
            return change("halt","no_probe")
        active = sorted(i for i in rows if str(i) not in bad)
        if len(active) < args.min_nodes:
            return change("halt", "too_few")
        addr = master if active[0]==0 else rows[active[0]]["ip"]
        if not addr:
            return change("halt","no_master")
        try:
            plan = startup_plan(out, len(active)*8, getattr(args, "init_path", None))
        except (OSError,ValueError):
            return change("halt","checkpoint")
        c["plan"] = plan
        if plan["weights_only"] and not args.allow_weights:
            return change("halt","shards")
        before = max(c["total"]*8, plan["shards"])
        after = len(active)*8
        if before > after:
            source = "原分配" if c["total"]*8 >= plan["shards"] else "检查点分片"
            removed = ", ".join(f"{i} ({','.join(bad[i])})" for i in sorted(bad, key=int))
            impact = ("卡数不匹配，将尝试纯权重恢复，优化器与 EMA 将重置"
                      if plan["weights_only"] else "分片数匹配，仍需核实恢复日志")
            print(f"⚠️ [IB_GUARD SHRINK] 缩容启动 · {source} {before} 卡 → {after} 卡"
                  f" · 本次 {len(active)}/{c['total']} 台 · 排除原节点 {removed or '无'}"
                  f" · step {plan['step']} · {impact}", file=sys.stderr, flush=True)
        c["active"] = active
        c["addr"] = addr
        c["attempt"] += 1
        c["members"] = {str(i):r["nonce"] for i,r in rows.items()}
        c["log"] = base.replace("-master-0_",f"-ibg{c['epoch'][:10]}r{attempt+1}-master-0_")
        logdir = out/"logs"/c["log"]
        logdir.mkdir(exist_ok=False)
        write(logdir/"ib_members.json",active)
        return change("launch","admitted")
    if any(c["members"].get(str(i))!=r["nonce"] for i,r in rows.items()):
        return change("halt","lost_supervisor")
    if phase=="drain":
        if all(r["phase"]=="drain" and r["attempt"]==attempt and r["clean"] for r in rows.values()):
            c["active"] = []
            c.pop("all_seen",None)
            return change("check","recheck")
        if age>DRAIN:
            change("halt","drain_timeout")
        return
    selected = [rows[i] for i in c["active"] if rows[i]["attempt"]==attempt]
    if any(r["fatal"] for r in selected):
        return change("halt","non_ib")
    if any(r["rc"]==0 for r in selected):
        if len(selected)==len(c["active"]) and all(r["rc"]==0 for r in selected):
            return change("done","complete")
        if now-c.setdefault("finishing",now)>DRAIN or any(r["rc"] not in (0,None) for r in selected):
            return change("halt","mixed_exit")
        return
    faults = {str(i):rows[i]["bad"] or ["port_error"] for i in c["active"]
              if rows[i]["attempt"]==attempt and rows[i]["fault"]}
    if faults:
        counters=c.setdefault("faults",{})
        for key in faults:
            counters[key]=counters.get(key,0)+1
        c["excluded"].update(faults)
        return change("drain" if attempt<=args.retries else "halt",
                      "ib_fault" if attempt<=args.retries else "retry_limit")
    if any(r["rc"] is not None for r in selected):
        if now - c.setdefault("failed",now)>TICK*3:
            change("halt", "non_ib")
        return
    if phase=="launch":
        if len(selected)==len(c["active"]):
            change("running","workers")
        elif age>BOOT:
            change("halt","barrier")


def guarded(args, out, root=SYS, launch=LAUNCH):
    global STOP
    rank=int(os.environ["RANK"])
    total=int(os.environ["WORLD_SIZE"])
    master=os.environ["MASTER_ADDR"]
    port=int(os.getenv("MASTER_PORT","23456"))
    if not (0<=rank<total<=256 and port==23456 and
            re.fullmatch(r"pretrain-[A-Za-z0-9.-]+-master-0",master)):
        raise ValueError("expected AIHC node rank, master name and port 23456")
    base=f"multi_{master}_{port}"
    if args.min_nodes is None:
        args.min_nodes = max(1, total - 2)
    if not (1<=args.min_nodes<=total and STABLE*TICK<=args.wait<=600 and 0<=args.retries<=5):
        raise ValueError("invalid bounds")
    folder=out/"logs"/".ib-guard"/base
    folder.mkdir(parents=True,exist_ok=True)
    if not Path("/proc/self/environ").exists() and launch==LAUNCH:
        raise RuntimeError("Linux procfs required")
    lock=(folder/f"{rank}.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    ctl=folder/"control.json"
    nonce=uuid.uuid4().hex
    ip=endpoint(master) if rank else ""
    if rank==0:
        c=initial(total,args)
        c["time"]=time.time()
        write(ctl,c)
    epoch=None
    start=time.monotonic()
    proc=None
    marker=""
    row={}
    last_phase=None
    last_launch=0
    bad_n=good=0
    try:
        while True:
            now=time.time()
            if rank!=0:
                c=read(ctl)
                if not epoch and (c.get("phase")!="check" or c.get("attempt")!=0 or
                                  abs(now-c.get("since",0))>BOOT+args.wait):
                    if STOP or time.monotonic()-start > BOOT:
                        return 2
                    time.sleep(TICK)
                    continue
                if epoch and (not c or c["epoch"]!=epoch or abs(now-c["time"])>LEASE):
                    return 2
            epoch=c["epoch"]
            phase=c["phase"]
            if phase in ("done","halt"):
                return 0 if phase=="done" else 1
            attempt=c["attempt"]
            if phase=="check" and last_phase!="check":
                good=bad_n=0
                row=dict(rc=None,clean=True,fatal=False,fault=False)
            bad=probe(root)
            good=0 if bad else good+1
            bad_n=bad_n+1 if bad else 0
            if phase in ("launch","running") and c["members"].get(str(rank))!=nonce:
                return 2
            if not STOP and phase in ("launch","running") and rank in c["active"]:
                logical=c["active"].index(rank)
                if attempt!=last_launch:
                    if phase!="launch" or proc is not None:
                        return 2
                    marker=uuid.uuid4().hex
                    env=dict(os.environ, RANK=str(logical), NODE_RANK=str(logical),
                             WORLD_SIZE=str(len(c["active"])), NNODES=str(len(c["active"])),
                             NPROC_PER_NODE="8", MASTER_ADDR=c["addr"], GIGA_RUN_ID=c["log"],
                             IB_GUARD_CHILD=marker, IB_GUARD_PHYSICAL_RANK=str(rank),
                             IB_GUARD_STATIC="1" if len(c["active"]) < total else "0")
                    offset=0
                    last_launch=attempt
                    logfile=out/"logs"/c["log"]/f"console.node-{logical}.log"
                    if bad:
                        row["fault"]=True
                    else:
                        proc=subprocess.Popen(["bash",str(launch)],env=env,start_new_session=True)
                        row["clean"]=False
                if proc is not None:
                    row["rc"]=proc.poll()
                    offset,port_error,fatal=log_flags(logfile,offset)
                    row["fault"] |= port_error or bad_n>=2
                    row["fatal"] |= fatal or row["rc"] in (-15,-2,130,143,137,-9)
            if phase=="drain" and last_phase!="drain":
                row["clean"]=stop_children(proc,marker)
                if row["clean"]:
                    proc=None
                row["fault"]=False
            row.update(epoch=epoch, time=time.time(), phase=phase, attempt=attempt, nonce=nonce,
                       manual=STOP, good=good, bad=bad, ip=ip)
            write(folder/f"pod-{rank}.json",row)
            if rank==0:
                reports={i:read(folder/f"pod-{i}.json") for i in range(total)}
                decide(c,reports,time.time(),args,out,master,base)
                c["time"]=time.time()
                if c["phase"]=="check":
                    c.pop("failed",None)
                    c.pop("finishing",None)
                write(ctl,c)
                if c["phase"] in ("halt","done"):
                    return 0 if c["phase"]=="done" else 1
            if STOP:
                return 130
            last_phase=phase
            time.sleep(TICK)
    finally:
        stop_children(proc,marker)
        lock.close()


def interrupt(*_):
    global STOP
    STOP=True


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--probe",action="store_true")
    parser.add_argument("--allow-weights",action="store_true")
    parser.add_argument("--wait",type=int,default=60)
    parser.add_argument("--min-nodes", type=int, help="Minimum healthy nodes (default: original allocation minus 2, at least 1)")
    parser.add_argument("--retries",type=int,default=2)
    args=parser.parse_args()
    if args.probe:
        errors=probe()
        print(json.dumps(dict(ports=8,errors=errors)))
        sys.exit(bool(errors))
    if os.getenv("CONFIG") or os.getenv("GIGA_RUN_ID") or any(os.getenv(k)=="1" for k in ("GIGA_CHECK_ONLY","GIGA_DRY_RUN")):
        sys.exit("Guard requires the standard stage-1 config and run directory")
    try:
        output = read_output_dir(CONFIG)
    except Exception:
        sys.exit("Invalid copy17 output configuration")
    # The rank launcher validates inline or environment credentials.
    if args.allow_weights:
        sys.exit("copy17 requires strict state resume")
    if int(os.environ.get("RANK", "0")) == 0:
        try:
            args.init_path = read_init_path(CONFIG)
        except Exception:
            sys.exit("Invalid copy17 resume configuration")
    for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP):
        signal.signal(sig,interrupt)
    sys.exit(guarded(args,output))
