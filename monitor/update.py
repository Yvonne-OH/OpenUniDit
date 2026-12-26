#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""训练监控页面数据采集器（只读日志，不触碰训练进程）。

在挂载了 PFS 的机器上运行，读取 train.log / console.node-*.log 与验证图目录，
产出供前端渲染的 data/metrics.json 以及无损验证图 data/val/**。
"""
from collections import Counter
from decimal import Decimal, InvalidOperation
import glob
import json
import math
import os
import re
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from urllib.request import build_opener, ProxyHandler

AIHC_SCRIPT = "/home/jovyan/pfs/users/boyuan.wang/misc/aihc/yisu-submit/scripts/aihc.py"
AIHC_CRED = "/root/.aihc/credentials.json"

try:
    from PIL import Image
except Exception:
    Image = None
from datetime import datetime

LOG_ROOT = (
    "/home/jovyan/pfs/users/zhanqian.wu/exp/giga_exp_image/"
    "stage_1_5b_qwen35_9b_tar_packed_init162k_20261215/logs"
)
EXP_ROOT = (
    "/home/jovyan/pfs/users/zhanqian.wu/exp/giga_exp_image/"
    "stage_1_5b_qwen35_9b_tar_packed_init162k_20261215"
)
OUT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(OUT_DIR, "data")
VAL_DIR = os.path.join(DATA_DIR, "val")

def agent_model():
    """读取当前 agent 的型号标识，右上角卡通形象据此自动匹配。"""
    path = os.path.join(DATA_DIR, "agent_model")
    try:
        with open(path, encoding="utf-8") as f:
            return f.read().strip() or None
    except OSError:
        return None

CONFIG_PATH = "/home/jovyan/pfs/users/zhanqian.wu/code/model_exp/configs/stage_1_5b_qwen35_9b_tar.yaml"

# 验证图：最近几个 step 参与展示
FIXED_STEPS = 4          # validation_fixed 取最近 4 个 step（每个 16 张）
VALID_STEPS = 2          # validation 取最近 2 个 step
VALID_RANKS = 6          # 每个 step 取 6 个 rank（均匀抽样），每个 rank 拆成 TARGET/GEN 单张

LOSS_RE = re.compile(r"^(\S+ \S+) \| INFO \| rank=0 step=(\d+) loss=([^\s]+).*?lr=([^\s]+) .*sigma_mean=([^\s]+)")
IO_RE = re.compile(r"^(\S+ \S+) \| INFO \| DATA_IO step=(\d+) rank=0 BOS=(\S+) (\{.*\})\s*$")
TS_FMT = "%Y-%m-%d %H:%M:%S,%f"
STEP_BOX_RE = re.compile(r"训练进度\s+([\d,]+)/")
SIGMA_HEAD_RE = re.compile(r"Sigma 诊断 · 最近 (\d+) 步 · ([\d,]+) 样本 · 非有限 (\d+)")
SIGMA_ROW_RE = re.compile(r"(\d\.\d)[–-](\d\.\d)\s+([\d,]+)\s+([\d.]+)\s*±\s*([\d.]+)")


def ts_of(s):
    try:
        return datetime.strptime(s, TS_FMT).timestamp()
    except Exception:
        return None


def discover_job():
    """A new master emits console logs several minutes before its first training record."""
    candidates = []
    for d in glob.glob(os.path.join(LOG_ROOT, "multi_pretrain-*-master-0_23456")):
        times = [os.path.getmtime(p) for p in (os.path.join(d,"train.log"),
                 os.path.join(d,"console.node-0.log")) if os.path.isfile(p)]
        if times:
            candidates.append((max(times), d))
    return max(candidates)[1]


def train_path(jdir):
    path = os.path.join(jdir, "train.log")
    return path if os.path.isfile(path) else os.devnull


def read_total_steps(jdir):
    try:
        with open(train_path(jdir), encoding="utf-8", errors="replace") as f:
            txt = f.read(400000)
        m = re.findall(r"total_steps[\s:=]+(\d{4,})", txt)
        if m:
            return int(m[-1])
    except Exception:
        pass
    return None


def job_meta(jdir):
    name = os.path.basename(jdir).replace("multi_", "").replace("-master-0_23456", "")
    m_alias = re.search(r"stream-(\d+-copy\d+)", name)
    alias = m_alias.group(1) if m_alias else name.split("-")[-1]
    ws, nodes, start, resume_step, swan_run = 256, 32, None, None, None
    with open(train_path(jdir), encoding="utf-8", errors="replace") as f:
        txt = f.read(600000)
    m = re.search(r"world_size=(\d+)", txt)
    if m:
        ws = int(m.group(1)); nodes = max(1, ws // 8)
    mr = re.findall(r"resume_step=(\d+)", txt) or re.findall(r"纯权重恢复 step=(\d+)", txt)
    full = re.findall(r"(\d\d:\d\d:\d\d),\d+ .*已恢复完整 DeepSpeed checkpoint step-(\d+) \(含 optimizer\)", txt)
    reset = re.findall(r"(\d\d:\d\d:\d\d),\d+ .*纯权重.*step=(\d+).*optimizer.*重置", txt)
    ema = re.findall(r"(?im)^.{0,25} \| INFO \| .*?EMA (?:loaded|restored).*?step=(\d+).*?updates=(\d+)",txt)
    init = re.findall(r"EMA initialized from current master weights step=(\d+)",txt)
    if mr:
        resume_step = int(mr[-1])
    elif full or reset:
        resume_step = int((reset or full)[-1][1])
    optimizer, ema_state, restored_at = "待确认", "待确认", None
    if reset and int(reset[-1][1]) == resume_step:
        optimizer, restored_at = "重置", reset[-1][0]
    elif full and int(full[-1][1]) == resume_step:
        optimizer, restored_at = "已恢复", full[-1][0]
    if ema and int(ema[-1][0]) == resume_step:
        ema_state = "已恢复 · " + ema[-1][1] + " 次更新"
    elif init and int(init[-1]) == resume_step:
        ema_state = "重新初始化"
    ms = re.findall(r"SwanLab run=([0-9a-f]+)", txt)
    if ms:
        swan_run = ms[-1]
    try:
        with open(train_path(jdir), encoding="utf-8", errors="replace") as f:
            first = f.readline().split("|")[0].strip()
        start = datetime.strptime(first, TS_FMT).strftime("%Y-%m-%d %H:%M:%S")
    except Exception:
        pass
    return {"name": name, "alias": alias, "world_size": ws, "nodes": nodes,
            "start_bjt": start, "resume_step": resume_step, "swan_run": swan_run,
            "restore": dict(optimizer=optimizer, ema=ema_state, at=restored_at)}


def read_loss(jdir, records=None, boundary=None):
    def collect(stream):
        for line in stream:
            if "sigma_diagnostics step=" in line and " metrics=" in line:
                records["sigma"].append(line)
            if boundary and f"DATA_IO step={boundary} rank=0 " in line:
                records["time"] = ts_of(line.split("|")[0].strip())
            yield line

    with open(train_path(jdir), encoding="utf-8", errors="replace") as f:
        return parse_loss(f if records is None else collect(f))


def parse_loss(f):
    pts, nonfinite = [], 0
    for line in f:
        m = LOSS_RE.match(line)
        if not m:
            continue
        try:
            loss = float(m.group(3))
        except Exception:
            loss = float("nan")
        try:
            lr = float(m.group(4))
        except Exception:
            lr = None
        try:
            sig = float(m.group(5))
        except Exception:
            sig = None
        if not math.isfinite(loss):
            nonfinite += 1
            continue
        pts.append({"s": int(m.group(2)), "l": round(loss, 6), "lr": lr,
                    "t": ts_of(m.group(1)), "sig": sig})
    return pts, nonfinite


def read_io(jdir):
    with open(train_path(jdir), encoding="utf-8", errors="replace") as f:
        return parse_io(f)


def parse_io(f, until=None):
    pts = []
    for line in f:
        m = IO_RE.match(line)
        if not m:
            continue
        if until is not None and int(m.group(2)) > until:
            break
        try:
            d = json.loads(m.group(4))
        except Exception:
            continue
        pts.append({
            "s": int(m.group(2)), "t": ts_of(m.group(1)),
            "samples": sample_sum(d, "step"),
            "run_samples": sample_sum(d, "run"),
            "bos": d.get("global_step_bos_samples") or 0,
            "pfs": d.get("global_step_pfs_samples") or 0,
            "q": d.get("global_bos_decoded_queue_batches"),
            "qcap": d.get("global_bos_decoded_queue_capacity"),
            "pfsq": d.get("global_pfs_worker_queue_batches_approx"),
            "uw": d.get("update_wall_s"),
            "bos_s": d.get("global_bos_samples_s"),
            "pfs_s": d.get("global_pfs_samples_s"),
            "bos_mib": d.get("global_bos_logical_mib_s"),
            "pfs_mib": d.get("global_pfs_logical_mib_s"),
            "deferred": d.get("global_bos_deferred_batches_total"),
            "retry": d.get("bos_retry_rounds_total"),
            "degraded": d.get("global_bos_degraded_ranks"),
            "fill": d.get("bos_cache_fill_mib_s"),
            "reserved": d.get("bos_reserved_mib"),
            "inflight": d.get("bos_download_inflight"),
            "bos_left": d.get("bos_remaining_batches"),
            "pfs_left": d.get("pfs_remaining_batches"),
        })
    return pts


def read_gc(jdir):
    by_step = {}
    for p in sorted(glob.glob(os.path.join(jdir, "console.node-*.log"))):
        with open(p, encoding="utf-8", errors="replace") as f:
            for line in f:
                if "TRAIN_GC" not in line or "phase=after" not in line:
                    continue
                parts = dict(re.findall(r"(\w+)=([\d.]+)", line))
                try:
                    st = int(parts["step"])
                except Exception:
                    continue
                rec = by_step.setdefault(st, {"a": [], "r": [], "rss": [], "anon": [], "e": [], "n": 0})
                rec["n"] += 1
                for k, dst in (("allocated_mib", "a"), ("reserved_mib", "r"),
                               ("rss_mib", "rss"), ("anon_mib", "anon"), ("elapsed_ms", "e")):
                    v = parts.get(k)
                    if v is not None:
                        try:
                            rec[dst].append(float(v))
                        except Exception:
                            pass
    out = []
    for st in sorted(by_step):
        r = by_step[st]
        if not r["a"]:
            continue
        out.append({
            "s": st, "n": r["n"],
            "amax": round(max(r["a"])), "amean": round(statistics.mean(r["a"])),
            "amin": round(min(r["a"])),
            "rmax": round(max(r["r"])) if r["r"] else None,
            "rssmax": round(max(r["rss"])) if r["rss"] else None,
            "anonmax": round(max(r["anon"])) if r["anon"] else None,
            "gmean": round(statistics.mean(r["e"]), 1) if r["e"] else None,
            "gmax": round(max(r["e"]), 1) if r["e"] else None,
        })
    return out


def read_sigma(jdir, until=None):
    """解析 console.node-0.log 的 Sigma 诊断块：每 100 步一次，10 个 σ 桶。"""
    out = []
    cur_step, cur = None, None
    path = os.path.join(jdir, "console.node-0.log")
    if not os.path.exists(path):
        return out
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            m = STEP_BOX_RE.search(line)
            if m:
                cur_step = int(m.group(1).replace(",", ""))
                if until is not None and cur_step > until:
                    break
                continue
            h = SIGMA_HEAD_RE.search(line)
            if h:
                if cur and cur["buckets"]:
                    out.append(cur)
                cur = {"step": cur_step, "window": int(h.group(1)),
                       "samples": int(h.group(2).replace(",", "")),
                       "nonfinite": int(h.group(3)), "buckets": []}
                continue
            if cur is not None and "σ" not in line and "│" in line:
                for b in SIGMA_ROW_RE.finditer(line):
                    cur["buckets"].append({
                        "lo": float(b.group(1)), "hi": float(b.group(2)),
                        "n": int(b.group(3).replace(",", "")),
                        "mu": float(b.group(4)), "std": float(b.group(5)),
                    })
    if cur and cur["buckets"]:
        out.append(cur)
    # 去重（同一 step 可能出现多次）与排序
    seen, uniq = set(), []
    for c in sorted(out, key=lambda x: (x["step"] or 0)):
        k = (c["step"], len(c["buckets"]))
        if k in seen:
            continue
        seen.add(k)
        uniq.append(c)
    return uniq


def sigma_baseline(io, blocks):
    """First complete diagnostic with >=99% BOS at every step of this run."""
    steps = {}
    for row in io:
        s = row["s"]
        # A duplicated step is ambiguous after a rollback. Never count it twice.
        steps[s] = row if s not in steps else None

    def share(row):
        if not row:
            return None
        total, bos = row.get("samples"), row.get("bos")
        if not total or type(bos) is not int or not 0 <= bos <= total:
            return None
        return bos, total

    state = {"step": None}
    if steps:
        latest = max(steps)
        counts = share(steps[latest])
        state.update(latest_step=latest, latest_pct=100 * counts[0] / counts[1] if counts else None)
    for block in blocks:
        end = block["step"]
        buckets = sorted(block["buckets"], key=lambda b: b["lo"])
        if (not end or block["window"] != 100 or block["nonfinite"] or len(buckets) != 10
                or any(b["lo"] != i/10 or b["hi"] != (i+1)/10 or b["n"] <= 0
                       or not math.isfinite(b["mu"]) or b["mu"] <= 0
                       for i, b in enumerate(buckets))
                or sum(b["n"] for b in buckets) != block["samples"]):
            continue
        start = end - 99
        counts = [share(steps.get(s)) for s in range(start, end+1)]
        if any(not pair or 100 * pair[0] < 99 * pair[1] for pair in counts):
            continue
        total = sum(n for _, n in counts)
        if total != block["samples"]:
            continue
        state.update(step=end, start=start, diagnostic=block, min_pct=min(100 * b/n for b,n in counts),
                     pct=100 * sum(b for b,_ in counts) / total)
        break
    return state


def sigma_reference(jm, chain, io, blocks):
    # Pin the first complete BOS-stable window in copy3 for this checkpoint lineage.
    source, end = "1223-copy3", 30700
    inherited = any(p["run"] == source and p["from"] <= end-99 and p["to"] >= end for p in chain)
    if not inherited and jm["alias"] != "1223-copy4":
        return dict(sigma_baseline(io, blocks), source=jm["alias"], historical=False)
    past = os.path.join(LOG_ROOT, "multi_pretrain-256gpu-qwen3p59b-part3-stream-1223-copy3-master-0_23456")
    state = {"source": source, "historical": jm["alias"] != source, "step": None}
    try:
        with open(train_path(past), encoding="utf-8", errors="replace") as stream:
            rows = parse_io(stream, until=end)
        segment = next((p for p in chain if p["run"] == source and not p["cur"]
                        and p["from"] <= end-99 and p["to"] >= end), None)
        through = segment["to"] if segment else end
        past_blocks = read_sigma(past, until=through)
        diagnostics = [b for b in past_blocks if b["step"] == end]
        if segment:
            start = job_meta(past)["resume_step"]
            history = []
            for block in past_blocks:
                step = block["step"]
                if (start is None or not step or step - 100 < start + 800 or step > through
                        or block["window"] != 100 or block["nonfinite"]):
                    continue
                bins = sorted(block["buckets"], key=lambda x: x["lo"])
                if (len(bins) == 10 and sum(x["n"] for x in bins) == block["samples"]
                        and all(x["lo"] == i/10 and x["hi"] == (i+1)/10 and x["n"] > 0
                                and math.isfinite(x["mu"]) for i,x in enumerate(bins))):
                    history.append(dict(step=step, mu=[x["mu"] for x in bins]))
            state.update(history=history, history_resume=start, history_end=through)
        ref = sigma_baseline(rows, diagnostics)
        if ref["step"] == end:
            for k in ("start", "step", "min_pct", "pct", "diagnostic"):
                state[k] = ref[k]
    except (OSError, ValueError) as exc:
        print("copy3 sigma reference unavailable:", type(exc).__name__)
    return state


def window_stats(io, lo, hi):
    sub = [p for p in io if lo <= p["s"] <= hi]
    if len(sub) < 2:
        return None
    dts, bos, pfs, ex_n, ex_s = [], 0, 0, 0, 0.0
    for a, b in zip(sub, sub[1:]):
        if b["s"] - a["s"] == 1 and b["t"] and a["t"]:
            dt = b["t"] - a["t"]
            if 0.2 < dt <= 30:
                dts.append(dt)
                # Charge samples to the same accepted intervals as global throughput.
                bos += b["bos"]
                pfs += b["pfs"]
            elif dt > 30:
                ex_n += 1
                ex_s += dt
    if not dts:
        return None
    ds = sorted(dts)
    p50 = ds[len(ds) // 2]
    p95 = ds[min(len(ds) - 1, int(math.ceil(0.95 * len(ds))) - 1)]
    samples = bos + pfs
    seconds = round(sum(dts), 3)  # DATA_IO timestamps have millisecond resolution.
    return {
        "lo": sub[0]["s"], "hi": sub[-1]["s"], "n": len(dts),
        "mean": round(statistics.mean(dts), 3),
        "p50": round(p50, 3), "p95": round(p95, 3),
        "img_s": round(samples / seconds, 2),
        "effective_s": seconds,
        "bos_pct": round(100 * bos / max(1, bos + pfs), 2),
        "bos": bos, "pfs": pfs,
        "last_ts": sub[-1]["t"],
        "ex_n": ex_n, "ex_s": round(ex_s, 1),
    }


def compute_dips(io, ramp):
    """BOS 占比低于 95% 的连续步段（从本次首次全 BOS 起），相邻段合并。"""
    out, cur = [], None
    for p in io:
        if ramp is None or p["s"] < ramp:
            continue
        tot = p["bos"] + p["pfs"]
        pct = (100.0 * p["bos"] / tot) if tot else 100.0
        t = datetime.fromtimestamp(p["t"]).strftime("%H:%M:%S") if p["t"] else None
        if pct < 95.0:
            if cur is None:
                cur = {"lo": p["s"], "hi": p["s"], "t0": t, "t1": t, "min": pct,
                       "pfs": p["pfs"], "qmin": p["q"], "_tend_ts": p["t"]}
            else:
                cur["hi"] = p["s"]; cur["t1"] = t; cur["_tend_ts"] = p["t"]
                cur["min"] = min(cur["min"], pct); cur["pfs"] += p["pfs"]
                if p["q"] is not None:
                    cur["qmin"] = p["q"] if cur["qmin"] is None else min(cur["qmin"], p["q"])
        else:
            if cur:
                cur["min"] = round(cur["min"], 2)
                if out and p["t"] and cur.get("_tend_ts") is not None and (p["t"] - cur["_tend_ts"]) < 90:
                    prev = out[-1]
                    prev["hi"] = cur["hi"]; prev["t1"] = cur["t1"]
                    prev["min"] = min(prev["min"], cur["min"]); prev["pfs"] += cur["pfs"]
                    cands = [x for x in (prev["qmin"], cur["qmin"]) if x is not None]
                    prev["qmin"] = min(cands) if cands else None
                else:
                    out.append(cur)
                cur = None
    if cur:
        cur["min"] = round(cur["min"], 2)
        out.append(cur)
    for x in out:
        x.pop("_tend_ts", None)
    return out[-3:]


def compute_pauses(io, thr=30.0):
    out = []
    for a, b in zip(io, io[1:]):
        if a["t"] and b["t"] and b["s"] - a["s"] == 1:
            dt = b["t"] - a["t"]
            if dt > thr:
                out.append({
                    "step": b["s"],
                    "t0": datetime.fromtimestamp(a["t"]).strftime("%H:%M:%S"),
                    "t1": datetime.fromtimestamp(b["t"]).strftime("%H:%M:%S"),
                    "sec": round(dt, 1),
                })
    return out[-3:]


def series_downsample(io, max_pts=600):
    out, last_s, prev_t = [], io[-1]["s"] if io else 0, None
    for p in io:
        keep = (p["s"] % 5 == 0) or (p["s"] >= last_s - 200)
        dt = None
        if prev_t is not None and p["t"] is not None and p["t"] > prev_t and (p["t"] - prev_t) < 600:
            dt = round(p["t"] - prev_t, 3)
        prev_t = p["t"]
        if not keep:
            continue
        tot = p["bos"] + p["pfs"]
        out.append({
            "s": p["s"], "t": round(p["t"], 1) if p["t"] else None, "dt": dt,
            "bos": round(100 * p["bos"] / tot, 1) if tot else None,
            "q": p["q"], "qcap": p["qcap"], "pfsq": p["pfsq"], "uw": p["uw"],
            "bos_s": p["bos_s"], "pfs_s": p["pfs_s"],
            "bos_mib": p["bos_mib"], "pfs_mib": p["pfs_mib"],
            "deferred": p["deferred"], "retry": p["retry"], "degraded": p["degraded"],
            "fill": p["fill"], "reserved": p["reserved"], "inflight": p["inflight"],
        })
    return out


def loss_series(pts, max_pts=700):
    if not pts:
        return []
    last_s = pts[-1]["s"]
    ema = None
    for p in pts:
        ema = p["l"] if ema is None else (0.08 * p["l"] + 0.92 * ema)
        p["ema"] = round(ema, 6)
    out = [p for p in pts if p["s"] % 2 == 0 or p["s"] >= last_s - 300]
    if len(out) > max_pts:
        step = len(out) / max_pts
        keep, idx = [], 0.0
        while int(idx) < len(out):
            keep.append(out[int(idx)])
            idx += step
        if keep[-1] != out[-1]:
            keep.append(out[-1])
        out = keep
    return out


# ---------------- 验证图 ----------------

def _native_png(src, rel, box=None):
    """Publish the unscaled pixels once per source revision. No JPEG intermediates."""
    import shutil
    import tempfile
    try:
        st = os.stat(src)
        version = f"{st.st_mtime_ns:x}-{st.st_size:x}"
        if box:
            version += "-" + "-".join(map(str, box))
        url = f"{rel}-{version}.png"
        dst = os.path.join(OUT_DIR, url)
        if os.path.isfile(dst) and os.path.getsize(dst):
            return url
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        tmp = None
        try:
            with tempfile.NamedTemporaryFile(dir=os.path.dirname(dst), delete=False) as out:
                tmp = out.name
                if box is None:
                    with open(src, "rb") as f:
                        with Image.open(f) as pic:
                            pic.verify()
                    with open(src, "rb") as f:
                        shutil.copyfileobj(f, out)
                else:
                    with Image.open(src) as grid:
                        x, y, right, bottom = box
                        if not (0 <= x < right <= grid.width and 0 <= y < bottom <= grid.height):
                            raise ValueError("invalid validation bounds")
                        grid.crop(box).save(out, format="PNG", compress_level=4)
            current = os.stat(src)
            if (current.st_mtime_ns, current.st_size) != (st.st_mtime_ns, st.st_size):
                return None
            os.chmod(tmp, 0o644)
            os.replace(tmp, dst)
            return url
        finally:
            if tmp and os.path.exists(tmp):
                os.unlink(tmp)
    except (OSError, ValueError, SyntaxError) as exc:
        print("validation PNG unavailable", os.path.basename(src), type(exc).__name__)
        return None


def _read_json(p):
    try:
        with open(p, encoding="utf-8", errors="replace") as f:
            return json.load(f)
    except Exception:
        return {}


def _prompt_of(meta):
    for k in ("raw_prompts", "prompts"):
        v = meta.get(k)
        if isinstance(v, list) and v:
            s = v[0]
            if isinstance(s, str):
                s = re.sub(r"<\|im_start\|>user\n", "", s)
                s = re.sub(r"<\|im_end\|>.*$", "", s, flags=re.S)
                return s.strip()
    for k in ("prompt", "caption", "text"):
        v = meta.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip()
    return ""


def build_validation():
    """扫描验证图目录，生成无损 PNG 与元数据。返回给前端的索引。"""
    out = {"fixed": {"steps": []}, "valid": {"steps": []}}
    # ---- validation_fixed：固定 16 条 prompt，每 2000 步一批 ----
    froot = os.path.join(EXP_ROOT, "validation_fixed")
    steps = sorted(glob.glob(os.path.join(froot, "step-*")))
    for sd in steps[-FIXED_STEPS:]:
        step = os.path.basename(sd).replace("step-", "").lstrip("0") or "0"
        items = []
        for png in sorted(glob.glob(os.path.join(sd, "*.png"))):
            cid = os.path.basename(png)[:-4]
            meta = _read_json(png[:-4] + ".json")
            rel = f"data/val/fixed/step-{int(step):08d}/{cid}"
            url = _native_png(png, rel)
            if not url:
                continue
            items.append({
                "id": cid,
                "cat": cid.split("-")[0],
                "img": url, "thumb": url,
                "prompt": _prompt_of(meta),
                "seed": meta.get("seed"), "cfg": meta.get("guidance_scale"),
                "steps": meta.get("num_inference_steps"),
                "size": meta.get("pixel_size"),
            })
        if items:
            out["fixed"]["steps"].append({"step": int(step), "n": len(items), "items": items})

    # ---- validation：各 rank 从当批数据采样生成，每 rank 一张拼图 → 按样本拆成 TARGET / GEN 单张 ----
    vroot = os.path.join(EXP_ROOT, "validation")
    vsteps = sorted(glob.glob(os.path.join(vroot, "step-*")))
    for sd in vsteps[-VALID_STEPS:]:
        step = os.path.basename(sd).replace("step-", "").lstrip("0") or "0"
        pngs = sorted(glob.glob(os.path.join(sd, "rank*.png")),
                      key=lambda p: int(re.search(r"rank(\d+)", p).group(1)))
        if not pngs:
            continue
        pick = pngs[:: max(1, len(pngs) // VALID_RANKS)][:VALID_RANKS]
        items = []
        for png in pick:
            rank = int(re.search(r"rank(\d+)", png).group(1))
            meta = _read_json(png[:-4] + ".json")
            ps = meta.get("pixel_size")
            if not ps or len(ps) != 2:
                continue
            h, w = map(int, ps)
            offsets = meta.get("grid_row_offsets") or []
            prompts = meta.get("raw_prompts") or []
            try:
                with Image.open(png) as grid:
                    width, height = grid.size
            except (OSError, ValueError):
                continue
            if width not in (w, 2*w+8):
                continue
            two_col = width == 2*w+8
            base = f"data/val/valid/step-{int(step):08d}/rank{rank}"
            for i, y0 in enumerate(offsets):
                y0 = int(y0)
                if y0 < 0 or y0 + h > height:
                    continue
                prompt = prompts[i] if i < len(prompts) else ""
                cells = [("gen", w + 8)] if two_col else [("gen", 0)]
                if two_col:
                    cells = [("target", 0), ("gen", w + 8)]
                for kind, x0 in cells:
                    rel = f"{base}_s{i + 1}_{kind}"
                    url = _native_png(png, rel, (x0, y0, x0 + w, y0 + h))
                    if not url:
                        continue
                    items.append({
                        "rank": rank, "idx": i + 1, "kind": kind,
                        "img": url, "thumb": url,
                        "w": w, "h": h, "prompt": prompt,
                        "cfg": meta.get("guidance_scale"),
                        "steps": meta.get("num_inference_steps"),
                        "seed": meta.get("seed"),
                    })
        if items:
            out["valid"]["steps"].append({"step": int(step), "n": len(items),
                                          "ranks": len(pick), "items": items})
    return out


def read_cluster(jdir, gpus_per_node=8):
    """从 TRAIN_GC phase=after 解析逐 rank 采样，按 node=rank//8 汇总 32 节点状态。"""
    rounds = {}
    for p in sorted(glob.glob(os.path.join(jdir, "console.node-*.log"))):
        with open(p, encoding="utf-8", errors="replace") as f:
            for line in f:
                if "TRAIN_GC" not in line or "phase=after" not in line:
                    continue
                d = dict(re.findall(r"(\w+)=([\d.]+)", line))
                try:
                    st = int(d["step"]); rk = int(d["rank"])
                except Exception:
                    continue
                rec = rounds.setdefault(st, {})
                def num(k):
                    try: return float(d[k])
                    except Exception: return None
                rec[rk] = {
                    "alloc": num("allocated_mib"), "res": num("reserved_mib"),
                    "rss": num("rss_mib"), "anon": num("anon_mib"),
                    "gc": num("elapsed_ms"),
                }
    history, latest_nodes = [], []
    for st in sorted(rounds):
        rec = rounds[st]
        by_node = {}
        for rk, v in rec.items():
            node = rk // gpus_per_node
            by_node.setdefault(node, []).append(v)
        nodes = []
        for nd in sorted(by_node):
            vs = by_node[nd]
            def col(k): return [v[k] for v in vs if v[k] is not None]
            a, r, rss, anon, gc = col("alloc"), col("res"), col("rss"), col("anon"), col("gc")
            nodes.append({
                "node": nd, "n": len(vs),
                "ranks": [nd * gpus_per_node, nd * gpus_per_node + gpus_per_node - 1],
                "alloc_max": round(max(a)) if a else None,
                "alloc_mean": round(statistics.mean(a)) if a else None,
                "res_max": round(max(r)) if r else None,
                "rss_sum": round(sum(rss)) if rss else None,
                "anon_sum": round(sum(anon)) if anon else None,
                "gc_mean": round(statistics.mean(gc), 1) if gc else None,
            })
        if not nodes:
            continue
        av = [x["alloc_max"] for x in nodes if x["alloc_max"] is not None]
        rm = [x["res_max"] for x in nodes if x["res_max"] is not None]
        rs = [x["rss_sum"] for x in nodes if x["rss_sum"] is not None]
        an = [x["anon_sum"] for x in nodes if x["anon_sum"] is not None]
        gm = [x["gc_mean"] for x in nodes if x["gc_mean"] is not None]
        hist = {
            "step": st, "nodes": len(nodes), "ranks": len(rec),
            "alloc_max": round(max(av)) if av else None,
            "alloc_min": round(min(av)) if av else None,
            "alloc_mean": round(statistics.mean(av)) if av else None,
            "res_max": round(max(rm)) if rm else None,
            "rss_sum_max": round(max(rs)) if rs else None,
            "anon_sum_max": round(max(an)) if an else None,
            "gc_mean": round(statistics.mean(gm), 1) if gm else None,
            "gc_max": round(max(x["gc_mean"] for x in nodes if x["gc_mean"] is not None), 1) if gm else None,
        }
        history.append(hist)
        latest_nodes = nodes
    return {
        "source": "TRAIN_GC phase=after 逐 rank 采样（node = rank // 8，每节点 8 GPU）",
        "gpus_per_node": gpus_per_node,
        "latest": {
            "step": history[-1]["step"] if history else None,
            "nodes": latest_nodes,
            "summary": history[-1] if history else None,
        },
        "history": history[-120:],
    }


# Host network counters cannot distinguish BOS, PFS and other traffic.
# Count only masters. The eight Ethernet ports on this fleet provide a
# separate upper bound. Some expose netdev counters but no netclass flags,
# so do not infer bond membership from flags or add ports to the rates.
BONDS = ("bond0", "bond_stor")
PORTS = ("eno12399", "eno12409", "eno8303", "eno8403", "enp27s0f0", "enp27s0f1",
         "enp157s0f0np0", "enp157s0f1np1")
NET_FIELD = re.compile(
    r'^node_network_(flags|up|carrier_changes_total|iface_id|speed_bytes|receive_bytes_total|transmit_bytes_total)'
    r'\{device="([^"]+)"\}[ \t]+(\S+)[ \t]*\r?$', re.M)


def net_int(token):
    # Preserve the decimal value exported, including scientific notation.
    try:
        v = Decimal(token)
        if v.is_finite() and 0 <= v < 2**64 and v == v.to_integral_value():
            return int(v)
    except InvalidOperation:
        pass
    return None


def network_sample(text, stamp):
    metrics = {}
    for key, device, token in NET_FIELD.findall(text):
        if device in BONDS or device in PORTS:
            k = (device, key)
            metrics[k] = net_int(token) if k not in metrics else None
    boot = re.findall(r'^node_boot_time_seconds[ \t]+(\S+)', text, re.M)
    duration = re.findall(r'^node_scrape_collector_duration_seconds\{collector="netdev"\}[ \t]+(\S+)', text, re.M)
    if len(boot) != 1 or len(duration) != 1:
        return None
    sample = {"t": stamp, "boot": net_int(boot[0]), "skew": float(duration[0])}
    if not sample["boot"] or not 0 <= sample["skew"] < 8:
        return None
    for dev in BONDS:
        flags = metrics.get((dev, "flags"))
        if (flags is None or flags & 0xC01 != 0x401 or
                metrics.get((dev, "up")) != 1):
            return None
        sample[dev] = [metrics.get((dev, k)) for k in (
            "iface_id", "receive_bytes_total", "transmit_bytes_total", "speed_bytes", "carrier_changes_total")]
    sample["ports"] = {d: [metrics.get((d, k)) for k in ("receive_bytes_total", "transmit_bytes_total")]
                       for d in PORTS}
    return sample


def check_network_pair(a, b):
    if not b:
        return "网卡缺测或离线"
    if not a or "ports" not in a:
        return "等待连续采样"
    if a["boot"] != b["boot"]:
        return "主机重启"
    if not 10 <= b["t"] - a["t"] <= 300:
        return "采样间隔异常"
    for sample in (a, b):
        ids = [sample[d][0] for d in BONDS]
        if not all(ids) or len(set(ids)) != len(ids):
            return "接口标识缺失或重复"
    for d in BONDS:
        x, y = a[d], b[d]
        if x[0] != y[0] or x[4] is None or x[4] != y[4]:
            return d + " 接口变更或链路中断"
        if not x[3] or x[3] != y[3]:
            return d + " 链路速率缺失或变化"
    return None


def direction_rate(a, b, index):
    dt = b["t"] - a["t"]
    total = capacity = 0
    for d in BONDS:
        start, end = a[d][index], b[d][index]
        if start is None or end is None:
            return None, d + " 计数缺失"
        delta = end - start
        if delta < 0:
            return None, d + " 计数回退"
        speed = b[d][3]  # node_network_speed_bytes is bytes per second
        if delta > speed * dt:
            return None, d + " 超出链路速率"
        total += delta
        capacity += speed

    # Bond counters can jump even below line rate. Check against the sum
    # of all physical Ethernet deltas, allowing for non-simultaneous reads
    # within both netdev scrapes at full link speed. Never substitute ports.
    physical = 0
    for d in PORTS:
        start, end = a["ports"][d][index-1], b["ports"][d][index-1]
        if start is None or end is None:
            return None, "物理口缺测"
        if end < start:
            return None, "物理口计数回退"
        physical += end - start
    if total > physical + capacity * (a["skew"] + b["skew"]):
        return None, "超出物理口增量"
    return total * 8 / dt / 1e9, None


def network_rate(nodes, previous, job, expected):
    old = previous.get("nodes", []) if previous.get("network_job") == job else []
    keys = ("host", "pod", "node")
    def identity(n):
        return tuple(n.get(k) for k in keys)

    def ambiguous(rows):
        counts = {k: Counter(n.get(k) for n in rows) for k in keys}
        return {identity(n) for n in rows if any(counts[k][n.get(k)] > 1 for k in keys)}

    prior = {identity(n): n.get("net") for n in old}
    duplicates = ambiguous(nodes) | ambiguous(old)
    rates = {"rx": [], "tx": []}
    reasons = {k: Counter() for k in rates}
    spans = []
    both = 0
    for n in nodes:
        ident = identity(n)
        a, b = prior.get(ident), n.get("net")
        if not n.get("host") or not n.get("pod") or not 0 <= n["node"] < expected:
            problem = "节点标识异常"
        elif ident in duplicates:
            problem = "重复节点"
        elif old and ident not in prior:
            problem = "节点或任务实例变更"
        else:
            problem = check_network_pair(a, b)
        good = 0
        for index, key in enumerate(("rx", "tx"), 1):
            rate, reason = (None, problem) if problem else direction_rate(a, b, index)
            if reason:
                reasons[key][reason] += 1
            else:
                rates[key].append(rate)
                good += 1
        if good:
            spans.append(b["t"] - a["t"])
            both += good == 2

    result = {"version": 2, "covered": both, "sampled": sum(bool(n.get("net")) for n in nodes),
              "min_s": round(min(spans), 2) if spans else None,
              "max_s": round(max(spans), 2) if spans else None}
    for key, values in rates.items():
        if expected > len(nodes):
            reasons[key]["节点未上报"] += expected - len(nodes)
        result[key + "_covered"] = len(values)
        result[key + "_gbps"] = round(sum(values), 9) if values else None
        result[key + "_excluded"] = dict(reasons[key])
    return result


def network_windows(history, job, expected):
    """Recheck adjacent raw samples, never trust a cached aggregate alone."""
    result = {}
    if not history or history[-1].get("network_job") != job:
        return result

    def inventory(snap):
        return {(n.get("host"), n.get("pod"), n.get("node")): n.get("net")
                for n in snap.get("nodes", [])}

    current = inventory(history[-1])
    for i in range(len(history) - 1, 0, -1):
        left, right = history[i-1], history[i]
        if left.get("network_job") != job or right.get("network_job") != job:
            break
        try:
            if not 0 < right["time"] - left["time"] <= 330 or right["time"] > time.time() + 5:
                continue
            prior = inventory(right)
            # An inventory change ends this history. Never splice hosts, jobs or devices.
            if current and prior and prior.keys() != current.keys():
                break
            if any(x and y and (x["boot"] != y["boot"] or
                   any(x[d][0] != y[d][0] for d in BONDS))
                   for k, x in prior.items() for y in (current.get(k),)):
                break
            # Older unversioned snapshots are usable only if the raw evidence
            # supports the same per-link and physical checks. A bare bond
            # counter cannot prove a below-line-rate jump is legitimate.
            if not any(n.get("net") and "ports" in n["net"] for n in right["nodes"]):
                continue
            if any(abs(n["net"]["t"] - s["time"]) > 60
                   for s in (left, right) for n in s["nodes"] if n.get("net")):
                continue
            rates = network_rate(right["nodes"], left, job, expected)
            for key in ("rx", "tx"):
                if key not in result and rates[key + "_covered"]:
                    result[key] = {"job": job, "time": right["time"], "at": right["time_bjt"],
                                   "min_s": rates["min_s"], "max_s": rates["max_s"],
                                   "count": rates[key + "_covered"], "gbps": rates[key + "_gbps"],
                                   "excluded": rates[key + "_excluded"]}
            if len(result) == 2:
                break
        except (KeyError, TypeError, ValueError, IndexError, ArithmeticError):
            continue
    return result


def running_job(jobname):
    """通过 AIHC 客户端动态获取当前作业 32 个宿主 IP，再抓 node_exporter(9100) 与 DCGM(9400)。"""
    if not (os.path.exists(AIHC_SCRIPT) and os.path.exists(AIHC_CRED)):
        return None
    sys.path.insert(0, os.path.dirname(AIHC_SCRIPT))
    from aihc import Client
    from ib_guard_status import platform_name
    jobname = platform_name(jobname)
    c = Client(AIHC_CRED)
    found = [j for j in c.find(jobname) if j.get("name") == jobname and j.get("status") == "Running"]
    if len(found) != 1:
        return None
    job = c.get(found[0]["jobId"])
    if (job.get("jobId") == found[0]["jobId"] and job.get("name") == jobname
            and job.get("status") == "Running"):
        return job


def probe_hosts(jobname, expected, job, hist):
    pods = [p for p in job["podList"]["pods"] if p.get("podStatus", {}).get("podPhase") == "Running"]
    rows = []
    for p in pods:
        pod = p["objectMeta"]["name"]
        m = re.search(r"-(master|worker)-(\d+)$", pod)
        idx = 0 if (m and m.group(1) == "master") else (1 + int(m.group(2)) if m else -1)
        if job.get("guard_nodes"):
            if idx not in job["guard_nodes"]:
                continue
            idx = job["guard_nodes"].index(idx)
        rows.append((idx, pod, p.get("nodeName")))
    rows.sort()
    opener = build_opener(ProxyHandler({}))

    def grab(host, port):
        with opener.open("http://%s:%d/metrics" % (host, port), timeout=8) as r:
            return r.read().decode("utf-8", errors="replace")

    def one(s, pat):
        m = re.search(pat, s, re.M)
        return float(m.group(1)) if m else None

    def many(s, pat):
        return [float(x) for x in re.findall(pat, s, re.M)]

    def probe(row):
        idx, pod, host = row
        out = {"node": idx, "host": host, "pod": pod}
        try:
            t = grab(host, 9100)
            try:
                out["net"] = network_sample(t, time.time())
            except (ValueError, OverflowError):
                out["net"] = None
            av, tot = one(t, r"^node_memory_MemAvailable_bytes\s+(\S+)"), one(t, r"^node_memory_MemTotal_bytes\s+(\S+)")
            oom, load = one(t, r"^node_vmstat_oom_kill\s+(\S+)"), one(t, r"^node_load1\s+(\S+)")
            out.update(mem_avail=round(av / 2**30, 2) if av is not None else None,
                       mem_total=round(tot / 2**30, 2) if tot is not None else None,
                       oom=int(oom) if oom is not None else None,
                       load1=round(load, 2) if load is not None else None)
        except Exception as e:
            out["err9100"] = type(e).__name__
        try:
            t = grab(host, 9400)
            util, temp = many(t, r"^DCGM_FI_DEV_GPU_UTIL\{[^}]*\}\s+(\S+)"), many(t, r"^DCGM_FI_DEV_GPU_TEMP\{[^}]*\}\s+(\S+)")
            pwr = many(t, r"^DCGM_FI_DEV_POWER_USAGE\{[^}]*\}\s+(\S+)")
            free, used = many(t, r"^DCGM_FI_DEV_FB_FREE\{[^}]*\}\s+(\S+)"), many(t, r"^DCGM_FI_DEV_FB_USED\{[^}]*\}\s+(\S+)")
            out.update(gpus=len(util),
                       util_mean=round(sum(util) / len(util), 1) if util else None,
                       util_max=round(max(util), 1) if util else None,
                       temp_max=round(max(temp), 1) if len(temp) == len(util) and util else None,
                       power_sum=round(sum(pwr), 1) if len(pwr) == len(util) and util else None,
                       fb_free_min=round(min(free) / 1024, 2) if free else None,
                       fb_used_max=round(max(used) / 1024, 2) if len(used) == len(util) and util else None)
        except Exception as e:
            out["err9400"] = type(e).__name__
        return out

    with ThreadPoolExecutor(20) as pool:
        nodes = list(pool.map(probe, rows))

    # OOM 为整机累计计数，按节点取增量（并处理重启归零）
    hfile = os.path.join(DATA_DIR, "probe_history.json")
    prev = {x["host"]: x.get("oom") for x in (hist[-1]["nodes"] if hist else [])}
    for n in nodes:
        po = prev.get(n["host"])
        cur = n.get("oom")
        if po is not None and cur is not None:
            n["oom_delta"] = max(0, cur - po) if cur >= po else 0
        else:
            n["oom_delta"] = None

    def agg(k, fn):
        v = [n[k] for n in nodes if n.get(k) is not None]
        return fn(v) if v else None

    snap = {
        "time": time.time(),
        "time_bjt": datetime.fromtimestamp(time.time()).strftime("%Y-%m-%d %H:%M:%S"),
        "network_job": jobname, "job_id": job["jobId"],
        "network": network_rate(nodes, hist[-1] if hist else {}, jobname, expected),
        "nodes_ok": sum(1 for n in nodes if "err9100" not in n and "err9400" not in n),
        "nodes": nodes,
        "summary": {
            "hosts": len(nodes),
            "gpus": sum(n.get("gpus", 0) for n in nodes),
            "util_mean": agg("util_mean", lambda v: round(sum(v) / len(v), 2)),
            "util_min": agg("util_mean", min),
            "util_max": agg("util_max", max),
            "temp_max": agg("temp_max", max),
            "temp_mean": agg("temp_max", lambda v: round(sum(v) / len(v), 2)),
            "power_total": agg("power_sum", lambda v: round(sum(v), 1)),
            "mem_avail_min": agg("mem_avail", min),
            "mem_avail_mean": agg("mem_avail", lambda v: round(sum(v) / len(v), 2)),
            "fb_free_min": agg("fb_free_min", min),
            "fb_used_max": agg("fb_used_max", max),
            "oom_delta_sum": agg("oom_delta", sum),
        },
    }
    hist.append(snap)
    hist = hist[-180:]
    tmp = hfile + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(hist, f, ensure_ascii=False, separators=(",", ":"))
    os.replace(tmp, hfile)
    return {"latest": snap, "history": hist}


HISTORY_CHAIN = [
    "multi_pretrain-128node-qwen3p59b-part3-stream-copy2-master-0_23456",
    "multi_pretrain-128node-qwen3p59b-part3-stream-1215-copy2-master-0_23456",
    "multi_pretrain-128node-qwen3p59b-part3-stream-1215-copy4-master-0_23456",
]


def launch_info(path):
    info = {}
    with open(os.path.join(path, "console.node-0.log"), encoding="utf-8", errors="replace") as f:
        for line in f:
            match = re.search(r"\[(training|model)\] (\{.*\})", line)
            if match:
                info[match[1]] = json.loads(match[2])
            if len(info) == 2 or f.buffer.tell() > 4000000:
                break
    return info


def useful_flops(m, d):
    # DiT matmul convention of optimizations/mhc_monitoring.py. Use useful
    # tokens only. The window records mean text length, not pairwise lengths.
    n = int(d["diagnostics/samples"])
    if not n or d["diagnostics/nonfinite_samples"]:
        raise ValueError("incomplete diagnosis")
    w, f, layers = m["dim"], m["ffn_dim"], m["layers"]
    ref = m.get("text_trans", {})
    depth = ref.get("layers", 2) if ref.get("enabled") else 0
    patch = math.prod(m["patch_size"])
    # Wan2.2 TI2V image VAE in this experiment has spatial compression 16.
    image = square = count = 0
    text = text_n = 0
    for key, num in d.items():
        size = re.fullmatch(r"diagnostics/resolution/(\d+)x(\d+)/samples", key)
        if size and num:
            length = int(size[1])*int(size[2])/(16*16*patch)
            image += num*length
            square += num*length*length
            count += num
        if key.startswith("diagnostics/all/") and key.endswith("/text_tokens_mean"):
            samples = d[key.rsplit("/", 1)[0]+"/samples"]
            text += num*samples
            text_n += samples
    if count != n or text_n != n or not math.isfinite(text):
        raise ValueError("missing token counts")
    t = text/n
    main = 6*layers*(4*w*w+2*w*f)*(image+text)
    attn = 12*layers*w*(square+2*t*image+n*t*t)
    refinement = (6*depth*(4*w*w+3*w*f)+4*m["text_dim"]*w)*text+12*depth*w*n*t*t
    proj = patch*w*(4*m["in_channels"]+6*m["out_channels"])*image
    # The unrounded mean times the bucket count recovers the text mask sum.
    if abs(text-round(text)) > 1e-4 or image != int(image) or text < 0:
        raise ValueError("inconsistent token totals")
    return n, main+attn+refinement+proj, int(image), round(text)


def compute_summary(parts, io):
    result = {}
    try:
        launch = launch_info(parts[-1][0])
        period = launch["training"].get("checkpointing_steps", 1000)
        if type(period) is int and period > 0:
            result["period"] = period
            for row in reversed(io):
                step = row["s"]
                if not row["t"] or step % period:
                    continue
                # EMA is written after the state and plain weights. Ignore
                # leftover files from an earlier run at the same step.
                ck = os.path.join(EXP_ROOT, "checkpoints")
                name = f"step-{step:08d}.safetensors"
                ema = os.path.join(ck, "ema", name)
                weights = os.path.join(ck, "weights", name)
                if os.path.isfile(ema) and os.path.isfile(weights):
                    stamp = os.path.getmtime(ema)
                    if row["t"] <= os.path.getmtime(weights) <= stamp:
                        result.update(saved=step, save_seconds=round(stamp-row["t"], 2))
                        break
        # 最近一次完整落盘的 checkpoint（weights 与 EMA 文件都在），给出可复制的完整路径。
        ck = os.path.join(EXP_ROOT, "checkpoints")
        try:
            complete = []
            for fn in os.listdir(os.path.join(ck, "weights")):
                m = re.fullmatch(r"step-(\d+)\.safetensors", fn)
                if m and os.path.isfile(os.path.join(ck, "ema", fn)):
                    complete.append(int(m.group(1)))
            if complete:
                last = max(complete)
                name = f"step-{last:08d}.safetensors"
                result["saved"] = last
                result["saved_path"] = os.path.join(ck, "ema", name)
                result["saved_ema"] = os.path.join(ck, "ema", name)
                result["saved_weights"] = os.path.join(ck, "weights", name)
                result["saved_state"] = os.path.join(ck, "state", f"step-{last}")
        except OSError:
            pass
        gpu = 0
        boundary = 0
        for path, meta, end, records in parts:
            if boundary != meta["resume_step"]:
                raise ValueError("incomplete chain")
            with open(train_path(path), encoding="utf-8", errors="replace") as log:
                first = ts_of(log.readline().split("|")[0].strip())
                cards = re.search(r"\bworld_size=(\d+)", log.read(600000))
            if not first or not cards or int(cards[1]) != meta["world_size"]:
                raise ValueError("unknown job boundary")
            if end is None:
                result.update(previous_gpu_h=gpu, start=first, cards=int(cards[1]))
            else:
                if not records.get("time") or records["time"] <= first:
                    raise ValueError("missing checkpoint time")
                gpu += (records["time"]-first)*int(cards[1])/3600
                boundary = end
        total = samples = images = texts = 0
        for path, meta, end, records in parts:
            model = (launch if end is None else launch_info(path))["model"]
            last = meta["resume_step"]
            if end is None:
                result.update(previous_samples=samples, previous_flops=total,
                              tokens=dict(step=last, samples=samples, image=images, text=texts,
                                          before=images+texts))
            for line in records["sigma"]:
                step, raw = line.split("sigma_diagnostics step=", 1)[1].split(" metrics=", 1)
                step = int(step)
                if step > (end if end is not None else io[-1]["s"] if io else last):
                    break
                diag = json.loads(raw)
                if step-last != diag["diagnostics/window_updates"]:
                    raise ValueError("diagnostic gap")
                count, estimate, image, text = useful_flops(model, diag)
                images += image
                texts += text
                samples += count
                total += estimate
                last = step
                if end is None:
                    result.update(samples=samples, flops=total, per_sample=estimate/count, through=step)
                    result["tokens"].update(step=step, samples=samples, image=images, text=texts)
            if end is not None and last != end:
                raise ValueError("uncovered history")
    except (OSError, KeyError, ValueError, IndexError, TypeError, ArithmeticError, AttributeError) as exc:
        print("compute summary incomplete:", type(exc).__name__, file=sys.stderr)
    return result



def read_loss_chain(jdir, jm, current, segments=None):
    """Walk backwards through this run. A checkpoint owns its last step."""
    boundary = jm["resume_step"]
    parts = [(jm["alias"], True, [p for p in current if boundary is None or p["s"] > boundary])]
    if boundary and jm["swan_run"] and jm["start_bjt"]:
        candidates = []
        for lg in glob.glob(os.path.join(LOG_ROOT, "multi_pretrain-*-master-0_23456", "train.log")):
            d = os.path.dirname(lg)
            if d == jdir:
                continue
            meta = job_meta(d)
            if (meta["swan_run"] == jm["swan_run"] and meta["start_bjt"]
                    and meta["start_bjt"] < jm["start_bjt"] and meta["resume_step"] is not None):
                candidates.append((meta["start_bjt"], d, meta))
        for _, d, meta in sorted(candidates, reverse=True):
            lo = meta["resume_step"]
            if lo >= boundary:
                continue
            records = {"sigma": []}
            pts = [p for p in read_loss(d, records, boundary)[0] if lo < p["s"] <= boundary]
            if not pts or pts[-1]["s"] < boundary - 5:
                continue
            if segments is not None:
                segments.insert(0, (d, meta, boundary, records))
            parts.append((meta["alias"], False, pts))
            boundary = lo
            if not boundary:
                break
    out, metas = [], []
    for run, cur, rows in reversed(parts):
        unique = {p["s"]:p for p in rows}
        if not unique:
            continue
        steps = sorted(unique)
        metas.append(dict(run=run,cur=cur,pts=len(steps),to=steps[-1],**{"from":steps[0]}))
        # Preserve both endpoints, including the actual rollback boundary.
        cap = 1500 if cur else 400
        if len(steps) > cap:
            steps = [steps[round(i*(len(steps)-1)/(cap-1))] for i in range(cap)]
        for st in steps:
            p = unique[st]
            out.append(dict(s=st,l=p["l"],lr=p["lr"],sig=p["sig"],run=run,cur=int(cur)))
    return out, metas


def checkpoint_samples(step):
    """Read only the safetensors header of the resumed weights, never tensor data."""
    if step == 0:
        return 0
    if step is None or step < 0:
        return None
    filename = os.path.join(EXP_ROOT, "checkpoints", "weights", f"step-{step:08d}.safetensors")
    try:
        with open(filename, "rb") as f:
            n = int.from_bytes(f.read(8), "little")
            if not 0 < n <= 16 * 1024**2:
                return None
            meta = json.loads(f.read(n))["__metadata__"]
        count = int(meta["samples_seen"])
        if int(meta["step"]) == step and count >= 0:
            return count
    except (OSError, ValueError, KeyError, TypeError):
        return None


def sample_sum(data, scope):
    counts = [data.get(f"global_{scope}_{key}_samples") for key in ("bos", "pfs", "unknown")]
    if all(type(n) is int and n >= 0 for n in counts):
        return sum(counts)


def training_progress(jm, io, step, target):
    """Use the exact restore boundary and unsampled, completed DATA_IO windows."""
    resume = jm["resume_step"]
    base = checkpoint_samples(resume)
    session = None
    latest = io[-1] if io else {}
    if (resume is not None and latest.get("s") == step and step > resume and
            len(io) == step - resume and
            all(p["s"] == i and p["samples"] is not None
                for i, p in enumerate(io, resume + 1))):
        consumed = sum(p["samples"] for p in io)
        if latest["run_samples"] in (None, consumed):
            session = consumed
    # The initial run and its first checkpoint belong to this experiment.
    # Do not infer a start for a partial history or an unrelated restart.
    start = None
    if resume == 0:
        start = jm["start_bjt"]
    elif base is not None and resume >= 2000:
        try:
            first = job_meta(os.path.join(LOG_ROOT, HISTORY_CHAIN[0]))
            initial = checkpoint_samples(2000)
            if (first["resume_step"] == 0 and initial and base >= initial and
                    first["swan_run"] and first["swan_run"] == jm["swan_run"]):
                start = first["start_bjt"]
        except OSError:
            pass
    rate = progress_window(io, step, target)
    return {"baseline": base, "session": session, "resume": resume,
            "samples": base + session if base is not None and session is not None else None,
            "chain_start_bjt": start, "target": target, "window": rate,
            "as_of": latest.get("t") if latest.get("s") == step else None}



def progress_window(io, step, target):
    latest = io[-1] if io else {}
    # 2,000 updates cover a checkpoint period. Include every real gap, even >600s.
    window = io[-2001:]
    rate = None
    if (target and len(window) >= 21 and latest["s"] == step and
            all(a["t"] and b["t"] and a["t"] < b["t"] and a["s"] + 1 == b["s"]
                for a, b in zip(window, window[1:]))):
        rate = {"steps": len(window)-1, "seconds": latest["t"] - window[0]["t"]}
    return rate


def session_key(jdir, jm):
    path = train_path(jdir)
    inode = os.stat(path).st_ino if path != os.devnull else 0
    return f"{jm['name']}:{inode}:{jm['start_bjt']}"


def headline(io, loss, nonfinite, now):
    last_s = max([p["s"] for p in io] + [p["s"] for p in loss] + [0])
    last_ts = max([p["t"] for p in io if p["t"]] + [p["t"] for p in loss if p["t"]] + [0])
    age = now - last_ts if last_ts else None
    running = age is not None and 0 <= age < 180

    cur = window_stats(io, last_s - 99, last_s)
    prev = window_stats(io, last_s - 199, last_s - 100)
    lr_tail = [p["lr"] for p in loss[-40:] if p["lr"] is not None]
    l_tail = [p["l"] for p in loss if last_s - 199 < p["s"] <= last_s]
    l_prev = [p["l"] for p in loss if last_s - 299 < p["s"] <= last_s - 200]
    sig_tail = [p["sig"] for p in loss if p["sig"] is not None and last_s - 199 < p["s"] <= last_s]

    return {
        "now": {
            "step": last_s or None, "last_ts": last_ts or None,
            "last_loss": loss[-1]["l"] if loss else None,
            "last_loss_step": loss[-1]["s"] if loss else None,
            "lr": lr_tail[-1] if lr_tail else None,
            "sigma_mean": round(statistics.mean(sig_tail), 5) if sig_tail else None,
            "nonfinite": nonfinite, "n_loss_pts": len(loss),
            "last_ts_bjt": datetime.fromtimestamp(last_ts).strftime("%Y-%m-%d %H:%M:%S") if last_ts else None,
            "age_sec": round(age, 3) if age is not None else None,
            "running": running,
            "status": "waiting" if age is None else "red" if age >= 600 else "amber" if age >= 180 else "ok",
        },
        "cur": cur, "prev": prev,
        "loss_tail_mean": round(statistics.mean(l_tail), 6) if l_tail else None,
        "loss_prev_mean": round(statistics.mean(l_prev), 6) if l_prev else None,
    }


def ensure_tail():
    # Only the dedicated source loop owns the tailer. A local lock excludes duplicates.
    from pathlib import Path
    import subprocess
    root = Path("/root/train-monitor")
    try:
        if int((root / "update.pid").read_text()) != os.getppid():
            return
        with (root / "live.log").open("ab") as log:
            subprocess.Popen([sys.executable, "-Bu", str(root / "live_tail.py"), OUT_DIR],
                             stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)
    except (OSError, ValueError) as exc:
        print("live tail unavailable:", exc)


def recent_peer_samples(history):
    """Previous four distinct probes, same job and node placement only."""
    if not history:
        return []
    last = history[-1]
    if not last.get("job_id"):
        return []
    hosts = {n["node"]: n.get("host") for n in last["nodes"]}
    fields = ("node", "gpus", "util_mean", "temp_max", "power_sum",
              "fb_used_max", "mem_total", "mem_avail", "load1")
    out = []
    end = last["time"]
    for sample in reversed(history[:-1]):
        if (sample.get("job_id") != last["job_id"] or
                sample.get("network_job") != last.get("network_job") or
                not 0 < end - sample["time"] <= 300):
            break
        nodes = [{k: n.get(k) for k in fields} for n in sample["nodes"]
                 if n.get("host") and n["host"] == hosts.get(n["node"])]
        out.append({"time": sample["time"], "nodes": nodes})
        end = sample["time"]
        if len(out) == 4:
            break
    return out[::-1]


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    now = time.time()
    started = now
    jdir = discover_job()
    jm = job_meta(jdir)
    try:
        from ib_guard_status import publish, attempt_nodes
        publish(jdir, DATA_DIR)
        jm["guard_nodes"] = attempt_nodes(jdir)
    except Exception as err:
        print("IB guard status unavailable", type(err).__name__)
    key = session_key(jdir, jm)
    observed = time.time()
    records = {"sigma": []}
    segments = [(jdir, jm, None, records)]
    loss, nonfinite = read_loss(jdir, records)
    io = read_io(jdir)
    loss_chain, chain_meta = read_loss_chain(jdir, jm, loss, segments)
    compute = compute_summary(segments, io)
    chains_at = time.time()
    gc = read_gc(jdir)
    cluster = read_cluster(jdir)
    sigma = read_sigma(jdir)
    logs_at = time.time()
    cached = []
    job = None
    try:
        job = running_job(jm["name"])
    except Exception as e:
        print("AIHC unavailable:",type(e).__name__)
    if job and jm.get("guard_nodes"):
        job = dict(job, guard_nodes=jm["guard_nodes"])
    job_id = job["jobId"] if job else None
    cluster["probe"] = None
    if job:
        try:
            with open(os.path.join(DATA_DIR,"probe_history.json"),encoding="utf-8") as f:
                rows = json.load(f)
            for row in reversed(rows):
                if row.get("network_job") != jm["name"] or row.get("job_id") != job_id:
                    break
                cached.append(row)
            cached.reverse()
        except (OSError,ValueError):
            cached = []
        previous = cached[-1] if cached else {}
        threshold = 100 if previous.get("network",{}).get("covered") else 55
        if (previous.get("network",{}).get("version") == 2
                and 0 <= time.time()-previous["time"] < threshold):
            cluster["probe"] = {"latest":previous,"history":cached}
        else:
            try:
                cluster["probe"] = probe_hosts(jm["name"], jm["nodes"], job, cached)
            except Exception as e:
                print("probe fail:",type(e).__name__)
        try:
            import ib_collector
            ib_collector.collect_ib(job, jm, DATA_DIR, jdir=jdir)
        except Exception as e:
            print("ib collect fail:", type(e).__name__, e)
    try:
        import caption_dist
        exp_root = os.path.dirname(os.path.dirname(os.path.abspath(jdir))) if jdir else caption_dist.DEFAULT_EXP_DIR
        caption_dist.build_caption_dist(exp_dir=exp_root, data_dir=DATA_DIR)
    except Exception as e:
        print("caption_dist fail:", type(e).__name__, e)
    history = (cluster.get("probe") or {}).get("history") or cached
    cluster["network_windows"] = network_windows(history, jm["name"], jm["nodes"])
    # Keep the full history aggregated and a short per-node comparison window.
    if cluster.get("probe"):
        pr = cluster["probe"]
        pr["peer_samples"] = recent_peer_samples(pr["history"])
        pr["history"] = [{k: v for k, v in sample.items() if k != "nodes"}
                         for sample in pr["history"]]
        for node in pr["latest"].get("nodes", []):
            node.pop("net", None)
    now = time.time()
    summary = headline(io, loss, nonfinite, now)
    last_s = summary["now"]["step"] or 0
    running = summary["now"]["running"]
    cur = summary["cur"]
    try:
        val = build_validation()
    except Exception as e:
        print("validation fail:", e)
        val = {"fixed": {"steps": []}, "valid": {"steps": []}}

    target = read_total_steps(jdir)
    ramp = next((p["s"] for p in io if p["bos"] and not p["pfs"]), None)
    first = io[0] if io else None
    data = {
        "progress": training_progress(jm, io, last_s, target),
        "generated_at": now,
        "generated_bjt": datetime.fromtimestamp(now).strftime("%Y-%m-%d %H:%M:%S"),
        "job": {
            "name": jm["name"], "alias": jm["alias"], "id": job_id,
            "restore": jm["restore"], "ramp": ramp,
            "first_io": {"step":first["s"],"time":datetime.fromtimestamp(first["t"]).strftime("%H:%M:%S")} if first and first["t"] else None,
            "first_bos": next((p["s"] for p in io if p["bos"]), None),
            "phase": None if last_s else ("等待首步" if jm["start_bjt"] else "等待训练日志"),
            "aihc_start": datetime.fromisoformat(job["runningAt"].replace("Z","+00:00")).astimezone().strftime("%Y-%m-%d %H:%M:%S") if job and job.get("runningAt") else None,
            "mode": f"{jm['world_size']} 卡主训",
            "world_size": jm["world_size"], "nodes": jm["nodes"],
            "start_bjt": jm["start_bjt"],
            "resume_from": jm["resume_step"],
            "total_steps": target,
            "log_dir": jdir, "config_path": CONFIG_PATH,
            "swanlab_project": "giga-exp-image",
            "swanlab_url": "https://swanlab.cn/@lucas-oh/giga-exp-image"
                            + ("/runs/" + jm["swan_run"] if jm["swan_run"] else ""),
        },
        **summary,
        "agent_model": agent_model(),
        "observed_at": observed,
        "session_key": key,
        "series": {"loss": loss_series(loss), "loss_chain": loss_chain, "io": series_downsample(io)},
        "chain_meta": chain_meta,
        "compute": compute,
        "sigma": sigma,
        "sigma_baseline": sigma_reference(jm, chain_meta, io, sigma),
        "dips": compute_dips(io, ramp),
        "pauses": compute_pauses(io),
        "gc": gc,
        "cluster": cluster,
        "gc_summary": {
            "rounds": len(gc),
            "ranks_covered_last": gc[-1]["n"] if gc else 0,
            "amax": max([g["amax"] for g in gc], default=None),
            "amin": min([g["amin"] for g in gc], default=None),
            "rmax": max([g["rmax"] or 0 for g in gc], default=None) if gc else None,
            "rssmax": max([g["rssmax"] or 0 for g in gc], default=None) if gc else None,
            "anonmax": max([g["anonmax"] or 0 for g in gc], default=None) if gc else None,
            "gmax_ms": max([g["gmax"] or 0 for g in gc], default=None) if gc else None,
            "smin": gc[0]["s"] if gc else None, "smax": gc[-1]["s"] if gc else None,
        },
        "val": val,
        "compare": [
            {"key": "cur", "label": f"当前（{jm['alias']}）",
             "sub": f"{jm['world_size']} 卡 · {jm['nodes']} 节点", "win": cur,
             "loss_mean": summary["loss_tail_mean"]},
            {"key": "d0", "label": "Dense 基线 (1215)", "sub": "160 卡 · 20 节点 · 12-15 04:03 起",
             "win": {"mean": 5.33913, "p50": 5.381, "p95": 5.884, "img_s": 479.48,
                     "bos_pct": 95.0, "lo": 2458, "hi": 2557},
             "loss_mean": 0.245101, "last_step": 2557, "note": "未跑满，末条日志 04:56:00"},
            {"key": "d1", "label": "Dense+EMA copy1 (1215)", "sub": "160 卡 · 20 节点 · 12-15 05:00 起",
             "win": {"mean": 5.36738, "p50": 5.4885, "p95": 7.119, "img_s": 476.96,
                     "bos_pct": 95.0, "lo": 2458, "hi": 2557},
             "loss_mean": 0.245562, "last_step": 2685, "note": "06:02:43 人工终止"},
        ],
        "caveats": [
            "对照组窗口的卡数（256 vs 160）、步段、BOS 占比均不同，吞吐与步时差异不可当作单一优化点的收益。",
            "恢复点与优化器、EMA 状态按当前作业启动日志分别核对。",
            "显存数据来自 TRAIN_GC phase=after 的单进程定期采样（每 200 步一次），不是全程峰值；allocated / reserved 各列独立取最大值，不能相加。",
            "MFU、全程显存峰值无可靠数据源。宿主机内存仅展示当前作业实采。",
            "σ 分桶 Loss 来自 rank0 的 Sigma 诊断（每 100 步一个窗口，10 个桶），是 rank0 视角的窗口统计，不是全局逐样本统计。",
            "DCGM 的 FB_USED 包含 CUDA 上下文与 PyTorch 缓存分配器，和 TRAIN_GC 的 allocated 属不同口径，不能直接相减。",
            "node_exporter 的 OOM 是整机累计计数，页面按节点取本次与上次采样的增量，不直接归因给当前作业。",
            "验证图由训练过程自动生成，未做人工挑选；validation 为各 rank 从当批数据采样的生成结果，validation_fixed 为固定 16 条 prompt。",
            "各次启动的 git 提交与独立 YAML 快照未做快照归档，共享配置路径会随后续修改变化。",
            "lr 取日志 4 位有效数字精度（如 7.970e-05）。",
        ],
        "sources": {
            "train_log": os.path.join(jdir, "train.log"),
            "console_logs": jdir + "/console.node-*.log",
            "config": CONFIG_PATH,
            "val_fixed": os.path.join(EXP_ROOT, "validation_fixed"),
            "val_valid": os.path.join(EXP_ROOT, "validation"),
        },
    }

    if discover_job() != jdir or session_key(jdir, job_meta(jdir)) != key:
        print("session changed, discard slow snapshot")
        return
    data["generated_at"] = time.time()
    data["generated_bjt"] = datetime.fromtimestamp(data["generated_at"]).strftime("%Y-%m-%d %H:%M:%S")
    tmp = os.path.join(DATA_DIR, "metrics.json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, separators=(",", ":"))
    os.replace(tmp, os.path.join(DATA_DIR, "metrics.json"))
    end = time.time()
    print(f"{data['generated_bjt']} full={end-started:.2f}s chain={chains_at-started:.2f}s "
          f"logs={logs_at-chains_at:.2f}s cluster={now-logs_at:.2f}s rest={end-now:.2f}s")
    print("written", os.path.getsize(os.path.join(DATA_DIR, "metrics.json")), "bytes; step", last_s,
          "running", running, "| gc", len(gc), "| sigma blocks", len(sigma),
          "| val fixed", len(val["fixed"]["steps"]), "valid", len(val["valid"]["steps"]))


if __name__ == "__main__":
    ensure_tail()
    main()
