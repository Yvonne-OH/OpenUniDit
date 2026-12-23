#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""训练监控页面数据采集器（只读日志，不触碰训练进程）。

在挂载了 PFS 的机器上运行，读取 train.log / console.node-*.log 与验证图目录，
产出供前端渲染的 data/metrics.json 以及验证图缩略图 data/val/**。
"""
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

AIHC_SCRIPT = os.environ.get("MONITOR_AIHC_SCRIPT", "")
AIHC_CRED = os.environ.get("MONITOR_AIHC_CRED", "")

try:
    from PIL import Image
except Exception:
    Image = None
from datetime import datetime

EXP_ROOT = os.path.abspath(os.environ.get("MONITOR_EXP_ROOT", "experiment"))
LOG_ROOT = os.path.join(EXP_ROOT, "logs")
JOB_DIR = os.path.join(
    LOG_ROOT, "multi_pretrain-256gpu-qwen3p59b-part3-stream-1223-copy3-master-0_23456"
)
OUT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(OUT_DIR, "data")
VAL_DIR = os.path.join(DATA_DIR, "val")

CONFIG_PATH = os.path.abspath(os.environ.get(
    "MONITOR_CONFIG", os.path.join(OUT_DIR, "..", "configs", "stage_1_5b_qwen35_9b_tar.yaml")
))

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
    """自动选择当前正在写入的主训目录（train.log 最新修改时间）。"""
    best, best_t = None, -1
    for d in glob.glob(os.path.join(LOG_ROOT, "multi_pretrain-*master-0_23456")):
        lg = os.path.join(d, "train.log")
        try:
            t = os.path.getmtime(lg)
        except Exception:
            continue
        if t > best_t:
            best, best_t = lg, t
    return os.path.dirname(best) if best else JOB_DIR


def read_total_steps(jdir):
    try:
        with open(os.path.join(jdir, "train.log"), encoding="utf-8", errors="replace") as f:
            txt = f.read(400000)
        m = re.findall(r"total_steps[\s:=]+(\d{4,})", txt)
        if m:
            return int(m[-1])
    except Exception:
        pass
    return 492100


def job_meta(jdir):
    name = os.path.basename(jdir).replace("multi_", "").replace("-master-0_23456", "")
    m_alias = re.search(r"stream-(\d+-copy\d+)", name)
    alias = m_alias.group(1) if m_alias else name.split("-")[-1]
    ws, nodes, start, resume_step, swan_run = 256, 32, None, None, None
    with open(os.path.join(jdir, "train.log"), encoding="utf-8", errors="replace") as f:
        txt = f.read(600000)
    m = re.search(r"world_size=(\d+)", txt)
    if m:
        ws = int(m.group(1)); nodes = max(1, ws // 8)
    mr = re.findall(r"resume_step=(\d+)", txt) or re.findall(r"纯权重恢复 step=(\d+)", txt)
    if mr:
        resume_step = int(mr[0])
    ms = re.findall(r"SwanLab run=([0-9a-f]+)", txt)
    if ms:
        swan_run = ms[-1]
    try:
        with open(os.path.join(jdir, "train.log"), encoding="utf-8", errors="replace") as f:
            first = f.readline().split("|")[0].strip()
        start = datetime.strptime(first, TS_FMT).strftime("%Y-%m-%d %H:%M:%S")
    except Exception:
        pass
    return {"name": name, "alias": alias, "world_size": ws, "nodes": nodes,
            "start_bjt": start, "resume_step": resume_step, "swan_run": swan_run}


def read_loss(jdir):
    pts, nonfinite = [], 0
    with open(os.path.join(jdir, "train.log"), encoding="utf-8", errors="replace") as f:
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
    pts = []
    with open(os.path.join(jdir, "train.log"), encoding="utf-8", errors="replace") as f:
        for line in f:
            m = IO_RE.match(line)
            if not m:
                continue
            try:
                d = json.loads(m.group(4))
            except Exception:
                continue
            pts.append({
                "s": int(m.group(2)), "t": ts_of(m.group(1)),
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


def read_sigma(jdir):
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
        "lo": lo, "hi": hi, "n": len(dts),
        "mean": round(statistics.mean(dts), 3),
        "p50": round(p50, 3), "p95": round(p95, 3),
        "img_s": round(samples / seconds, 2),
        "effective_s": seconds,
        "bos_pct": round(100 * bos / max(1, bos + pfs), 2),
        "bos": bos, "pfs": pfs,
        "last_ts": sub[-1]["t"],
        "ex_n": ex_n, "ex_s": round(ex_s, 1),
    }


def compute_dips(io):
    """BOS 占比低于 95% 的连续步段（跳过初始爬坡 step<30586），相邻段合并。"""
    out, cur = [], None
    for p in io:
        if p["s"] < 30586:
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

def _thumb(src, dst, long_side, quality=86):
    """生成缩略图；源图未变则跳过。保持原始宽高比。"""
    try:
        if os.path.exists(dst) and os.path.getmtime(dst) >= os.path.getmtime(src):
            return True
        from PIL import Image
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        im = Image.open(src).convert("RGB")
        w, h = im.size
        scale = long_side / max(w, h)
        if scale < 1:
            im = im.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.LANCZOS)
        tmp = dst + ".tmp"
        im.save(tmp, "JPEG", quality=quality, optimize=True)
        os.replace(tmp, dst)
        return True
    except Exception as e:
        print("thumb fail", src, e)
        return False


def _save(im, dst, long_side, quality=86):
    """把 PIL 图像按长边缩放后存成 JPEG；已存在且不旧于源则跳过（此处无源时间戳，直接写）。"""
    try:
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        w, h = im.size
        scale = long_side / max(w, h)
        if scale < 1:
            im = im.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.LANCZOS)
        tmp = dst + ".tmp"
        im.save(tmp, "JPEG", quality=quality, optimize=True)
        os.replace(tmp, dst)
        return True
    except Exception as e:
        print("save fail", dst, e)
        return False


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
    """扫描验证图目录，生成缩略图与元数据。返回给前端的索引。"""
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
            ok = _thumb(png, os.path.join(OUT_DIR, rel + ".jpg"), 512)
            ok2 = _thumb(png, os.path.join(OUT_DIR, rel + "_s.jpg"), 320)
            if not (ok and ok2):
                continue
            items.append({
                "id": cid,
                "cat": cid.split("-")[0],
                "img": rel + ".jpg", "thumb": rel + "_s.jpg",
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
            ps = meta.get("pixel_size") or [512, 512]
            h, w = int(ps[0]), int(ps[1])
            offsets = meta.get("grid_row_offsets") or []
            prompts = meta.get("raw_prompts") or []
            try:
                from PIL import Image
                im = Image.open(png).convert("RGB")
            except Exception as e:
                print("open fail", png, e)
                continue
            two_col = im.width >= (2 * w + 8)
            base = f"data/val/valid/step-{int(step):08d}/rank{rank}"
            for i, y0 in enumerate(offsets):
                y0 = int(y0)
                if y0 + h > im.height:
                    continue
                prompt = prompts[i] if i < len(prompts) else ""
                cells = [("gen", w + 8)] if two_col else [("gen", 0)]
                if two_col:
                    cells = [("target", 0), ("gen", w + 8)]
                for kind, x0 in cells:
                    rel = f"{base}_s{i + 1}_{kind}"
                    try:
                        crop = im.crop((x0, y0, x0 + w, y0 + h))
                    except Exception:
                        continue
                    ok = _save(crop, os.path.join(OUT_DIR, rel + ".jpg"), 512)
                    ok2 = _save(crop, os.path.join(OUT_DIR, rel + "_s.jpg"), 300)
                    if not (ok and ok2):
                        continue
                    items.append({
                        "rank": rank, "idx": i + 1, "kind": kind,
                        "img": rel + ".jpg", "thumb": rel + "_s.jpg",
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
# Count only the two verified, independent bond masters, never their members.
BONDS = ("bond0", "bond_stor")


def network_sample(text, stamp):
    metrics = {}
    for key, device, value in re.findall(
        r'^node_network_(flags|iface_id|receive_bytes_total|transmit_bytes_total)\{device="(bond0|bond_stor)"\}\s+(\S+)', text, re.M
    ):
        value = float(value)
        if not math.isfinite(value) or value < 0:
            return None
        metrics[device, key] = int(value)
    boot = re.search(r"^node_boot_time_seconds\s+(\S+)", text, re.M)
    if not boot:
        return None
    sample = {"t": stamp, "boot": int(float(boot.group(1)))}
    for dev in BONDS:
        flags = metrics.get((dev, "flags"), 0)
        if flags & 0xC01 != 0x401:  # UP + MASTER, not SLAVE
            return None
        fields = [metrics.get((dev, k)) for k in ("iface_id", "receive_bytes_total", "transmit_bytes_total")]
        if None in fields:
            return None
        sample[dev] = fields
    return sample


def network_rate(nodes, previous, job):
    old = previous.get("nodes", []) if previous.get("network_job") == job else []
    identity = lambda x: (x.get("host"), x.get("pod"), x.get("node"))
    prior = {identity(n): n.get("net") for n in old}
    seen, spans = set(), []
    rx = tx = 0.0
    for n in nodes:
        a, b = prior.get(identity(n)), n.get("net")
        host = n.get("host")
        if not a or not b or not host or host in seen or a["boot"] != b["boot"]:
            continue
        dt = b["t"] - a["t"]
        if not 10 <= dt <= 300:
            continue
        if any(d not in a or d not in b or a[d][0] != b[d][0] or
               b[d][1] < a[d][1] or b[d][2] < a[d][2] for d in BONDS):
            continue
        seen.add(host)
        spans.append(dt)
        rx += sum(b[d][1] - a[d][1] for d in BONDS) / dt
        tx += sum(b[d][2] - a[d][2] for d in BONDS) / dt
    return {"covered": len(seen), "sampled": sum(bool(n.get("net")) for n in nodes),
            "rx_gbps": round(rx * 8e-9, 5) if spans else None,
            "tx_gbps": round(tx * 8e-9, 5) if spans else None,
            "min_s": round(min(spans), 2) if spans else None,
            "max_s": round(max(spans), 2) if spans else None}


def probe_hosts(jobname):
    """通过 AIHC 客户端动态获取当前作业 32 个宿主 IP，再抓 node_exporter(9100) 与 DCGM(9400)。"""
    if not (os.path.exists(AIHC_SCRIPT) and os.path.exists(AIHC_CRED)):
        return None
    sys.path.insert(0, os.path.dirname(AIHC_SCRIPT))
    from aihc import Client
    c = Client(AIHC_CRED)
    found = [j for j in c.find(jobname) if j.get("name") == jobname and j.get("status") == "Running"]
    if not found:
        return None
    job = c.get(found[0]["jobId"])
    pods = [p for p in job["podList"]["pods"] if p.get("podStatus", {}).get("podPhase") == "Running"]
    rows = []
    for p in pods:
        pod = p["objectMeta"]["name"]
        m = re.search(r"-(master|worker)-(\d+)$", pod)
        idx = 0 if (m and m.group(1) == "master") else (1 + int(m.group(2)) if m else -1)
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
                       temp_max=round(max(temp), 1) if temp else None,
                       power_sum=round(sum(pwr), 1) if pwr else None,
                       fb_free_min=round(min(free) / 1024, 2) if free else None,
                       fb_used_max=round(max(used) / 1024, 2) if used else None)
        except Exception as e:
            out["err9400"] = type(e).__name__
        return out

    with ThreadPoolExecutor(20) as pool:
        nodes = list(pool.map(probe, rows))

    # OOM 为整机累计计数，按节点取增量（并处理重启归零）
    hfile = os.path.join(DATA_DIR, "probe_history.json")
    try:
        hist = json.load(open(hfile, encoding="utf-8"))
    except Exception:
        hist = []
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
        "network_job": jobname,
        "network": network_rate(nodes, hist[-1] if hist else {}, jobname),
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
            "oom_delta_sum": sum(n.get("oom_delta") or 0 for n in nodes),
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


def read_loss_chain(jdir, resume_step):
    """把历史批次的 loss 与当前会话接成一条连续序列，并标记 cur=0/1 与所属批次。"""
    segs = []
    for name in HISTORY_CHAIN:
        p = os.path.join(LOG_ROOT, name, "train.log")
        if os.path.exists(p):
            segs.append((name.replace("multi_pretrain-128node-qwen3p59b-part3-stream-", "")
                          .replace("-master-0_23456", ""), p, False))
    segs.append((os.path.basename(jdir).split("-stream-")[-1].replace("-master-0_23456", ""),
                 os.path.join(jdir, "train.log"), True))
    allpts, metas = [], []
    seen = {}
    for run, path, cur in segs:
        pts = []
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                m = LOSS_RE.match(line)
                if not m:
                    continue
                try:
                    loss = float(m.group(3))
                except Exception:
                    continue
                if not math.isfinite(loss):
                    continue
                st = int(m.group(2))
                if not cur and resume_step and st >= resume_step:
                    continue  # 历史段止于恢复点，避免与当前会话重叠
                try: lr = float(m.group(4))
                except Exception: lr = None
                try: sig = float(m.group(5))
                except Exception: sig = None
                pts.append({"s": st, "l": round(loss, 6), "lr": lr, "sig": sig})
        if not pts:
            continue
        pts.sort(key=lambda x: x["s"])
        for p in pts:
            seen[p["s"]] = {**p, "cur": 1 if cur else 0, "run": run}
        metas.append({"run": run, "from": pts[0]["s"], "to": pts[-1]["s"],
                      "cur": bool(cur), "pts": len(pts)})
    allpts = [seen[k] for k in sorted(seen)]
    # 计算贯穿全局的 EMA（α=0.08）
    ema = None
    for p in allpts:
        ema = p["l"] if ema is None else (0.08 * p["l"] + 0.92 * ema)
        p["ema"] = round(ema, 6)
    # 下采样：历史段均匀抽样 ~900 点，当前段全部保留（最多 1500）
    hist = [p for p in allpts if not p["cur"]]
    curp = [p for p in allpts if p["cur"]]
    if len(hist) > 900:
        step = len(hist) / 900.0
        idx, hs = 0.0, []
        while int(idx) < len(hist):
            hs.append(hist[int(idx)])
            idx += step
        hist = hs
    if len(curp) > 1500:
        step = len(curp) / 1500.0
        idx, cs = 0.0, []
        while int(idx) < len(curp):
            cs.append(curp[int(idx)])
            idx += step
        curp = cs
    return sorted(hist + curp, key=lambda x: x["s"]), metas


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    now = time.time()
    jdir = discover_job()
    jm = job_meta(jdir)
    loss, nonfinite = read_loss(jdir)
    loss_chain, chain_meta = read_loss_chain(jdir, jm["resume_step"])
    io = read_io(jdir)
    gc = read_gc(jdir)
    cluster = read_cluster(jdir)
    sigma = read_sigma(jdir)
    pf = os.path.join(DATA_DIR, "probe_history.json")
    try:
        age_probe = now - os.path.getmtime(pf)
        with open(pf, encoding="utf-8") as f:
            cached = json.load(f)
        previous = cached[-1]
        # On initial rollout or job change, take a baseline immediately.
        threshold = 100 if previous.get("network", {}).get("covered") else 55
        fresh = 0 <= age_probe < threshold and previous.get("network_job") == jm["name"]
    except Exception:
        fresh = False
    if fresh:
        try:
            cluster["probe"] = {"latest": previous, "history": cached}
        except Exception:
            cluster["probe"] = None
    else:
        try:
            cluster["probe"] = probe_hosts(jm["name"])
        except Exception as e:
            print("probe fail:", type(e).__name__, e)
            cluster["probe"] = None

    # The frontend only uses aggregate historical probe data.
    if cluster.get("probe"):
        pr = cluster["probe"]
        pr["history"] = [{k: v for k, v in sample.items() if k != "nodes"}
                         for sample in pr["history"]]
        for node in pr["latest"].get("nodes", []):
            node.pop("net", None)
    last_s = max([p["s"] for p in io] + [p["s"] for p in loss] + [0])
    last_ts = max([p["t"] for p in io if p["t"]] + [p["t"] for p in loss if p["t"]] + [0])
    age = now - last_ts if last_ts else None
    running = age is not None and age < 600

    cur = window_stats(io, last_s - 99, last_s)
    prev = window_stats(io, last_s - 199, last_s - 100)
    lr_tail = [p["lr"] for p in loss[-40:] if p["lr"] is not None]
    l_tail = [p["l"] for p in loss if last_s - 199 < p["s"] <= last_s]
    l_prev = [p["l"] for p in loss if last_s - 299 < p["s"] <= last_s - 200]
    sig_tail = [p["sig"] for p in loss if p["sig"] is not None and last_s - 199 < p["s"] <= last_s]

    try:
        val = build_validation()
    except Exception as e:
        print("validation fail:", e)
        val = {"fixed": {"steps": []}, "valid": {"steps": []}}

    data = {
        "generated_at": now,
        "generated_bjt": datetime.fromtimestamp(now).strftime("%Y-%m-%d %H:%M:%S"),
        "job": {
            "name": jm["name"], "alias": jm["alias"],
            "mode": f"{jm['world_size']} 卡主训",
            "world_size": jm["world_size"], "nodes": jm["nodes"],
            "start_bjt": jm["start_bjt"],
            "resume_from": jm["resume_step"] if jm["resume_step"] is not None else (loss[0]["s"] if loss else 0),
            "total_steps": read_total_steps(jdir),
            "log_dir": jdir, "config_path": CONFIG_PATH,
            "swanlab_project": "giga-exp-image",
            "swanlab_url": (os.environ["MONITOR_SWANLAB_URL"].rstrip("/")
                            + ("/runs/" + jm["swan_run"] if jm["swan_run"] else "")
                            if os.environ.get("MONITOR_SWANLAB_URL") else "https://swanlab.cn/"),
        },
        "now": {
            "step": last_s,
            "last_loss": loss[-1]["l"] if loss else None,
            "last_loss_step": loss[-1]["s"] if loss else None,
            "lr": lr_tail[-1] if lr_tail else None,
            "sigma_mean": round(statistics.mean(sig_tail), 5) if sig_tail else None,
            "nonfinite": nonfinite, "n_loss_pts": len(loss),
            "last_ts_bjt": datetime.fromtimestamp(last_ts).strftime("%Y-%m-%d %H:%M:%S") if last_ts else None,
            "age_sec": round(age, 1) if age is not None else None,
            "running": running,
        },
        "cur": cur, "prev": prev,
        "loss_tail_mean": round(statistics.mean(l_tail), 6) if l_tail else None,
        "loss_prev_mean": round(statistics.mean(l_prev), 6) if l_prev else None,
        "series": {"loss": loss_series(loss), "loss_chain": loss_chain, "io": series_downsample(io)},
        "chain_meta": chain_meta,
        "sigma": sigma,
        "dips": compute_dips(io),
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
             "loss_mean": round(statistics.mean(l_tail), 6) if l_tail else None},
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
            "本次为 step 30000 纯权重恢复（优化器只有 128 份分片），优化器状态重置、EMA 重建。",
            "显存数据来自 TRAIN_GC phase=after 的单进程定期采样（每 200 步一次），不是全程峰值；allocated / reserved 各列独立取最大值，不能相加。",
            "MFU、全程显存峰值、宿主机整机内存当前无可靠数据源（宿主机监控作业名不匹配，0/32 节点覆盖）。",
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

    tmp = os.path.join(DATA_DIR, "metrics.json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, separators=(",", ":"))
    os.replace(tmp, os.path.join(DATA_DIR, "metrics.json"))
    print("written", os.path.getsize(os.path.join(DATA_DIR, "metrics.json")), "bytes; step", last_s,
          "running", running, "| gc", len(gc), "| sigma blocks", len(sigma),
          "| val fixed", len(val["fixed"]["steps"]), "valid", len(val["valid"]["steps"]))


if __name__ == "__main__":
    main()
