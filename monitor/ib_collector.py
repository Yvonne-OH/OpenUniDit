#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Read-only InfiniBand/RoCE port collector for GIGA training monitor.

Scrapes node_exporter :9100/metrics on the current AIHC job's Running hosts,
tracks training ports (mlx5_<N>) by (physical_host, device, port) with stable
opaque host IDs so NO internal IP addresses, credentials, or scrape URLs ever
reach the public data/ib.json output.
"""
import hashlib
import hmac
import json
import os
import re
import secrets
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from urllib.request import ProxyHandler, build_opener

BJT = timezone(timedelta(hours=8))
TRAIN_DEV_RE = re.compile(r"^mlx5_\d+$")
IP_LEAK_RE = re.compile(r"\b(?:10|172|192)\.\d{1,3}\.\d{1,3}\.\d{1,3}\b|:9100\b|:9400\b")

STATE_NAMES = {
    1: "Down",
    2: "Init",
    3: "Armed",
    4: "Active",
}
PHYS_STATE_NAMES = {
    1: "Sleep",
    2: "Polling",
    3: "Disabled",
    4: "PortConfigTraining",
    5: "LinkUp",
    6: "LinkErrorRecovery",
    7: "PhyTest",
}

HISTORY_KEEP = 90          # per-port samples (~90 min at 60s cadence)
EVENTS_KEEP = 120          # recent anomaly/recovery/info events
MIN_INTERVAL_S = 45        # throttle against accidental back-to-back calls
MAX_DT_S = 600             # re-baseline RX/TX if gap > 10 min
STALE_HOST_S = 180         # mark host stale if last good scrape older than 3 min
DEFAULT_STATE_PATH = "/root/train-monitor/ib_state.json"

IB_METRIC_RE = re.compile(
    r"^(node_infiniband_(?:state_id|physical_state_id|rate_bytes_per_second|"
    r"port_data_received_bytes_total|port_data_transmitted_bytes_total|"
    r"link_downed_total|port_errors_received_total|symbol_error_total|"
    r"port_discards_transmitted_total|info))\{([^}]*)\}\s+(\S+)$"
)
LABEL_RE = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)="([^"]*)"')

COUNTER_FIELDS = (
    ("link_downed", "掉线计数", "link_downed_total"),
    ("errors_rx", "接收错误", "port_errors_received_total"),
    ("symbol_err", "符号错误", "symbol_error_total"),
    ("discards_tx", "发送丢弃", "port_discards_transmitted_total"),
)


def fmt_bjt(ts):
    if ts is None:
        return None
    return datetime.fromtimestamp(ts, BJT).strftime("%Y-%m-%d %H:%M:%S")


def fmt_clock(ts):
    if ts is None:
        return None
    return datetime.fromtimestamp(ts, BJT).strftime("%H:%M:%S")


def _load_json(path, default):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def _save_json_atomic(path, obj, mode=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, separators=(",", ":"))
    if mode is not None:
        try:
            os.chmod(tmp, mode)
        except OSError:
            pass
    os.replace(tmp, path)


def _opaque_host_id(salt, host):
    digest = hmac.new(salt.encode("utf-8"), host.encode("utf-8"), hashlib.sha256).hexdigest()
    return "h-" + digest[:8]


def _parse_labels(raw):
    return {k: v for k, v in LABEL_RE.findall(raw)}


def parse_ib_metrics(text):
    """Parse training IB ports (mlx5_<N>) and count excluded interfaces."""
    ports = {}
    info = {}
    excluded = set()
    for line in text.splitlines():
        if not line.startswith("node_infiniband_"):
            continue
        m = IB_METRIC_RE.match(line.strip())
        if not m:
            continue
        metric, raw_labels, raw_val = m.groups()
        labels = _parse_labels(raw_labels)
        dev = labels.get("device", "")
        if not dev:
            continue
        if not TRAIN_DEV_RE.match(dev):
            excluded.add(dev)
            continue
        if metric == "node_infiniband_info":
            info[dev] = {
                "board_id": labels.get("board_id", ""),
                "firmware": labels.get("firmware_version", ""),
                "hca_type": labels.get("hca_type", ""),
            }
            continue
        port = labels.get("port", "1")
        key = f"{dev}:{port}"
        try:
            val = float(raw_val)
        except ValueError:
            continue
        rec = ports.setdefault(key, {"device": dev, "port": port})
        short = metric[len("node_infiniband_"):]
        if short == "state_id":
            rec["state_id"] = int(round(val))
        elif short == "physical_state_id":
            rec["phys_state_id"] = int(round(val))
        elif short == "rate_bytes_per_second":
            rec["rate_gbps"] = round(val * 8.0 / 1e9, 1)
        elif short == "port_data_received_bytes_total":
            rec["rx_bytes"] = val
        elif short == "port_data_transmitted_bytes_total":
            rec["tx_bytes"] = val
        elif short == "link_downed_total":
            rec["link_downed"] = int(round(val))
        elif short == "port_errors_received_total":
            rec["errors_rx"] = int(round(val))
        elif short == "symbol_error_total":
            rec["symbol_err"] = int(round(val))
        elif short == "port_discards_transmitted_total":
            rec["discards_tx"] = int(round(val))
    for rec in ports.values():
        meta = info.get(rec["device"], {})
        rec["hca_type"] = meta.get("hca_type", "")
        rec["firmware"] = meta.get("firmware", "")
        rec["board_id"] = meta.get("board_id", "")
        rec["fp"] = f"{meta.get('board_id','')}|{meta.get('firmware','')}|{meta.get('hca_type','')}"
    return ports, sorted(excluded)


def _node_ranks(node_idx, gpus_per_node=8):
    if node_idx is None or node_idx < 0:
        return ""
    lo = node_idx * gpus_per_node
    return f"{lo}–{lo + gpus_per_node - 1}"


def _dev_sort_key(key):
    dev, _, port = key.partition(":")
    m = re.match(r"^mlx5_(\d+)$", dev)
    return (int(m.group(1)) if m else 999, int(port) if port.isdigit() else 0, key)


def _open_event(state, ev):
    seq = state.get("event_seq", 0) + 1
    state["event_seq"] = seq
    ev["id"] = seq
    events = state.setdefault("events", [])
    events.insert(0, ev)
    if len(events) > EVENTS_KEEP:
        del events[EVENTS_KEEP:]
    return ev


def _find_event(state, eid):
    for ev in state.get("events", []):
        if ev.get("id") == eid:
            return ev
    return None


def _expected_rate(all_port_maps):
    rates = Counter()
    for pmap in all_port_maps:
        for rec in pmap.values():
            r = rec.get("rate_gbps")
            if rec.get("state_id") == 4 and r and r > 0:
                rates[r] += 1
    if not rates:
        return 400.0
    return rates.most_common(1)[0][0]


def collect_ib(job, jm, data_dir, state_path=DEFAULT_STATE_PATH, force=False, gpus_per_node=8):
    """Scrape IB ports across Running pods and atomically publish data/ib.json."""
    out_path = os.path.join(data_dir, "ib.json")
    now = time.time()
    state = _load_json(state_path, {})
    if "salt" not in state:
        state["salt"] = secrets.token_hex(32)
    if "started_at" not in state:
        state["started_at"] = now
    if "hosts" not in state:
        state["hosts"] = {}
    if "events" not in state:
        state["events"] = []

    last_ts = state.get("last_collect_at") or 0
    if not force and last_ts and 0 <= now - last_ts < MIN_INTERVAL_S and os.path.exists(out_path):
        return _load_json(out_path, None)

    pods = [p for p in (job.get("podList", {}) or {}).get("pods", [])
            if p.get("podStatus", {}).get("podPhase") == "Running"]
    rows = []
    for p in pods:
        pod = (p.get("objectMeta") or {}).get("name", "")
        host = p.get("nodeName")
        if not host:
            continue
        m = re.search(r"-(master|worker)-(\d+)$", pod)
        idx = 0 if (m and m.group(1) == "master") else (1 + int(m.group(2)) if m else -1)
        rows.append((idx, host))
    rows.sort()

    opener = build_opener(ProxyHandler({}))

    def grab(row):
        idx, host = row
        t0 = time.time()
        try:
            with opener.open(f"http://{host}:9100/metrics", timeout=6) as r:
                txt = r.read().decode("utf-8", errors="replace")
            ports, excluded = parse_ib_metrics(txt)
            return idx, host, t0, ports, excluded, None
        except Exception as e:
            return idx, host, t0, None, [], type(e).__name__

    with ThreadPoolExecutor(max_workers=16) as pool:
        results = list(pool.map(grab, rows))

    job_alias = jm.get("alias") or jm.get("name") or ""
    expected_rate = _expected_rate([r[3] for r in results if r[3]])

    pub_nodes = []
    total_expected_ports = 0
    total_active_ports = 0
    total_down_ports = 0
    total_degraded_ports = 0
    total_stale_ports = 0
    total_missing_ports = 0
    total_excluded = 0
    total_rx = 0.0
    total_tx = 0.0
    rx_covered = 0
    hosts_ok = 0
    hosts_stale = 0
    active_anomaly_count = 0
    hist_down_ports = 0
    hist_err_ports = 0
    new_err_ports = 0
    samples_n = state.get("samples", 0) + 1
    state["samples"] = samples_n
    state["last_collect_at"] = now

    for idx, host, ts, raw_ports, excluded, err in results:
        hid = _opaque_host_id(state["salt"], host)
        ranks = _node_ranks(idx, gpus_per_node)
        hstate = state["hosts"].setdefault(host, {
            "host_id": hid,
            "ports": {},
            "remaps": [],
        })
        prev_job = hstate.get("last_job")
        prev_node = hstate.get("last_node")
        if prev_job and (prev_job != job_alias or prev_node != idx):
            remap = f"{prev_job} 节点 {prev_node} → {job_alias} 节点 {idx}"
            hstate.setdefault("remaps", []).append({"at": ts, "at_bjt": fmt_bjt(ts), "text": remap})
            hstate["remaps"] = hstate["remaps"][-10:]
            _open_event(state, {
                "host_id": hid, "node": idx, "ranks": ranks, "port": "整机",
                "kind": "remap", "severity": "info", "status": "info",
                "start_ts": ts, "start_bjt": fmt_bjt(ts), "end_ts": ts, "end_bjt": fmt_bjt(ts),
                "duration_s": 0, "detail": f"物理主机重映射：{remap}",
            })
        hstate["host_id"] = hid
        hstate["last_job"] = job_alias
        hstate["last_node"] = idx
        hstate["last_ranks"] = ranks

        if raw_ports is None:
            # Scrape failed: keep last known ports marked stale
            hosts_stale += 1
            hstate["last_err"] = err
            last_ok = hstate.get("last_ok_at")
            stale_age = round(now - last_ok, 1) if last_ok else None
            pstate_map = hstate.get("ports", {})
            keys = sorted(pstate_map.keys(), key=_dev_sort_key)
            node_ports = []
            for k in keys:
                ps = pstate_map[k]
                total_expected_ports += 1
                total_stale_ports += 1
                node_ports.append({
                    "key": k, "dev": ps.get("device", k.split(":")[0]), "port": ps.get("port", "1"),
                    "state_id": ps.get("state_id"), "state": "Stale",
                    "phys_state_id": ps.get("phys_state_id"), "phys_state": PHYS_STATE_NAMES.get(ps.get("phys_state_id"), "未知"),
                    "rate_gbps": ps.get("rate_gbps"), "rx_gbs": None, "tx_gbs": None,
                    "degraded": False, "stale": True, "missing": False,
                    "hca_type": ps.get("hca_type", ""), "firmware": ps.get("firmware", ""),
                    "counters": {f: ps.get(f, 0) for f, _, _ in COUNTER_FIELDS},
                    "deltas": {f: 0 for f, _, _ in COUNTER_FIELDS},
                    "baselines": {f: ps.get("base_" + f, 0) for f, _, _ in COUNTER_FIELDS},
                    "new_since_base": {f: max(0, ps.get(f, 0) - ps.get("base_" + f, 0)) for f, _, _ in COUNTER_FIELDS},
                    "anomalies": list((ps.get("active") or {}).keys()),
                    "history": ps.get("history", [])[-HISTORY_KEEP:],
                })
            if not keys:
                total_expected_ports += 8
                total_missing_ports += 8
            pub_nodes.append({
                "node": idx, "ranks": ranks, "host_id": hid,
                "stale": True, "missing": not bool(keys),
                "stale_age_s": stale_age, "err": err,
                "last_ok_bjt": fmt_bjt(last_ok),
                "remaps": hstate.get("remaps", [])[-3:],
                "expected": len(keys) or 8, "active": 0, "down": 0, "degraded": 0,
                "stale_ports": len(keys) or 8, "excluded_count": hstate.get("excluded_count", 0),
                "rx_sum": None, "tx_sum": None, "rate_mode": None,
                "hist_down": sum(1 for ps in pstate_map.values() if ps.get("link_downed", 0) > 0),
                "hist_err": sum(1 for ps in pstate_map.values() if (ps.get("errors_rx", 0) + ps.get("symbol_err", 0) + ps.get("discards_tx", 0)) > 0),
                "new_anomalies": 0,
                "ports": node_ports,
            })
            continue

        # Good scrape
        hosts_ok += 1
        hstate["last_ok_at"] = ts
        hstate["last_err"] = None
        hstate["excluded_count"] = len(excluded)
        total_excluded += len(excluded)

        pstate_map = hstate.setdefault("ports", {})
        keys = sorted(raw_ports.keys(), key=_dev_sort_key)
        node_ports = []
        n_active = n_down = n_deg = n_new_anom = n_hist_down = n_hist_err = 0
        n_rx = n_tx = 0.0
        n_rx_ok = 0
        n_rates = []

        for k in keys:
            rec = raw_ports[k]
            ps = pstate_map.get(k)
            reset_reason = None
            rx_gbs = None
            tx_gbs = None
            deltas = {f: 0 for f, _, _ in COUNTER_FIELDS}

            if ps is None:
                ps = {
                    "device": rec["device"], "port": rec["port"],
                    "fp": rec["fp"], "hca_type": rec["hca_type"], "firmware": rec["firmware"],
                    "ts": ts, "rx_bytes": rec.get("rx_bytes"), "tx_bytes": rec.get("tx_bytes"),
                    "state_id": rec.get("state_id"), "phys_state_id": rec.get("phys_state_id"),
                    "rate_gbps": rec.get("rate_gbps"),
                    "active": {}, "history": [],
                }
                for f, _, _ in COUNTER_FIELDS:
                    v = rec.get(f, 0)
                    ps[f] = v
                    ps["base_" + f] = v
                pstate_map[k] = ps
                reset_reason = "first"
            else:
                if ps.get("fp") and rec.get("fp") and ps.get("fp") != rec.get("fp"):
                    reset_reason = "card_swap"
                    _open_event(state, {
                        "host_id": hid, "node": idx, "ranks": ranks, "port": k,
                        "kind": "card_swap", "severity": "info", "status": "info",
                        "start_ts": ts, "start_bjt": fmt_bjt(ts), "end_ts": ts, "end_bjt": fmt_bjt(ts),
                        "duration_s": 0, "detail": f"检测到卡指纹变更，已重建基线（{rec.get('hca_type','')} {rec.get('firmware','')}）",
                    })
                dt = ts - (ps.get("ts") or ts)
                # RX / TX rate
                if reset_reason is None and 0 < dt <= MAX_DT_S:
                    prx, crx = ps.get("rx_bytes"), rec.get("rx_bytes")
                    ptx, ctx = ps.get("tx_bytes"), rec.get("tx_bytes")
                    if prx is not None and crx is not None and ptx is not None and ctx is not None:
                        if crx >= prx and ctx >= ptx:
                            rx_gbs = round((crx - prx) / dt / 1e9, 3)
                            tx_gbs = round((ctx - ptx) / dt / 1e9, 3)
                        else:
                            reset_reason = "counter_reset"
                elif reset_reason is None and dt > MAX_DT_S:
                    reset_reason = "gap"

                # Error / discard deltas
                if reset_reason is not None:
                    for f, _, _ in COUNTER_FIELDS:
                        v = rec.get(f, 0)
                        ps["base_" + f] = v
                        ps[f] = v
                else:
                    for f, label, _ in COUNTER_FIELDS:
                        pv = ps.get(f, 0)
                        cv = rec.get(f, 0)
                        if cv < pv:
                            ps["base_" + f] = cv
                            ps[f] = cv
                        else:
                            d = cv - pv
                            deltas[f] = d
                            ps[f] = cv
                            if d > 0:
                                sev = "bad" if f in ("link_downed", "errors_rx", "symbol_err") else "warn"
                                _open_event(state, {
                                    "host_id": hid, "node": idx, "ranks": ranks, "port": k,
                                    "kind": f, "severity": sev, "status": "event",
                                    "start_ts": ts, "start_bjt": fmt_bjt(ts),
                                    "end_ts": ts, "end_bjt": fmt_bjt(ts),
                                    "duration_s": 0,
                                    "detail": f"{label} +{d}（累计 {cv}）",
                                })

                ps["fp"] = rec["fp"]
                ps["hca_type"] = rec["hca_type"]
                ps["firmware"] = rec["firmware"]
                ps["ts"] = ts
                ps["rx_bytes"] = rec.get("rx_bytes")
                ps["tx_bytes"] = rec.get("tx_bytes")
                ps["state_id"] = rec.get("state_id")
                ps["phys_state_id"] = rec.get("phys_state_id")
                ps["rate_gbps"] = rec.get("rate_gbps")

            # Track ongoing anomalies (Down / Degraded rate)
            active = ps.setdefault("active", {})
            sid = rec.get("state_id")
            rate = rec.get("rate_gbps")
            is_down = (sid is not None and sid != 4)
            is_deg = (sid == 4 and rate is not None and rate < expected_rate - 0.5)

            if is_down:
                if "down" not in active:
                    ev = _open_event(state, {
                        "host_id": hid, "node": idx, "ranks": ranks, "port": k,
                        "kind": "down", "severity": "bad", "status": "active",
                        "start_ts": ts, "start_bjt": fmt_bjt(ts),
                        "end_ts": None, "end_bjt": None, "duration_s": 0,
                        "detail": f"端口状态 {STATE_NAMES.get(sid, sid)}（物理 {PHYS_STATE_NAMES.get(rec.get('phys_state_id'), '未知')}）",
                    })
                    active["down"] = ev["id"]
                else:
                    ev = _find_event(state, active["down"])
                    if ev:
                        ev["duration_s"] = int(max(0, ts - ev["start_ts"]))
            elif "down" in active:
                ev = _find_event(state, active.pop("down"))
                if ev:
                    ev["status"] = "recovered"
                    ev["end_ts"] = ts
                    ev["end_bjt"] = fmt_bjt(ts)
                    ev["duration_s"] = int(max(0, ts - ev["start_ts"]))

            if is_deg:
                if "rate_drop" not in active:
                    ev = _open_event(state, {
                        "host_id": hid, "node": idx, "ranks": ranks, "port": k,
                        "kind": "rate_drop", "severity": "warn", "status": "active",
                        "start_ts": ts, "start_bjt": fmt_bjt(ts),
                        "end_ts": None, "end_bjt": None, "duration_s": 0,
                        "detail": f"协商速率降为 {rate:.1f} Gbps（基准 {expected_rate:.0f} Gbps）",
                    })
                    active["rate_drop"] = ev["id"]
                else:
                    ev = _find_event(state, active["rate_drop"])
                    if ev:
                        ev["duration_s"] = int(max(0, ts - ev["start_ts"]))
            elif "rate_drop" in active:
                ev = _find_event(state, active.pop("rate_drop"))
                if ev:
                    ev["status"] = "recovered"
                    ev["end_ts"] = ts
                    ev["end_bjt"] = fmt_bjt(ts)
                    ev["duration_s"] = int(max(0, ts - ev["start_ts"]))

            # Append compact history entry [ts, rx_gbs, tx_gbs, rate_gbps, state_id]
            hist = ps.setdefault("history", [])
            hist.append([round(ts, 1), rx_gbs, tx_gbs, rate, sid])
            if len(hist) > HISTORY_KEEP:
                del hist[:-HISTORY_KEEP]

            # Totals
            total_expected_ports += 1
            if sid == 4:
                total_active_ports += 1
                n_active += 1
            else:
                total_down_ports += 1
                n_down += 1
            if is_deg:
                total_degraded_ports += 1
                n_deg += 1
            if rate is not None:
                n_rates.append(rate)
            if rx_gbs is not None and tx_gbs is not None:
                total_rx += rx_gbs
                total_tx += tx_gbs
                rx_covered += 1
                n_rx += rx_gbs
                n_tx += tx_gbs
                n_rx_ok += 1

            has_new_err = any(deltas[f] > 0 for f, _, _ in COUNTER_FIELDS)
            if has_new_err:
                new_err_ports += 1
            if is_down or is_deg or has_new_err:
                n_new_anom += 1
                active_anomaly_count += 1
            if ps.get("link_downed", 0) > 0:
                n_hist_down += 1
                hist_down_ports += 1
            if (ps.get("errors_rx", 0) + ps.get("symbol_err", 0) + ps.get("discards_tx", 0)) > 0:
                n_hist_err += 1
                hist_err_ports += 1

            node_ports.append({
                "key": k, "dev": rec["device"], "port": rec["port"],
                "state_id": sid, "state": STATE_NAMES.get(sid, f"State{sid}"),
                "phys_state_id": rec.get("phys_state_id"),
                "phys_state": PHYS_STATE_NAMES.get(rec.get("phys_state_id"), "未知"),
                "rate_gbps": rate, "rx_gbs": rx_gbs, "tx_gbs": tx_gbs,
                "degraded": is_deg, "stale": False, "missing": False,
                "reset_reason": reset_reason,
                "hca_type": rec.get("hca_type", ""), "firmware": rec.get("firmware", ""),
                "counters": {f: ps.get(f, 0) for f, _, _ in COUNTER_FIELDS},
                "deltas": deltas,
                "baselines": {f: ps.get("base_" + f, 0) for f, _, _ in COUNTER_FIELDS},
                "new_since_base": {f: max(0, ps.get(f, 0) - ps.get("base_" + f, 0)) for f, _, _ in COUNTER_FIELDS},
                "anomalies": list(active.keys()) + ([f + "_inc" for f, _, _ in COUNTER_FIELDS if deltas[f] > 0]),
                "history": hist,
            })

        pub_nodes.append({
            "node": idx, "ranks": ranks, "host_id": hid,
            "stale": False, "missing": False, "stale_age_s": 0, "err": None,
            "last_ok_bjt": fmt_bjt(ts),
            "remaps": hstate.get("remaps", [])[-3:],
            "expected": len(keys), "active": n_active, "down": n_down, "degraded": n_deg,
            "stale_ports": 0, "excluded_count": len(excluded),
            "rx_sum": round(n_rx, 2) if n_rx_ok else None,
            "tx_sum": round(n_tx, 2) if n_rx_ok else None,
            "rate_mode": Counter(n_rates).most_common(1)[0][0] if n_rates else None,
            "hist_down": n_hist_down, "hist_err": n_hist_err,
            "new_anomalies": n_new_anom,
            "ports": node_ports,
        })

    # Compute overall summary
    out = {
        "version": 1,
        "generated_at": round(now, 1),
        "generated_bjt": fmt_bjt(now),
        "started_at": round(state["started_at"], 1),
        "started_bjt": fmt_bjt(state["started_at"]),
        "samples": samples_n,
        "job_alias": job_alias,
        "expected_rate_gbps": expected_rate,
        "summary": {
            "hosts_expected": len(rows),
            "hosts_ok": hosts_ok,
            "hosts_stale": hosts_stale,
            "ports_expected": total_expected_ports,
            "ports_active": total_active_ports,
            "ports_down": total_down_ports,
            "ports_degraded": total_degraded_ports,
            "ports_stale": total_stale_ports,
            "ports_missing": total_missing_ports,
            "ports_excluded": total_excluded,
            "active_anomalies": active_anomaly_count,
            "new_err_ports": new_err_ports,
            "hist_down_ports": hist_down_ports,
            "hist_err_ports": hist_err_ports,
            "rx_total_gbs": round(total_rx, 2) if rx_covered else None,
            "tx_total_gbs": round(total_tx, 2) if rx_covered else None,
            "rate_covered_ports": rx_covered,
        },
        "events": state.get("events", [])[:80],
        "nodes": pub_nodes,
    }

    # Hard privacy assertion: never publish internal IPs or scrape ports
    payload = json.dumps(out, ensure_ascii=False, separators=(",", ":"))
    leak = IP_LEAK_RE.search(payload)
    if leak:
        raise RuntimeError(f"Privacy guard blocked ib.json containing forbidden pattern: {leak.group(0)}")

    _save_json_atomic(state_path, state, mode=0o600)
    tmp = out_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(payload)
    os.replace(tmp, out_path)
    return out


if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import update as U
    jdir = U.discover_job()
    jm = U.job_meta(jdir)
    job = U.running_job(jm["name"])
    force = "--force" in sys.argv
    res = collect_ib(job, jm, U.DATA_DIR, force=force)
    s = res["summary"]
    print(f"OK {res['generated_bjt']} job={res['job_alias']} hosts={s['hosts_ok']}/{s['hosts_expected']} "
          f"ports={s['ports_active']}/{s['ports_expected']} excl={s['ports_excluded']} "
          f"down={s['ports_down']} deg={s['ports_degraded']} stale={s['ports_stale']} "
          f"hist_down={s['hist_down_ports']} hist_err={s['hist_err_ports']} "
          f"rx={s['rx_total_gbs']} tx={s['tx_total_gbs']} GB/s")
