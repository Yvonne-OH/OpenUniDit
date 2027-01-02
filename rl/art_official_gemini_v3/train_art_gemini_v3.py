"""Official-Style DiffusionART with Joint 32-Image Gemini 3.8 Flash (75%) + V3 Alignment (25%) on EMA48000.

Key upgrades over legacy ART v2/k32:
1. Upgraded base checkpoint EMA8000 -> EMA48000.
2. Official vanzll/DiffusionART dynamics: LoRA r=32/alpha=64 (2x), lr=3e-4, updates_per_rollout=2 (Window 0 full + Window 1 kl=1e-5 drift restoration), focused s in [0.15, 0.88] M=8.
3. Reversed reward weights from V3 60%/Gemini 40% -> Gemini 75% + V3 25% (fixes layout/framing/text inversions found in coverage3/cropguide).
4. Full giga-rl-group-judge v1 K=32 joint blind judging per prompt (16 prompts/round, 768px q=85 JPEG to prevent 30MB HTTP timeouts) + PFS-cached V3 SingleImageReward (zero /root/.cache dependency).
5. Pre-encoded PE text cache (Qwen3.5-9B offloaded) + built-in fixed-32-prompt dual-metric eval (V3 + Open3) every 10 updates.
"""
import concurrent.futures
import datetime
import hashlib
import json
import math
import os
import random
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import urllib3
import yaml

from core import collect_batched_cached, direction, objective, schedule, stratified_focused_indices
from gemini_judge import JointGeminiJudge
from policy import GigaV2
from open3_reward import Open3

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)


def check_stop():
    if Path("STOP").exists():
        raise RuntimeError("operator stop: STOP")


def digest(values):
    h = hashlib.sha256()
    for v in values:
        h.update(v.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def lora_delta_norm(params: dict, scale: float) -> float:
    sq = 0.0
    with torch.no_grad():
        for k, a in params.items():
            if k.endswith(".lora_A"):
                b = params[k.replace(".lora_A", ".lora_B")]
                ba = torch.matmul(b.float(), a.float()) * scale
                sq += float(ba.square().sum().item())
    return math.sqrt(sq)


def load_train_prompts(root: Path):
    plans = json.loads((root / "extend/plans320.json").read_text())
    rows, seen = [], set()
    for plan in plans:
        for idx in plan["indices"]:
            assert idx not in seen
            seen.add(idx)
            raw = (root / f"extend/cache/{idx:05d}.json").read_bytes()
            assert hashlib.sha256(raw).hexdigest() == plan["files"][str(idx)]
            d = json.loads(raw)
            rows.append(dict(index=idx, prompt=d["prompt"], effective_prompt=d["effective_prompt"]))
    assert len(rows) == 320
    return rows


def load_dev_prompts(dev_dir: Path):
    fixed = json.loads((dev_dir / "fixed.json").read_text())
    pe_path = dev_dir / "cache/00000.json"
    assert hashlib.sha256(pe_path.read_bytes()).hexdigest() == (dev_dir / "pe.digest").read_text().strip()
    pe = json.loads(pe_path.read_text())
    assert len(fixed) == len(pe) == 32
    items = []
    for r, e in zip(fixed, pe):
        assert r["id"] == e["id"] and r["prompt"] == e["prompt"]
        items.append(dict(id=r["id"], prompt=r["prompt"], effective_prompt=e["effective_prompt"], seeds=r["seeds"]))
    return items


@torch.no_grad()
def preencode_all(p, train_rows, dev_items, rank, world):
    t0 = time.time()
    my_train_indices = list(range(rank, len(train_rows), world))
    train_cache = {}
    for idx in my_train_indices:
        c0, c1 = p.encode(train_rows[idx]["effective_prompt"])
        train_cache[idx] = (c0.cpu(), c1.cpu())
    my_dev_indices = list(range(rank, len(dev_items), world))
    dev_cache = {}
    for idx in my_dev_indices:
        c0, c1 = p.encode(dev_items[idx]["effective_prompt"])
        dev_cache[idx] = (c0.cpu(), c1.cpu())
    p.text.cpu()
    torch.cuda.empty_cache()
    if rank == 0:
        print(f"[init] pre-encoded {len(my_train_indices)} train + {len(my_dev_indices)} dev prompts/rank in {time.time()-t0:.1f}s", flush=True)
    return my_train_indices, train_cache, my_dev_indices, dev_cache


def score_v3_batch(v3_scorer, pil_imgs: list, prompt: str) -> list:
    shm_root = "/dev/shm" if os.path.isdir("/dev/shm") else None
    scores = []
    with tempfile.TemporaryDirectory(prefix="artgv3_", dir=shm_root) as td:
        for j, im in enumerate(pil_imgs):
            fp = os.path.join(td, f"{j:02d}.png")
            im.save(fp, compress_level=1)
            scores.append(float(v3_scorer.score(fp, dimension="alignment", caption=prompt)["reward"]))
    return scores


@torch.no_grad()
def score_open3_batch(open3, pil_imgs: list, prompt: str, dev: torch.device):
    open3.condition(prompt)
    tensors = torch.stack([
        torch.from_numpy(np.array(im.convert("RGB"))).permute(2, 0, 1).float() / 255.0
        for im in pil_imgs
    ]).to(dev)
    vals = open3(tensors)
    return vals.sum(dim=1).tolist(), vals.tolist()


def fuse_gemini_v3(gem_scores: list, v3_scores: list, w_gem: float = 0.75, w_v3: float = 0.25, conflict_below: float = -0.80):
    """Per-group z-score fusion: Gemini 75% (lead on layout/text/counting) + V3 25% (aesthetic tie-breaker)."""
    g = torch.tensor(gem_scores, dtype=torch.float64)
    v = torch.tensor(v3_scores, dtype=torch.float64)
    sg, sv = g.std(unbiased=False).item(), v.std(unbiased=False).item()
    if sg < 1e-6 and sv < 1e-6:
        return None, 0.0, "flat"
    if sg < 1e-6:
        return ((v - v.mean()) / sv).tolist(), 0.0, "only_v3"
    if sv < 1e-6:
        return ((g - g.mean()) / sg).tolist(), 0.0, "only_gemini"
    zg = (g - g.mean()) / sg
    zv = (v - v.mean()) / sv
    corr = float(torch.cosine_similarity(zg, zv, dim=0).item())
    if corr < conflict_below:
        # When V3 strongly disagrees with Gemini, trust Gemini alone rather than dropping layout/text signal
        return zg.tolist(), corr, "conflict_gemini_only"
    comb = (w_gem * zg + w_v3 * zv) / (w_gem + w_v3)
    if float((comb.max() - comb.min()).item()) <= 1e-6:
        return None, corr, "cancelled"
    return comb.tolist(), corr, "both"


@torch.no_grad()
def eval_fixed_dev32(p, open3, v3_scorer, cfg, dev_items, my_dev_indices, dev_cache, step, rank, world, base_scores=None):
    t0 = time.time()
    p.model.eval()
    out_dir = Path(f"eval/step{step:03d}")
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
    dist.barrier()

    grid = schedule(cfg["steps"], cfg["shift"])
    local_rows = []
    for idx in my_dev_indices:
        check_stop()
        item = dev_items[idx]
        cond = (dev_cache[idx][0].to(p.device), dev_cache[idx][1].to(p.device))
        seeds = item["seeds"]
        xs = [torch.randn(p.shape, device=p.device, generator=torch.Generator(device=p.device).manual_seed(s)) for s in seeds]
        x = torch.cat(xs, dim=0)
        for u, v in zip(grid, grid[1:]):
            check_stop()
            x = x + (v - u) * p.predict_batch(x, u, cond, cfg["cfg"]).float()
        imgs = p.decode_batch(x)
        o3_sums, o3_parts = score_open3_batch(open3, imgs, item["prompt"], p.device)
        v3_vals = score_v3_batch(v3_scorer, imgs, item["prompt"])
        for j, (s, im) in enumerate(zip(seeds, imgs)):
            im.save(out_dir / f"{item['id']}-{s}.png")
            sc = o3_parts[j]
            local_rows.append(dict(
                id=item["id"], seed=int(s), step=int(step),
                pick_div26=float(sc[0]), clip=float(sc[1]), hps21=float(sc[2]),
                open3=float(o3_sums[j]), v3=float(v3_vals[j]),
            ))

    gathered = [None] * world
    dist.all_gather_object(gathered, local_rows)
    dist.barrier()
    all_rows = sorted([x for part in gathered for x in part], key=lambda d: (d["id"], d["seed"]))
    assert len(all_rows) == 64

    summary = None
    if rank == 0:
        (out_dir / "scores.json").write_text(json.dumps(all_rows, indent=2) + "\n")
        arr_o3 = np.array([[d["pick_div26"], d["clip"], d["hps21"], d["open3"]] for d in all_rows])
        arr_v3 = np.array([d["v3"] for d in all_rows])
        summary = dict(
            step=int(step), seconds=round(time.time() - t0, 2),
            open3=float(arr_o3[:, 3].mean()), pick_div26=float(arr_o3[:, 0].mean()),
            clip=float(arr_o3[:, 1].mean()), hps21=float(arr_o3[:, 2].mean()),
            v3=float(arr_v3.mean()), v3_std=float(arr_v3.std()),
        )
        if base_scores is not None:
            b_o3 = np.array([[d["pick_div26"], d["clip"], d["hps21"], d["open3"]] for d in base_scores])
            b_v3 = np.array([d["v3"] for d in base_scores])
            d_o3, d_v3 = arr_o3 - b_o3, arr_v3 - b_v3
            p_o3 = d_o3[:, 3].reshape(32, 2).mean(1)
            p_v3 = d_v3.reshape(32, 2).mean(1)
            se_o3 = float(p_o3.std(ddof=1) / math.sqrt(32))
            se_v3 = float(p_v3.std(ddof=1) / math.sqrt(32))
            summary.update(
                delta_open3=float(d_o3[:, 3].mean()), wins_open3=int((d_o3[:, 3] > 0).sum()),
                losses_open3=int((d_o3[:, 3] < 0).sum()),
                z_open3=float(p_o3.mean() / se_o3) if se_o3 > 0 else 0.0,
                gain_sigma_open3=float(d_o3[:, 3].mean() / float(b_o3[:, 3].std())),
                delta_v3=float(d_v3.mean()), wins_v3=int((d_v3 > 0).sum()),
                losses_v3=int((d_v3 < 0).sum()),
                z_v3=float(p_v3.mean() / se_v3) if se_v3 > 0 else 0.0,
                gain_sigma_v3=float(d_v3.mean() / max(float(b_v3.std()), 1e-6)),
            )
        with Path("eval/history.jsonl").open("a") as f:
            f.write(json.dumps(summary) + "\n")
        print(f"[eval step={step}] {json.dumps(summary)}", flush=True)
    return all_rows, summary


def load_gemini_key(cfg: dict) -> str:
    env_k = os.environ.get("GEMINI_GATEWAY_API_KEY", "").strip()
    if env_k:
        return env_k
    kf = Path(cfg["gemini"]["key_file"])
    if kf.exists():
        return kf.read_text().strip()
    raise RuntimeError(f"Gemini gateway key missing: set GEMINI_GATEWAY_API_KEY or create {kf} (chmod 600)")


def main():
    rank = int(os.environ["LOCAL_RANK"])
    world = int(os.environ["WORLD_SIZE"])
    assert world >= 1
    torch.cuda.set_device(rank)
    dev = torch.device("cuda", rank)
    dist.init_process_group("nccl", device_id=dev, timeout=datetime.timedelta(minutes=30))

    cfg = yaml.safe_load(Path("config.yaml").read_text())
    info = json.loads(Path("base-lock.json").read_text())
    assert cfg["weights"] == info["weights"] and info["sha"].startswith("1be4f820")

    api_key = load_gemini_key(cfg)
    judge = JointGeminiJudge(
        api_key=api_key,
        url=cfg["gemini"]["url"],
        models=cfg["gemini"]["models"],
        cache_dir=Path("logs/judge_cache"),
        k_images=int(cfg["k_per_prompt"]),
        image_size=int(cfg["gemini"]["image_size"]),
        jpeg_quality=int(cfg["gemini"]["jpeg_quality"]),
        timeout=float(cfg["gemini"]["timeout"]),
    )

    end_updates = int(sys.argv[1]) if len(sys.argv) > 1 else int(cfg["end_updates"])
    eval_every = int(cfg["eval_every"])
    prompts_per_rank = max(1, int(cfg.get("prompts_per_rank", max(1, int(cfg["prompts_per_round"]) // 8))))
    cfg["prompts_per_round"] = prompts_per_rank * world
    K = int(cfg["k_per_prompt"])
    M_strat = int(cfg["stratified_timesteps"])
    windows_n = int(cfg.get("updates_per_rollout", 2))
    assert K % windows_n == 0
    lora_scale = float(cfg["lora"]["alpha"]) / float(cfg["lora"]["rank"])

    p = GigaV2(yaml.safe_load(Path("base.yaml").read_text()), cfg, cfg["weights"], dev)
    params = p.trainable
    assert len(params) == 288
    opt = torch.optim.AdamW(params.values(), lr=float(cfg["lr"]), betas=(0.9, 0.999), weight_decay=1e-4, eps=1e-8)
    ema_decay = float(cfg.get("ema_decay", 0.90))
    ema_params = {k: v.detach().clone() for k, v in params.items()}

    def swap_to_ema():
        backup = {k: v.detach().clone() for k, v in params.items()}
        with torch.no_grad():
            for k, v in params.items():
                v.copy_(ema_params[k])
        return backup

    def restore_from_backup(backup):
        with torch.no_grad():
            for k, v in params.items():
                v.copy_(backup[k])

    train_rows = load_train_prompts(Path(cfg["prompts_root"]))
    dev_items = load_dev_prompts(Path(cfg["dev_dir"]))
    my_train_indices, train_cache, my_dev_indices, dev_cache = preencode_all(p, train_rows, dev_items, rank, world)

    open3 = Open3(dev)
    sys.path.insert(0, str(Path(cfg["v3"]["code_dir"])))
    from score_single import SingleImageReward
    v3_scorer = SingleImageReward(
        Path(cfg["v3"]["checkpoint"]),
        Path(cfg["v3"]["assets"]),
        pick_path=Path(cfg["v3"]["pick_path"]),
        sig_path=Path(cfg["v3"]["sig_path"]),
    )
    dist.barrier()

    spec = dict(
        algo="DiffusionART Official + Joint K32 Gemini 3.8 Flash (75%) + V3 Alignment (25%)",
        end_updates=end_updates, lr=cfg["lr"], kl=cfg["kl"], gain=cfg["gain"],
        reference_noise=cfg["reference_noise"], k_per_prompt=K, prompts_per_round=cfg["prompts_per_round"],
        updates_per_rollout=windows_n, stratified_timesteps=M_strat, s_min=cfg["s_min"], s_max=cfg["s_max"],
        w_gemini=cfg["w_gemini"], w_v3=cfg["w_v3"], models=cfg["gemini"]["models"],
        lora_rank=cfg["lora"]["rank"], lora_alpha=cfg["lora"]["alpha"], host=os.uname().nodename,
    )

    sl = None
    if rank == 0 and cfg["swanlab"]["enabled"]:
        import swanlab
        sl_cfg = cfg["swanlab"]
        os.environ["SWANLAB_API_KEY"] = yaml.safe_load(Path(sl_cfg["config_source"]).read_text())["logging"]["swanlab"]["api_key"]
        settings = swanlab.Settings(
            terminal={"proxy_type": "none"},
            probe={k: False for k in ("hardware", "runtime", "requirements", "conda", "git", "swanlab", "monitor")},
        )
        run = swanlab.init(
            project=sl_cfg["project"],
            experiment_name=sl_cfg["experiment_name"],
            mode="online",
            settings=settings,
            logdir=str(Path("logs/swanlog").absolute()),
            config=spec,
        )
        Path("run.id").write_text(run.id)
        sl = swanlab
    dist.barrier()

    base_rows, base_sum = eval_fixed_dev32(
        p, open3, v3_scorer, cfg, dev_items, my_dev_indices, dev_cache, 0, rank, world, base_scores=None
    )
    if rank == 0 and sl is not None and base_sum is not None:
        sl.log({"eval/open3": base_sum["open3"], "eval/v3": base_sum["v3"], "eval/delta_open3": 0.0, "eval/delta_v3": 0.0}, step=0)
    dist.barrier()

    def synced_hash():
        hs = [None] * world
        dist.all_gather_object(hs, digest(params.values()))
        assert len(set(hs)) == 1
        return hs[0]

    prev_hash = synced_hash()
    updates, rnd = 0, 0
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=2)
    while updates < end_updates:
        check_stop()
        rnd += 1
        epoch = (rnd - 1) // (len(my_train_indices) // prompts_per_rank)
        slot_chunk = (rnd - 1) % (len(my_train_indices) // prompts_per_rank)
        rng_p = np.random.default_rng(cfg["seed"] + 7919 * epoch + 131 * rank)
        perm = rng_p.permutation(len(my_train_indices))
        step_pidxs = [my_train_indices[int(i)] for i in perm[slot_chunk * prompts_per_rank : (slot_chunk + 1) * prompts_per_rank]]

        # Phase 1: Rollout K=32 images/prompt, dispatch joint 32-image Gemini call async while scoring V3 on GPU
        t_col = time.time()
        pending = []
        for slot_i, pidx in enumerate(step_pidxs):
            check_stop()
            cond_gpu = (train_cache[pidx][0].to(dev), train_cache[pidx][1].to(dev))
            seed = int(cfg["seed"]) + 100000 * rnd + 1000 * rank + 64 * slot_i
            paths, ends = collect_batched_cached(p, cond_gpu, cfg, seed, k_images=K)
            pil_imgs = []
            for start in range(0, K, 2):
                pil_imgs.extend(p.decode_batch(ends[start : start + 2].to(dev)))
            prompt = train_rows[pidx]["prompt"]
            fut = pool.submit(judge.score_group, prompt, pil_imgs, seed)
            v3_vals = score_v3_batch(v3_scorer, pil_imgs, prompt)
            pending.append((pidx, paths, ends, v3_vals, fut))

        groups = []
        gem_ms, v3_ms, corrs = [], [], []
        gem_ok = 0
        for pidx, paths, ends, v3_vals, fut in pending:
            g_scores, g_meta = fut.result()
            v3_ms.append(float(np.mean(v3_vals)))
            if g_scores is not None:
                gem_ok += 1
                gem_ms.append(float(np.mean(g_scores)))
                fused, corr, _ = fuse_gemini_v3(g_scores, v3_vals, float(cfg["w_gemini"]), float(cfg["w_v3"]))
                corrs.append(corr)
                if fused is not None:
                    guide, rms = direction(ends, fused, band_limit=cfg.get('band_limit', 0.375))
                    if guide is not None:
                        groups.append(dict(pidx=pidx, cond=train_cache[pidx], paths=paths, guide=guide, rms=rms))
        col_sec = time.time() - t_col

        # Require at least 12/16 valid groups across all 8 ranks before updating
        ok_t = torch.tensor([len(groups), gem_ok], device=dev, dtype=torch.long)
        dist.all_reduce(ok_t)
        total_valid_groups, total_gem_ok = int(ok_t[0].item()), int(ok_t[1].item())
        min_vg = min(int(cfg.get("min_valid_groups", 10)), max(1, int(round(0.625 * cfg["prompts_per_round"]))))
        if total_valid_groups < min_vg:
            if rank == 0:
                print(f"[warn round={rnd}] only {total_valid_groups}/{cfg['prompts_per_round']} valid groups (gem_ok={total_gem_ok}), skipping round", flush=True)
            continue

        # Phase 2: Official 2-window DiffusionART updates
        p.model.train()
        per_w = K // windows_n
        for w_idx in range(windows_n):
            if updates >= end_updates:
                break
            check_stop()
            t_upd = time.time()
            opt.zero_grad(set_to_none=True)
            totals = torch.zeros(5, device=dev, dtype=torch.float64)
            local_count = max(1, len(groups) * per_w * M_strat)
            for g in groups:
                cond_gpu = (g["cond"][0].to(dev), g["cond"][1].to(dev))
                delta = g["guide"].to(dev) * float(cfg["gain"])
                order = list(range(K))
                random.Random(g["pidx"] + rnd * 997).shuffle(order)
                for j in order[w_idx * per_w : (w_idx + 1) * per_w]:
                    traj = g["paths"][j]
                    rng_t = random.Random(int(cfg["seed"]) + rnd * 100000 + g["pidx"] * 32 + j * 4 + w_idx)
                    picks_t = stratified_focused_indices(list(range(len(traj))), M_strat, rng_t)
                    for tid in picks_t:
                        x_cpu, s, dt, old_cpu = traj[tid]
                        x_gpu = x_cpu.to(dev, dtype=torch.float32)
                        kl_base = float(cfg.get("kl_base", 0.05))
                        v_ref = None
                        if kl_base > 0.0:
                            with torch.no_grad(), p.base_mode():
                                v_ref = p.predict_batch(x_gpu, s, cond_gpu, cfg["cfg"]).float()
                        v = p.predict_batch(x_gpu, s, cond_gpu, cfg["cfg"]).float()
                        loss, masked, energy, base_drift = objective(
                            v, old_cpu.to(v), s, dt, delta, float(cfg["reference_noise"]), float(cfg["kl"]),
                            v_ref=v_ref, kl_base=kl_base,
                        )
                        (loss / float(local_count)).backward()
                        totals[0] += loss.detach().double()
                        totals[1] += masked.double()
                        totals[2] += energy.double()
                        totals[3] += 1.0
                        totals[4] += base_drift.double()
                    traj.clear()

            dist.all_reduce(totals)
            for v in params.values():
                if v.grad is None:
                    v.grad = torch.zeros_like(v)
                dist.all_reduce(v.grad)
                v.grad.div_(float(world))

            grad_norm = float(torch.nn.utils.clip_grad_norm_(params.values(), float(cfg["clip"]), error_if_nonfinite=True).item())
            opt.step()
            with torch.no_grad():
                for k, v in params.items():
                    ema_params[k].mul_(ema_decay).add_(v.detach(), alpha=1.0 - ema_decay)
            updates += 1
            cur_hash = synced_hash()
            assert cur_hash != prev_hash
            prev_hash = cur_hash

            upd_sec = time.time() - t_upd
            cnt = max(1.0, float(totals[3].item()))
            d_norm = lora_delta_norm(params, lora_scale) if rank == 0 else 0.0
            metrics = dict(
                step=updates, round=rnd, window=w_idx,
                loss=float(totals[0].item() / cnt),
                masked_frac=float(totals[1].item() / cnt),
                mean_energy=float(totals[2].item() / cnt),
                base_kl_mse=float(totals[4].item() / cnt),
                ema_delta_norm=round(lora_delta_norm(ema_params, lora_scale), 4) if rank == 0 else 0.0,
                grad_norm=grad_norm,
                lora_delta_norm=round(d_norm, 4),
                valid_groups=total_valid_groups,
                gem_ok=total_gem_ok,
                train_gemini=round(float(np.mean(gem_ms)), 2) if gem_ms else 0.0,
                train_v3=round(float(np.mean(v3_ms)), 5) if v3_ms else 0.0,
                gem_v3_corr=round(float(np.mean(corrs)), 4) if corrs else 0.0,
                col_sec=round(col_sec, 1) if w_idx == 0 else 0.0,
                upd_sec=round(upd_sec, 1),
            )
            if rank == 0:
                with Path("logs/metrics.jsonl").open("a") as f:
                    f.write(json.dumps(metrics) + "\n")
                print(f"[art-gemv3 step {updates:03d}/{end_updates}] {json.dumps(metrics)}", flush=True)
                if sl is not None:
                    sl.log({f"train/{k}": v for k, v in metrics.items() if k not in ("step", "round", "window")}, step=updates)

            if updates % eval_every == 0 or updates == end_updates:
                if rank == 0:
                    ck_path = Path(f"checkpoints/step-{updates:04d}.pt")
                    tmp = ck_path.with_suffix(".tmp")
                    torch.save(
                        dict(
                            updates=updates, round=rnd, spec=spec, metrics=metrics,
                            lora={k: v.detach().cpu() for k, v in params.items()},
                            lora_ema={k: v.detach().cpu() for k, v in ema_params.items()},
                            optimizer=opt.state_dict(),
                        ),
                        tmp,
                    )
                    tmp.replace(ck_path)
                dist.barrier()
                _bak = swap_to_ema()
                try:
                    _, ev_sum = eval_fixed_dev32(
                        p, open3, v3_scorer, cfg, dev_items, my_dev_indices, dev_cache, updates, rank, world, base_scores=base_rows
                    )
                finally:
                    restore_from_backup(_bak)
                if rank == 0 and sl is not None and ev_sum is not None:
                    sl.log({
                        "eval/open3": ev_sum["open3"], "eval/v3": ev_sum["v3"],
                        "eval/delta_open3": ev_sum["delta_open3"], "eval/wins_open3": ev_sum["wins_open3"], "eval/z_open3": ev_sum["z_open3"],
                        "eval/delta_v3": ev_sum["delta_v3"], "eval/wins_v3": ev_sum["wins_v3"], "eval/z_v3": ev_sum["z_v3"],
                        "eval/gain_sigma_open3": ev_sum["gain_sigma_open3"], "eval/gain_sigma_v3": ev_sum["gain_sigma_v3"],
                    }, step=updates)
                dist.barrier()

    pool.shutdown(wait=False)
    if rank == 0:
        Path("COMPLETE").write_text(json.dumps(dict(finished_at=time.strftime("%F %T"), updates=updates)) + "\n")
        if sl is not None:
            sl.finish()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
