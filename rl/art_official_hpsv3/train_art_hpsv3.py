"""Official-Style DiffusionART + HPSv3 Trainer on 5B Dense DiT (EMA48000).

Follows official vanzll/DiffusionART (sd3_multireward_art.yaml):
- Algorithm: Aggregation-First Reward Tilting (unbiased unit-normalized covariance, rms direction norm,
  velocity_linear_sigma loss, updates_per_rollout=2 with drift-adaptive restoration kl=1e-5, noise=0.8)
- Optimizer & LoRA: LoRA rank=32, alpha=64 (scale=2.0), AdamW lr=3e-4, wd=1e-4, betas=(0.9, 0.999), clip=1.0
- Official Multi-Reward with HPSv2.1 -> HPSv3 upgrade:
  PickScore (1/3) + CLIPScore (1/3) + HPSv3 Qwen2-VL-7B (1/3), group z-score fused across K=12 rollouts/prompt
- Engineering speedups: pre-encoded PE text cache (Qwen3.5-9B offloaded), focused s in [0.15, 0.88] M=8 timesteps,
  HPSv3 GPU/CPU swap between scoring & backward (zero OOM on 80GB H800), built-in fixed-32-prompt eval every 10 updates.
"""
import datetime
import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import yaml

from core import collect_batched_cached, direction, objective, schedule, stratified_focused_indices
from hpsv3_scorer import HPSv3Scorer
from policy import GigaV2
from reward import Open3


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


@torch.no_grad()
def score_open3_parts(open3, pil_imgs: list, prompt: str, dev: torch.device):
    open3.condition(prompt)
    tensors = torch.stack([
        torch.from_numpy(np.array(im.convert("RGB"))).permute(2, 0, 1).float() / 255.0
        for im in pil_imgs
    ]).to(dev)
    vals = open3(tensors)
    assert vals.shape == (len(pil_imgs), 3) and vals.isfinite().all()
    return vals.tolist()  # list of [pick_div26, clip, hps21]


def fuse_official_hpsv3(picks: list, clips: list, hps3s: list, weights: dict):
    """Per-group z-score fusion of official multi-reward components: PickScore + CLIPScore + HPSv3."""
    comps = [("pickscore", picks), ("clipscore", clips), ("hpsv3", hps3s)]
    k = len(picks)
    comb = torch.zeros(k, dtype=torch.float64)
    w_sum = 0.0
    for name, vals in comps:
        w = float(weights.get(name, 0.0))
        if w <= 0.0:
            continue
        t = torch.tensor(vals, dtype=torch.float64)
        std = t.std(unbiased=False).item()
        if std > 1e-6:
            comb += w * ((t - t.mean()) / std)
            w_sum += w
    if w_sum <= 0.0:
        return None
    comb /= w_sum
    if float((comb.max() - comb.min()).item()) <= 1e-6:
        return None
    return comb.tolist()


@torch.no_grad()
def eval_fixed_dev32(p, open3, hps3, cfg, dev_items, my_dev_indices, dev_cache, step, rank, world, base_scores=None):
    t0 = time.time()
    p.model.eval()
    out_dir = Path(f"eval/step{step:03d}")
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
    dist.barrier()

    grid = schedule(cfg["steps"], cfg["shift"])
    decoded = []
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
        o3_parts = score_open3_parts(open3, imgs, item["prompt"], p.device)
        decoded.append((item, seeds, imgs, o3_parts))

    # Score all local dev images with HPSv3 in one GPU residency window
    hps3.to_gpu()
    local_rows = []
    for item, seeds, imgs, o3_parts in decoded:
        h3_vals = hps3.score_pil_batch(imgs, item["prompt"], microbatch=2)
        for j, (s, im) in enumerate(zip(seeds, imgs)):
            im.save(out_dir / f"{item['id']}-{s}.png")
            sc = o3_parts[j]
            local_rows.append(dict(
                id=item["id"], seed=int(s), step=int(step),
                pick_div26=float(sc[0]), clip=float(sc[1]), hps21=float(sc[2]),
                open3=float(sum(sc)), hps3=float(h3_vals[j]),
            ))
    hps3.to_cpu()

    gathered = [None] * world
    dist.all_gather_object(gathered, local_rows)
    dist.barrier()
    all_rows = sorted([x for part in gathered for x in part], key=lambda d: (d["id"], d["seed"]))
    assert len(all_rows) == 64

    summary = None
    if rank == 0:
        (out_dir / "scores.json").write_text(json.dumps(all_rows, indent=2) + "\n")
        arr = np.array([[d["pick_div26"], d["clip"], d["hps21"], d["open3"], d["hps3"]] for d in all_rows])
        summary = dict(
            step=int(step), seconds=round(time.time() - t0, 2),
            pick_div26=float(arr[:, 0].mean()), clip=float(arr[:, 1].mean()),
            hps21=float(arr[:, 2].mean()), open3=float(arr[:, 3].mean()),
            hps3=float(arr[:, 4].mean()), hps3_std=float(arr[:, 4].std()),
        )
        if base_scores is not None:
            b = np.array([[d["pick_div26"], d["clip"], d["hps21"], d["open3"], d["hps3"]] for d in base_scores])
            diff = arr - b
            # Paired z-score for HPSv3 and Open3
            def paired_stats(col):
                pd = diff[:, col].reshape(32, 2).mean(1)
                se = float(pd.std(ddof=1) / math.sqrt(32))
                z = float(pd.mean() / se) if se > 0 else 0.0
                sig = float(diff[:, col].mean() / max(float(b[:, col].std()), 1e-6))
                return float(diff[:, col].mean()), int((diff[:, col] > 0).sum()), int((diff[:, col] < 0).sum()), z, sig

            d_pick, w_pick, _, _, sig_pick = paired_stats(0)
            d_clip, _, _, _, sig_clip = paired_stats(1)
            d_o3, w_o3, l_o3, z_o3, sig_o3 = paired_stats(3)
            d_h3, w_h3, l_h3, z_h3, sig_h3 = paired_stats(4)
            comp_sigma = (sig_pick + sig_clip + sig_h3) / 3.0
            summary.update(
                delta_pick_div26=d_pick, delta_clip=d_clip, delta_hps21=float(diff[:, 2].mean()),
                delta_open3=d_o3, wins_open3=w_o3, losses_open3=l_o3, z_open3=z_o3, gain_sigma_open3=sig_o3,
                delta_hps3=d_h3, wins_hps3=w_h3, losses_hps3=l_h3, z_hps3=z_h3, gain_sigma_hps3=sig_h3,
                gain_sigma_pick=sig_pick, gain_sigma_clip=sig_clip,
                official_hps3_sigma=comp_sigma,
            )
        with Path("eval/history.jsonl").open("a") as f:
            f.write(json.dumps(summary) + "\n")
        print(f"[eval step={step}] {json.dumps(summary)}", flush=True)
    return all_rows, summary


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

    updates = 0
    train_rows = load_train_prompts(Path(cfg["prompts_root"]))
    dev_items = load_dev_prompts(Path(cfg["dev_dir"]))
    my_train_indices, train_cache, my_dev_indices, dev_cache = preencode_all(p, train_rows, dev_items, rank, world)

    open3 = Open3(dev)
    hps3 = HPSv3Scorer(Path(cfg["hpsv3_assets"]), dev)
    dist.barrier()

    spec = dict(
        algo="DiffusionART Official Multi-Reward (PickScore + CLIPScore + HPSv3, K=12, alpha=64, lr=3e-4, kl=1e-5)",
        end_updates=end_updates, lr=cfg["lr"], kl=cfg["kl"], gain=cfg["gain"],
        reference_noise=cfg["reference_noise"], k_per_prompt=K, prompts_per_round=cfg["prompts_per_round"],
        updates_per_rollout=windows_n, stratified_timesteps=M_strat, s_min=cfg["s_min"], s_max=cfg["s_max"],
        reward_weights=cfg["reward_weights"], lora_rank=cfg["lora"]["rank"], lora_alpha=cfg["lora"]["alpha"],
        host=os.uname().nodename,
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
        p, open3, hps3, cfg, dev_items, my_dev_indices, dev_cache, 0, rank, world, base_scores=None
    )
    if rank == 0 and sl is not None and base_sum is not None:
        sl.log({
            "eval/hps3": base_sum["hps3"], "eval/open3": base_sum["open3"],
            "eval/pick_div26": base_sum["pick_div26"], "eval/clip": base_sum["clip"], "eval/hps21": base_sum["hps21"],
            "eval/delta_hps3": 0.0, "eval/delta_open3": 0.0, "eval/official_hps3_sigma": 0.0,
        }, step=0)
    best_sigma = 0.0
    dist.barrier()

    def synced_hash():
        hs = [None] * world
        dist.all_gather_object(hs, digest(params.values()))
        assert len(set(hs)) == 1
        return hs[0]

    prev_hash = synced_hash()
    rnd = 0
    while updates < end_updates:
        check_stop()
        rnd += 1
        epoch = (rnd - 1) // (len(my_train_indices) // prompts_per_rank)
        slot_chunk = (rnd - 1) % (len(my_train_indices) // prompts_per_rank)
        rng_p = np.random.default_rng(cfg["seed"] + 7919 * epoch + 131 * rank)
        perm = rng_p.permutation(len(my_train_indices))
        step_pidxs = [my_train_indices[int(i)] for i in perm[slot_chunk * prompts_per_rank : (slot_chunk + 1) * prompts_per_rank]]

        # Phase 1a: Rollout K=12 images/prompt and score PickScore + CLIP
        t_col = time.time()
        raw_groups = []
        for slot_i, pidx in enumerate(step_pidxs):
            check_stop()
            cond_gpu = (train_cache[pidx][0].to(dev), train_cache[pidx][1].to(dev))
            seed = int(cfg["seed"]) + 100000 * rnd + 1000 * rank + 32 * slot_i
            paths, ends = collect_batched_cached(p, cond_gpu, cfg, seed, k_images=K)
            pil_imgs = []
            for start in range(0, K, 2):
                pil_imgs.extend(p.decode_batch(ends[start : start + 2].to(dev)))
            prompt = train_rows[pidx]["prompt"]
            o3_parts = score_open3_parts(open3, pil_imgs, prompt, dev)
            raw_groups.append((pidx, prompt, paths, ends, pil_imgs, o3_parts))

        # Phase 1b: Move HPSv3 (Qwen2-VL-7B) to GPU, score all K*prompts images, then offload back to CPU
        hps3.to_gpu()
        groups = []
        pick_ms, clip_ms, hps3_ms = [], [], []
        for pidx, prompt, paths, ends, pil_imgs, o3_parts in raw_groups:
            check_stop()
            h3_vals = hps3.score_pil_batch(pil_imgs, prompt, microbatch=4)
            picks = [x[0] for x in o3_parts]
            clips = [x[1] for x in o3_parts]
            pick_ms.append(float(np.mean(picks)))
            clip_ms.append(float(np.mean(clips)))
            hps3_ms.append(float(np.mean(h3_vals)))
            fused = fuse_official_hpsv3(picks, clips, h3_vals, cfg["reward_weights"])
            if fused is not None:
                guide, rms = direction(ends, fused, band_limit=cfg.get('band_limit', 0.375))
                if guide is not None:
                    groups.append(dict(pidx=pidx, cond=train_cache[pidx], paths=paths, guide=guide, rms=rms))
        hps3.to_cpu()
        del raw_groups
        col_sec = time.time() - t_col

        # Phase 2: Official 2-window DiffusionART updates (Window 0: pure step; Window 1: drift-adaptive restoration)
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
                    rng_t = random.Random(int(cfg["seed"]) + rnd * 100000 + g["pidx"] * 16 + j * 4 + w_idx)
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
                train_pick=round(float(np.mean(pick_ms)), 5),
                train_clip=round(float(np.mean(clip_ms)), 5),
                train_hps3=round(float(np.mean(hps3_ms)), 4),
                col_sec=round(col_sec, 1) if w_idx == 0 else 0.0,
                upd_sec=round(upd_sec, 1),
            )
            if rank == 0:
                with Path("logs/metrics.jsonl").open("a") as f:
                    f.write(json.dumps(metrics) + "\n")
                print(f"[art-hpsv3 step {updates:03d}/{end_updates}] {json.dumps(metrics)}", flush=True)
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
                        p, open3, hps3, cfg, dev_items, my_dev_indices, dev_cache, updates, rank, world, base_scores=base_rows
                    )
                finally:
                    restore_from_backup(_bak)
                stop_flag = torch.tensor([0], device=dev)
                if rank == 0 and ev_sum is not None:
                    csig = float(ev_sum["official_hps3_sigma"])
                    if sl is not None:
                        sl.log({
                            "eval/hps3": ev_sum["hps3"], "eval/open3": ev_sum["open3"],
                            "eval/pick_div26": ev_sum["pick_div26"], "eval/clip": ev_sum["clip"], "eval/hps21": ev_sum["hps21"],
                            "eval/delta_hps3": ev_sum["delta_hps3"], "eval/wins_hps3": ev_sum["wins_hps3"], "eval/z_hps3": ev_sum["z_hps3"],
                            "eval/gain_sigma_hps3": ev_sum["gain_sigma_hps3"],
                            "eval/delta_open3": ev_sum["delta_open3"], "eval/wins_open3": ev_sum["wins_open3"], "eval/z_open3": ev_sum["z_open3"],
                            "eval/gain_sigma_open3": ev_sum["gain_sigma_open3"],
                            "eval/official_hps3_sigma": csig,
                        }, step=updates)
                    if csig > best_sigma:
                        best_sigma = csig
                    if csig < best_sigma - float(cfg.get("auto_stop_sigma_drop", 0.30)):
                        Path("AUTO_STOPPED").write_text(json.dumps(dict(step=updates, eval=ev_sum, best=best_sigma)) + "\n")
                        stop_flag[0] = 1
                dist.broadcast(stop_flag, src=0)
                dist.barrier()
                if int(stop_flag[0].item()) == 1:
                    updates = end_updates
                    break

    if rank == 0:
        Path("COMPLETE").write_text(json.dumps(dict(finished_at=time.strftime("%F %T"), updates=updates)) + "\n")
        if sl is not None:
            sl.finish()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
