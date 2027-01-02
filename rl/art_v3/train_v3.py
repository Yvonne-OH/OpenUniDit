"""ART v3 Trainer (EMA48000, K=8, V3 Alignment + Open3 Local Dual-Reward, Focused s in [0.15, 0.88], Relaxed KL=2e-4).

Fixes 4 verified root causes of legacy ART v2:
1. Upgraded base checkpoint from EMA8000 -> EMA48000.
2. Zero external API bottleneck: 100% local dual reward (Self-developed V3 alignment 50% + Open3 50%).
3. Unblocked learning dynamics: lr=2.0e-4, kl=2.0e-4 (20x wider trust region vs 1e-5), K=8 cleaner covariance,
   stratified M=8 timesteps focused on composition/structure window s in [0.15, 0.88].
4. 4x faster rollout: CPU-cached pre-encoded PE text embeddings (Qwen3.5-9B offloaded after init) + built-in
   distributed fixed-32-prompt (64 images) Open3 & V3 dual-metric eval every 10 updates + auto-early-stop guard.
"""
import datetime
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import yaml

from core import collect_batched_cached, direction, objective, stratified_focused_indices
from policy import GigaV2
from reward import Open3


def check_stop():
    for f in ("STOP",):
        if Path(f).exists():
            raise RuntimeError(f"operator stop: {f}")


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
        print(
            f"[init] pre-encoded {len(my_train_indices)} train + {len(my_dev_indices)} dev prompts/rank in {time.time()-t0:.1f}s",
            flush=True,
        )
    return my_train_indices, train_cache, my_dev_indices, dev_cache


def score_v3_batch(v3_scorer, pil_imgs: list, prompt: str) -> list:
    scores = []
    with tempfile.TemporaryDirectory(prefix="artv3_v3_") as td:
        for j, im in enumerate(pil_imgs):
            fp = os.path.join(td, f"{j}.png")
            im.save(fp)
            res = v3_scorer.score(fp, prompt, "alignment")
            scores.append(float(res["reward"]))
    return scores


@torch.no_grad()
def score_open3_batch(open3, pil_imgs: list, prompt: str, dev: torch.device):
    open3.condition(prompt)
    tensors = torch.stack([
        torch.from_numpy(np.array(im.convert("RGB"))).permute(2, 0, 1).float() / 255.0
        for im in pil_imgs
    ]).to(dev)
    vals = open3(tensors)
    assert vals.shape == (len(pil_imgs), 3) and vals.isfinite().all()
    return vals.sum(dim=1).tolist(), vals.tolist()


def fuse_dual(v3_scores: list, o3_scores: list, w_v3: float, w_o3: float):
    a = torch.tensor(v3_scores, dtype=torch.float64)
    b = torch.tensor(o3_scores, dtype=torch.float64)
    std_a = a.std(unbiased=False).item()
    std_b = b.std(unbiased=False).item()
    if std_a < 1e-6 and std_b < 1e-6:
        return None, 0.0
    za = (a - a.mean()) / max(std_a, 1e-6)
    zb = (b - b.mean()) / max(std_b, 1e-6)
    corr = float(torch.cosine_similarity(za, zb, dim=0).item()) if (std_a > 1e-6 and std_b > 1e-6) else 0.0
    comb = (w_v3 * za + w_o3 * zb) / (w_v3 + w_o3)
    if float((comb.max() - comb.min()).item()) <= 1e-6:
        return None, corr
    return comb.tolist(), corr


@torch.no_grad()
def eval_fixed_dev32(p, open3, v3_scorer, cfg, dev_items, my_dev_indices, dev_cache, step, rank, world, base_scores=None):
    t0 = time.time()
    p.model.eval()
    out_dir = Path(f"eval/step{step:03d}")
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
    dist.barrier()

    from core import schedule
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
            d_o3 = arr_o3 - b_o3
            d_v3 = arr_v3 - b_v3
            p_o3 = d_o3[:, 3].reshape(32, 2).mean(1)
            se_o3 = float(p_o3.std(ddof=1) / math.sqrt(32))
            p_v3 = d_v3.reshape(32, 2).mean(1)
            se_v3 = float(p_v3.std(ddof=1) / math.sqrt(32))
            summary.update(
                delta_open3=float(d_o3[:, 3].mean()),
                delta_pick_div26=float(d_o3[:, 0].mean()),
                delta_clip=float(d_o3[:, 1].mean()),
                delta_hps21=float(d_o3[:, 2].mean()),
                wins_open3=int((d_o3[:, 3] > 0).sum()),
                losses_open3=int((d_o3[:, 3] < 0).sum()),
                z_open3=float(p_o3.mean() / se_o3) if se_o3 > 0 else 0.0,
                gain_sigma_open3=float(d_o3[:, 3].mean() / float(b_o3[:, 3].std())),
                delta_v3=float(d_v3.mean()),
                wins_v3=int((d_v3 > 0).sum()),
                losses_v3=int((d_v3 < 0).sum()),
                z_v3=float(p_v3.mean() / se_v3) if se_v3 > 0 else 0.0,
                gain_sigma_v3=float(d_v3.mean() / max(float(b_v3.std()), 1e-6)),
            )
        with Path("eval/history.jsonl").open("a") as f:
            f.write(json.dumps(summary) + "\n")
        print(f"[eval step={step}] {json.dumps(summary)}", flush=True)
    return all_rows, summary


def main():
    rank = int(os.environ["LOCAL_RANK"])
    world = int(os.environ["WORLD_SIZE"])
    assert world == 8
    torch.cuda.set_device(rank)
    dev = torch.device("cuda", rank)
    dist.init_process_group("nccl", device_id=dev, timeout=datetime.timedelta(minutes=30))

    cfg = yaml.safe_load(Path("config.yaml").read_text())
    info = json.loads(Path("base-lock.json").read_text())
    assert cfg["weights"] == info["weights"] and info["sha"].startswith("1be4f820")

    end_updates = int(sys.argv[1]) if len(sys.argv) > 1 else int(cfg["end_updates"])
    eval_every = int(cfg["eval_every"])
    prompts_per_rank = int(cfg["prompts_per_round"]) // world
    K = int(cfg["k_per_prompt"])
    M_strat = int(cfg["stratified_timesteps"])
    windows_n = int(cfg.get("windows", 2))
    assert K % windows_n == 0
    lora_scale = float(cfg["lora"]["alpha"]) / float(cfg["lora"]["rank"])

    p = GigaV2(yaml.safe_load(Path("base.yaml").read_text()), cfg, cfg["weights"], dev)
    params = p.trainable
    assert len(params) == 288
    opt = torch.optim.AdamW(params.values(), lr=float(cfg["lr"]), betas=(0.9, 0.999), weight_decay=1e-4, eps=1e-8)

    updates = 0
    resume_from = cfg.get("resume_from")
    if resume_from:
        ck = torch.load(Path(resume_from), map_location="cpu", weights_only=True)
        updates = int(ck["updates"])
        for k, v in params.items():
            v.data.copy_(ck["lora"][k])
        if not bool(cfg.get("reset_optimizer", False)) and "optimizer" in ck:
            opt.load_state_dict(ck["optimizer"])
        for pg in opt.param_groups:
            pg["lr"] = float(cfg["lr"])
        del ck

    # Load prompts & pre-encode, then offload Qwen3.5-9B
    train_rows = load_train_prompts(Path(cfg["prompts_root"]))
    dev_items = load_dev_prompts(Path(cfg["dev_dir"]))
    my_train_indices, train_cache, my_dev_indices, dev_cache = preencode_all(p, train_rows, dev_items, rank, world)

    # Load local dual rewards: Open3 + V3 SingleImageReward (1 instance per GPU)
    open3 = Open3(dev)
    sys.path.insert(0, str(Path(cfg["v3"]["code_dir"])))
    from score_single import SingleImageReward
    v3_scorer = SingleImageReward(Path(cfg["v3"]["checkpoint"]), Path(cfg["v3"]["assets"]))
    dist.barrier()

    spec = dict(
        algo="DiffusionART v3 (EMA48000, K=8, V3+Open3 Local Dual-Reward, Focused s=[0.15,0.88], KL=2e-4)",
        start_updates=updates, end_updates=end_updates,
        lr=cfg["lr"], kl=cfg["kl"], gain=cfg["gain"], reference_noise=cfg["reference_noise"],
        k_per_prompt=K, prompts_per_round=cfg["prompts_per_round"], windows=windows_n,
        stratified_timesteps=M_strat, s_min=cfg["s_min"], s_max=cfg["s_max"],
        w_v3=cfg["w_v3"], w_open3=cfg["w_open3"],
        lora_rank=cfg["lora"]["rank"], lora_alpha=cfg["lora"]["alpha"],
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

    # Step 0 baseline eval on fixed 32 prompts (captures both exact Open3 and V3 alignment)
    base_rows, base_sum = eval_fixed_dev32(
        p, open3, v3_scorer, cfg, dev_items, my_dev_indices, dev_cache, updates, rank, world, base_scores=None
    )
    if rank == 0 and sl is not None and base_sum is not None:
        sl.log({
            "eval/open3": base_sum["open3"], "eval/v3": base_sum["v3"],
            "eval/pick_div26": base_sum["pick_div26"], "eval/clip": base_sum["clip"], "eval/hps21": base_sum["hps21"],
            "eval/delta_open3": 0.0, "eval/delta_v3": 0.0,
        }, step=updates)
    best_combined_sigma = 0.0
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
        t_rnd = time.time()
        epoch = (rnd - 1) // (len(my_train_indices) // prompts_per_rank)
        slot_chunk = (rnd - 1) % (len(my_train_indices) // prompts_per_rank)
        rng_p = np.random.default_rng(cfg["seed"] + 7919 * epoch + 131 * rank)
        perm = rng_p.permutation(len(my_train_indices))
        step_pidxs = [my_train_indices[int(i)] for i in perm[slot_chunk * prompts_per_rank : (slot_chunk + 1) * prompts_per_rank]]

        # Phase 1: Collect K=8 trajectories per prompt + score locally with V3 & Open3
        t_col = time.time()
        groups = []
        v3_means, o3_means, corrs = [], [], []
        for slot_i, pidx in enumerate(step_pidxs):
            check_stop()
            cond_gpu = (train_cache[pidx][0].to(dev), train_cache[pidx][1].to(dev))
            seed = int(cfg["seed"]) + 100000 * rnd + 1000 * rank + 32 * slot_i
            paths, ends = collect_batched_cached(p, cond_gpu, cfg, seed, k_images=K)
            pil_imgs = []
            for start in range(0, K, 2):
                pil_imgs.extend(p.decode_batch(ends[start : start + 2].to(dev)))
            prompt = train_rows[pidx]["prompt"]
            o3_vals, _ = score_open3_batch(open3, pil_imgs, prompt, dev)
            v3_vals = score_v3_batch(v3_scorer, pil_imgs, prompt)
            fused, corr = fuse_dual(v3_vals, o3_vals, float(cfg["w_v3"]), float(cfg["w_open3"]))
            v3_means.append(float(np.mean(v3_vals)))
            o3_means.append(float(np.mean(o3_vals)))
            corrs.append(corr)
            if fused is not None:
                guide, rms = direction(ends, fused)
                if guide is not None:
                    groups.append(dict(pidx=pidx, cond=train_cache[pidx], paths=paths, guide=guide, rms=rms))
        col_sec = time.time() - t_col

        # Phase 2: Windowed updates (2 windows x K/2 trajectories per prompt)
        p.model.train()
        per_w = K // windows_n
        for w_idx in range(windows_n):
            if updates >= end_updates:
                break
            check_stop()
            t_upd = time.time()
            opt.zero_grad(set_to_none=True)
            totals = torch.zeros(4, device=dev, dtype=torch.float64)
            local_count = max(1, len(groups) * per_w * M_strat)
            for g_i, g in enumerate(groups):
                cond_gpu = (g["cond"][0].to(dev), g["cond"][1].to(dev))
                delta = g["guide"].to(dev) * float(cfg["gain"])
                order = list(range(K))
                random.Random(g["pidx"] + rnd * 997).shuffle(order)
                j_slice = order[w_idx * per_w : (w_idx + 1) * per_w]
                for j in j_slice:
                    traj = g["paths"][j]
                    rng_t = random.Random(int(cfg["seed"]) + rnd * 100000 + g["pidx"] * 16 + j * 4 + w_idx)
                    picks = stratified_focused_indices(list(range(len(traj))), M_strat, rng_t)
                    for tid in picks:
                        x_cpu, s, dt, old_cpu = traj[tid]
                        v = p.predict_batch(x_cpu.to(dev, dtype=torch.float32), s, cond_gpu, cfg["cfg"]).float()
                        loss, masked, energy = objective(
                            v, old_cpu.to(v), s, dt, delta, float(cfg["reference_noise"]), float(cfg["kl"])
                        )
                        (loss / float(local_count)).backward()
                        totals[0] += loss.detach().double()
                        totals[1] += masked.double()
                        totals[2] += energy.double()
                        totals[3] += 1.0
                    traj.clear()

            dist.all_reduce(totals)
            for v in params.values():
                if v.grad is None:
                    v.grad = torch.zeros_like(v)
                dist.all_reduce(v.grad)
                v.grad.div_(float(world))

            grad_norm = float(torch.nn.utils.clip_grad_norm_(params.values(), float(cfg["clip"]), error_if_nonfinite=True).item())
            opt.step()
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
                grad_norm=grad_norm,
                lora_delta_norm=round(d_norm, 4),
                train_v3=round(float(np.mean(v3_means)), 5),
                train_open3=round(float(np.mean(o3_means)), 5),
                v3_o3_corr=round(float(np.mean(corrs)), 4),
                col_sec=round(col_sec, 1) if w_idx == 0 else 0.0,
                upd_sec=round(upd_sec, 1),
            )
            if rank == 0:
                with Path("logs/metrics.jsonl").open("a") as f:
                    f.write(json.dumps(metrics) + "\n")
                print(f"[artv3 step {updates:03d}/{end_updates}] {json.dumps(metrics)}", flush=True)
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
                            optimizer=opt.state_dict(),
                        ),
                        tmp,
                    )
                    tmp.replace(ck_path)
                dist.barrier()
                _, ev_sum = eval_fixed_dev32(
                    p, open3, v3_scorer, cfg, dev_items, my_dev_indices, dev_cache, updates, rank, world, base_scores=base_rows
                )
                stop_flag = torch.tensor([0], device=dev)
                if rank == 0 and ev_sum is not None:
                    comb_sigma = 0.5 * ev_sum["gain_sigma_open3"] + 0.5 * ev_sum["gain_sigma_v3"]
                    if sl is not None:
                        sl.log({
                            "eval/open3": ev_sum["open3"], "eval/v3": ev_sum["v3"],
                            "eval/delta_open3": ev_sum["delta_open3"], "eval/delta_v3": ev_sum["delta_v3"],
                            "eval/wins_open3": ev_sum["wins_open3"], "eval/wins_v3": ev_sum["wins_v3"],
                            "eval/z_open3": ev_sum["z_open3"], "eval/z_v3": ev_sum["z_v3"],
                            "eval/gain_sigma_open3": ev_sum["gain_sigma_open3"],
                            "eval/gain_sigma_v3": ev_sum["gain_sigma_v3"],
                            "eval/combined_sigma": comb_sigma,
                        }, step=updates)
                    if comb_sigma > best_combined_sigma:
                        best_combined_sigma = comb_sigma
                    if comb_sigma < best_combined_sigma - float(cfg.get("auto_stop_sigma_drop", 0.25)):
                        Path("AUTO_STOPPED").write_text(json.dumps(dict(step=updates, eval=ev_sum, best=best_combined_sigma)) + "\n")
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
