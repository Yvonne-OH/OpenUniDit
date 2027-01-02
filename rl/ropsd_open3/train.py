"""Fast Dual-Branch R-OPSD / R-OPSD+ Trainer (5B Dense DiT + Qwen3.5-9B, Open3 Reward).

Key design:
- Dual-branch M_tgt=2 + CFG=3 frozen-base paired reconstruction + beta=0.1 + old_decay EMA
- Optional R-OPSD+ 2D FFT spatial band limit (max(|fx|, |fy|) < 7/16) on both dR+ and dR-
- Truncated ODE rollout at query sigma_q (~0.333, 25/28 steps, neutral w=0.5)
- CPU-cached pre-encoded text embeddings (Qwen3.5-9B offloaded after init)
- Built-in distributed fixed-32-prompt (64 images) paired Open3 eval + auto-early-stop guard
"""
import contextlib
import datetime
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import yaml

from algo import objective, targets
from core import schedule
from policy import GigaV2, LoRALinear
from reward import Open3, pixels


def check_stop():
    for f in ("STOP", "../STOP", "../../STOP_FP8"):
        if Path(f).exists():
            raise RuntimeError(f"operator stop: {f}")


def digest(values):
    h = hashlib.sha256()
    for v in values:
        h.update(v.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def lora_delta_norm(params, scale: float) -> float:
    sq = 0.0
    with torch.no_grad():
        for k, a in params.items():
            if k.endswith(".lora_A"):
                b = params[k.replace(".lora_A", ".lora_B")]
                ba = torch.matmul(b.float(), a.float()) * scale
                sq += float(ba.square().sum().item())
    return math.sqrt(sq)


@contextlib.contextmanager
def frozen_sft(p):
    mods = [m for m in p.model.modules() if isinstance(m, LoRALinear)]
    assert len(mods) == 144
    scales = [m.scale for m in mods]
    try:
        for m in mods:
            m.scale = 0.0
        yield
    finally:
        for m, s in zip(mods, scales):
            m.scale = s


@contextlib.contextmanager
def use_weights(params, other):
    saved = {k: v.data for k, v in params.items()}
    try:
        for k, v in params.items():
            v.data = other[k]
        yield
    finally:
        for k, v in params.items():
            v.data = saved[k]


@torch.no_grad()
def rollout_prefix(p, cond, cfg, g, k):
    """Truncated ODE rollout stopped at query index q (closest to sigma=0.30)."""
    grid = schedule(cfg["steps"], cfg["shift"])
    q = min(range(len(grid) - 1), key=lambda i: abs(grid[i] - 0.30))
    x = torch.randn((k, *p.shape[1:]), device=p.device, generator=g)
    for i in range(q + 1):
        check_stop()
        s = grid[i]
        v = p.predict_batch(x, s, cond, cfg["cfg"])
        if i == q:
            return x, x - s * v, float(s)
        x = x + (grid[i + 1] - s) * v
    raise RuntimeError("unreachable")


def load_train_prompts():
    plans = json.loads(Path("extend/plans320.json").read_text())
    rows, seen = [], set()
    for plan in plans:
        for idx in plan["indices"]:
            assert idx not in seen
            seen.add(idx)
            raw = Path(f"extend/cache/{idx:05d}.json").read_bytes()
            assert hashlib.sha256(raw).hexdigest() == plan["files"][str(idx)]
            d = json.loads(raw)
            rows.append(dict(index=idx, prompt=d["prompt"], effective_prompt=d["effective_prompt"]))
    assert len(rows) == 320
    return rows


def load_dev_prompts():
    dev_dir = Path("../../dev").resolve()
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


@torch.no_grad()
def eval_fixed_dev32(p, r, cfg, dev_items, my_dev_indices, dev_cache, step, rank, world, base_scores=None):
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
        r.condition(item["prompt"])
        tensors = torch.stack([
            torch.from_numpy(np.array(im.convert("RGB"))).permute(2, 0, 1).float() / 255.0
            for im in imgs
        ]).to(p.device)
        vals = r(tensors)
        assert vals.shape == (len(seeds), 3) and vals.isfinite().all()
        for j, (s, im) in enumerate(zip(seeds, imgs)):
            im.save(out_dir / f"{item['id']}-{s}.png")
            sc = vals[j].tolist()
            local_rows.append(dict(
                id=item["id"], seed=int(s), step=int(step),
                pick_div26=float(sc[0]), clip=float(sc[1]), hps21=float(sc[2]), reward=float(sum(sc)),
            ))

    gathered = [None] * world
    dist.all_gather_object(gathered, local_rows)
    dist.barrier()
    all_rows = sorted([x for part in gathered for x in part], key=lambda d: (d["id"], d["seed"]))
    assert len(all_rows) == 64

    summary = None
    if rank == 0:
        (out_dir / "scores.json").write_text(json.dumps(all_rows, indent=2) + "\n")
        arr = np.array([[d["pick_div26"], d["clip"], d["hps21"], d["reward"]] for d in all_rows])
        summary = dict(
            step=int(step), seconds=round(time.time() - t0, 2),
            open3=float(arr[:, 3].mean()), pick_div26=float(arr[:, 0].mean()),
            clip=float(arr[:, 1].mean()), hps21=float(arr[:, 2].mean()), base_std=float(arr[:, 3].std()),
        )
        if base_scores is not None:
            b_arr = np.array([[d["pick_div26"], d["clip"], d["hps21"], d["reward"]] for d in base_scores])
            diff = arr - b_arr
            pdiff = diff[:, 3].reshape(32, 2).mean(1)
            se = float(pdiff.std(ddof=1) / math.sqrt(32))
            z = float(pdiff.mean() / se) if se > 0 else 0.0
            b_std = float(b_arr[:, 3].std())
            summary.update(
                delta=float(diff[:, 3].mean()),
                delta_pick_div26=float(diff[:, 0].mean()),
                delta_clip=float(diff[:, 1].mean()),
                delta_hps21=float(diff[:, 2].mean()),
                wins=int((diff[:, 3] > 0).sum()),
                losses=int((diff[:, 3] < 0).sum()),
                ties=int((diff[:, 3] == 0).sum()),
                z=z,
                gain_sigma=float(diff[:, 3].mean() / b_std) if b_std > 0 else 0.0,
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
    if rank == 0 and Path("expected.sha256").exists():
        subprocess.run(["sha256sum", "--quiet", "-c", "expected.sha256"], check=True)
    dist.barrier()

    end_step = int(sys.argv[1]) if len(sys.argv) > 1 else int(cfg["end_step"])
    eval_every = int(cfg["eval_every"])
    prompts_per_rank = int(cfg["prompts_per_step"]) // world
    K = int(cfg["k_per_prompt"])
    ema_decay = float(cfg["ema_decay"])
    band_limit = bool(cfg.get("band_limit", False))
    band_cutoff = float(cfg.get("band_cutoff", 7.0 / 16.0))
    auto_stop_drop = float(cfg.get("auto_stop_drop", 0.015))
    lora_scale = float(cfg["lora"]["alpha"]) / float(cfg["lora"]["rank"])
    assert prompts_per_rank == 4 and K == 4  # 32 prompts x 4 = 128 traj/step (16 traj/GPU)

    p = GigaV2(yaml.safe_load(Path("base.yaml").read_text()), cfg, cfg["weights"], dev)
    params = p.trainable
    assert len(params) == 288

    opt = torch.optim.AdamW(params.values(), lr=float(cfg["lr"]), betas=(0.9, 0.999), weight_decay=1e-4, eps=1e-8)

    resume_from = cfg.get("resume_from")
    if resume_from:
        resume_path = Path(resume_from)
        ck = torch.load(resume_path, map_location="cpu", weights_only=True)
        start_step = int(ck["updates"])
        if "expect_start_step" in cfg:
            assert start_step == int(cfg["expect_start_step"]), f"expected {cfg['expect_start_step']}, got {start_step}"
        assert ck["lora"].keys() == params.keys() == ck["ema"].keys()
        for k, v in params.items():
            v.data.copy_(ck["lora"][k])
        old_policy = {k: v.to(dev).clone() for k, v in ck["ema"].items()}
        if not bool(cfg.get("reset_optimizer", False)):
            opt.load_state_dict(ck["optimizer"])
        for pg in opt.param_groups:
            pg["lr"] = float(cfg["lr"])
        del ck
    else:
        start_step = 0
        old_policy = {k: v.detach().clone() for k, v in params.items()}

    spec = dict(
        algo="R-OPSD+ Dual-Branch Fast (band_limit)" if band_limit else "R-OPSD Dual-Branch Fast",
        resumed_from=str(resume_from) if resume_from else None,
        start_step=start_step,
        end_step=end_step,
        parent=info["step"], base_sha=info["sha"],
        lora_rank=cfg["lora"]["rank"], lora_alpha=cfg["lora"]["alpha"],
        lr=cfg["lr"], beta=0.1, rho=0.10, sigma_p=0.27, probes=2,
        band_limit=band_limit, band_cutoff=band_cutoff,
        ema_decay=ema_decay, prompts_per_step=cfg["prompts_per_step"],
        k_per_prompt=K, trajectories_per_step=cfg["prompts_per_step"] * K,
        seed=cfg["seed"], host=os.uname().nodename,
    )

    train_rows = load_train_prompts()
    dev_items = load_dev_prompts()
    my_train_indices, train_cache, my_dev_indices, dev_cache = preencode_all(p, train_rows, dev_items, rank, world)

    r = Open3(dev)
    dist.barrier()

    base_scores_path = Path(cfg.get("base_scores_path", "../fast30_v2/eval/step000/scores.json"))
    base_scores = json.loads(base_scores_path.read_text())
    assert len(base_scores) == 64

    sl = None
    if rank == 0 and cfg["swanlab"]["enabled"]:
        import swanlab
        sl_cfg = cfg["swanlab"]
        os.environ["SWANLAB_API_KEY"] = yaml.safe_load(Path(sl_cfg["config_source"]).read_text())["logging"]["swanlab"]["api_key"]
        settings = swanlab.Settings(
            terminal={"proxy_type": "none"},
            probe={k: False for k in ("hardware", "runtime", "requirements", "conda", "git", "swanlab", "monitor")},
        )
        exp_name = sl_cfg.get("experiment_name", "EMA48000-PickaPic-PE-Open3-DualFast")
        run = swanlab.init(
            project=sl_cfg["project"],
            experiment_name=exp_name,
            mode="online",
            settings=settings,
            logdir=str(Path("logs/swanlog").absolute()),
            config=spec,
        )
        Path("run.id").write_text(run.id)
        sl = swanlab
    dist.barrier()

    # Verify starting checkpoint score on exact fixed 32 prompts x 2 seeds
    _, s0_sum = eval_fixed_dev32(
        p, r, cfg, dev_items, my_dev_indices, dev_cache, start_step, rank, world, base_scores=base_scores
    )
    best_delta = float(s0_sum["delta"]) if (rank == 0 and s0_sum is not None) else 0.0
    if rank == 0 and sl is not None and s0_sum is not None:
        sl.log({
            "eval/open3": s0_sum["open3"], "eval/pick_div26": s0_sum["pick_div26"],
            "eval/clip": s0_sum["clip"], "eval/hps21": s0_sum["hps21"],
            "eval/delta": s0_sum["delta"], "eval/wins": s0_sum["wins"],
            "eval/z": s0_sum["z"], "eval/gain_sigma": s0_sum["gain_sigma"],
        }, step=start_step)
    dist.barrier()

    def synced_hash():
        hs = [None] * world
        dist.all_gather_object(hs, digest(params.values()))
        assert len(set(hs)) == 1
        return hs[0]

    prev_hash = synced_hash()
    w_neutral = torch.tensor([0.5], device=dev)

    for step in range(start_step + 1, end_step + 1):
        check_stop()
        t_step = time.time()
        epoch = (step - 1) // 10
        chunk = (step - 1) % 10
        rng = np.random.default_rng(cfg["seed"] + 7919 * epoch + 131 * rank)
        perm = rng.permutation(len(my_train_indices))
        step_prompt_indices = [my_train_indices[int(i)] for i in perm[chunk * prompts_per_rank : (chunk + 1) * prompts_per_rank]]
        assert len(step_prompt_indices) == prompts_per_rank

        # Phase 1: Truncated rollout under EMA old_policy
        t_roll = time.time()
        rollout_items = []
        p.model.eval()
        with use_weights(params, old_policy):
            for slot_i, pidx in enumerate(step_prompt_indices):
                cond = (train_cache[pidx][0].to(dev), train_cache[pidx][1].to(dev))
                g = torch.Generator(device=dev).manual_seed(cfg["seed"] + 100000 * step + 1000 * rank + slot_i)
                zs, ys = [], []
                for _ in range(K // 2):
                    zq, y0, sigma_q = rollout_prefix(p, cond, cfg, g, 2)
                    zs.append(zq)
                    ys.append(y0)
                rollout_items.append(dict(
                    pidx=pidx, cond=cond,
                    z_q=torch.cat(zs, dim=0), y_0=torch.cat(ys, dim=0),
                    sigma_q=sigma_q, g=g,
                ))
        roll_sec = time.time() - t_roll

        # Phase 2: Dual-branch M_tgt=2 targets + CFG=3.0 frozen-base paired reconstruction (+ optional R-OPSD+ band limit)
        t_tgt = time.time()
        with frozen_sft(p):
            for item in rollout_items:
                r.condition(train_rows[item["pidx"]]["prompt"])
                cond = item["cond"]
                pos_list, neg_list = [], []
                for a in item["y_0"].split(1):
                    check_stop()
                    pos, neg = targets(
                        a,
                        lambda u: r(pixels(p, u)),
                        lambda zn, sig: p.predict_batch(zn, sig, cond, cfg["cfg"]),
                        0.27,
                        item["g"],
                        band_limit=band_limit,
                        cutoff=band_cutoff,
                    )
                    pos_list.append(pos)
                    neg_list.append(neg)
                item["pos"] = torch.cat(pos_list, dim=0)
                item["neg"] = torch.cat(neg_list, dim=0)
        tgt_sec = time.time() - t_tgt

        # Phase 3: Dual-branch student update (beta=0.1, clip=5.0, w=0.5)
        t_upd = time.time()
        p.model.train()
        opt.zero_grad(set_to_none=True)
        losses = []
        total_local = prompts_per_rank * K
        for item in rollout_items:
            cond = item["cond"]
            s = item["sigma_q"]
            for j in range(K):
                check_stop()
                slc = slice(j, j + 1)
                z_j = item["z_q"][slc]
                pred = z_j - s * p.predict_batch(z_j, s, cond, cfg["cfg"])
                loss = objective(pred, item["y_0"][slc], item["pos"][slc], item["neg"][slc], w_neutral)
                if not torch.isfinite(loss):
                    raise FloatingPointError("nonfinite loss")
                (loss / float(total_local)).backward()
                losses.append(loss.detach())

        for v in params.values():
            assert v.grad is not None
            dist.all_reduce(v.grad)
            v.grad.div_(float(world))

        grad_norm = float(torch.nn.utils.clip_grad_norm_(params.values(), float(cfg["clip"]), error_if_nonfinite=True).item())
        opt.step()

        with torch.no_grad():
            for k, v in params.items():
                old_policy[k].lerp_(v.detach(), 1.0 - ema_decay)

        upd_sec = time.time() - t_upd
        cur_hash = synced_hash()
        assert cur_hash != prev_hash
        prev_hash = cur_hash
        d_norm = lora_delta_norm(params, lora_scale) if rank == 0 else 0.0

        loss_t = torch.stack(losses).mean().double()
        dist.all_reduce(loss_t)
        loss_val = float((loss_t / float(world)).item())
        step_sec = time.time() - t_step
        metrics = dict(
            step=step,
            loss=loss_val,
            grad_norm=grad_norm,
            lora_delta_norm=round(d_norm, 4),
            roll_sec=round(roll_sec, 1),
            tgt_sec=round(tgt_sec, 1),
            upd_sec=round(upd_sec, 1),
            seconds=round(step_sec, 1),
        )
        if rank == 0:
            with Path("logs/metrics.jsonl").open("a") as f:
                f.write(json.dumps(metrics) + "\n")
            print(f"[step {step:03d}/{end_step}] {json.dumps(metrics)}", flush=True)
            if sl is not None:
                sl.log({f"train/{k}": v for k, v in metrics.items() if k != "step"}, step=step)

        if step % eval_every == 0 or step == end_step:
            if rank == 0:
                ck_path = Path(f"checkpoints/step-{step:04d}.pt")
                tmp_path = ck_path.with_suffix(".tmp")
                torch.save(
                    dict(
                        updates=step, spec=spec, metrics=metrics,
                        lora={k: v.detach().cpu() for k, v in params.items()},
                        ema={k: v.detach().cpu() for k, v in old_policy.items()},
                        optimizer=opt.state_dict(),
                    ),
                    tmp_path,
                )
                tmp_path.replace(ck_path)
            dist.barrier()
            _, ev_sum = eval_fixed_dev32(
                p, r, cfg, dev_items, my_dev_indices, dev_cache, step, rank, world, base_scores=base_scores
            )
            stop_flag = torch.tensor([0], device=dev)
            if rank == 0 and ev_sum is not None:
                if sl is not None:
                    sl.log({
                        "eval/open3": ev_sum["open3"], "eval/pick_div26": ev_sum["pick_div26"],
                        "eval/clip": ev_sum["clip"], "eval/hps21": ev_sum["hps21"],
                        "eval/delta": ev_sum["delta"], "eval/wins": ev_sum["wins"],
                        "eval/z": ev_sum["z"], "eval/gain_sigma": ev_sum["gain_sigma"],
                    }, step=step)
                if ev_sum["delta"] > best_delta:
                    best_delta = ev_sum["delta"]
                if ev_sum["delta"] < best_delta - auto_stop_drop:
                    print(f"[auto-stop] step={step} delta={ev_sum['delta']:+.5f} best={best_delta:+.5f}", flush=True)
                    Path("AUTO_STOPPED").write_text(json.dumps(dict(step=step, eval=ev_sum, best_delta=best_delta)) + "\n")
                    stop_flag[0] = 1
            dist.broadcast(stop_flag, src=0)
            dist.barrier()
            if int(stop_flag[0].item()) == 1:
                break

    if rank == 0:
        Path("COMPLETE").write_text(json.dumps(dict(finished_at=time.strftime("%F %T"))) + "\n")
        if sl is not None:
            sl.finish()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
