"""1-GPU causal ablation comparing pickapic vs fast30_v2 on the exact same anchor & noise."""
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from algo import band_limit, norm, objective_v2, target_v2, unit
from core import schedule
from policy import GigaV2, LoRALinear
from reward import Open3, pixels


def cos_vec(a, b):
    return float(F.cosine_similarity(a.flatten(), b.flatten(), dim=0).item())


def set_lora_scale(model, val):
    for m in model.modules():
        if isinstance(m, LoRALinear):
            m.scale = val if val is not None else (m.alpha / m.rank)


def main():
    dev = torch.device("cuda:0")
    cfg = yaml.safe_load(Path("config.yaml").read_text())
    p = GigaV2(yaml.safe_load(Path("base.yaml").read_text()), cfg, cfg["weights"], dev)
    row = json.loads(Path("extend/cache/00000.json").read_bytes())
    cond = p.encode(row["effective_prompt"])
    p.text.cpu()
    torch.cuda.empty_cache()

    r = Open3(dev)
    r.condition(row["prompt"])
    grid = schedule(cfg["steps"], cfg["shift"])
    q = min(range(len(grid) - 1), key=lambda i: abs(grid[i] - 0.30))
    sigma_q = float(grid[q])

    # 1. Exact rollout at base weights (also keep full 28-step endpoint!)
    p.model.eval()
    g = torch.Generator(device=dev).manual_seed(861223)
    with torch.no_grad():
        x = torch.randn(p.shape, device=dev, generator=g)
        x_init = x.clone()
        for i, (s, nxt) in enumerate(zip(grid, grid[1:])):
            v = p.predict_batch(x, s, cond, 3.0)
            if i == q:
                z_q = x.clone()
                y_0 = (x - s * v).clone()
            x = x + (nxt - s) * v
        r_base_end = float(r(pixels(p, x)).sum().item())
        r_y0 = float(r(pixels(p, y_0)).sum().item())
    print(f"Base: sigma_q={sigma_q:.4f}, r(y0)={r_y0:.5f}, r(end)={r_base_end:.5f}", flush=True)

    # 2. Check packed_dit batching equivalence at CFG=1.0
    eps_test = torch.randn(y_0.shape, device=dev, generator=torch.Generator(device=dev).manual_seed(111))
    d_test = 0.1 * norm(y_0) * unit(torch.randn(y_0.shape, device=dev, generator=torch.Generator(device=dev).manual_seed(222)))
    with torch.no_grad():
        z1 = (1 - 0.27) * y_0 + 0.27 * eps_test
        z2 = (1 - 0.27) * (y_0 + d_test) + 0.27 * eps_test
        set_lora_scale(p.model, 0.0)
        o1 = p.predict_batch(z1, 0.27, cond, 1.0)
        o2 = p.predict_batch(z2, 0.27, cond, 1.0)
        ob = p.predict_batch(torch.cat((z1, z2), dim=0), 0.27, cond, 1.0)
        ob1, ob2 = ob.chunk(2, dim=0)
        print(f"Batching check (CFG=1.0): max_err_1={(o1-ob1).abs().max().item():.2e}, max_err_2={(o2-ob2).abs().max().item():.2e}", flush=True)
        set_lora_scale(p.model, None)

    # 3. Build targets under every variant using identical shared noise draws
    score_fn = lambda u: r(pixels(p, u))
    z_req = y_0.detach().float().requires_grad_(True)
    (g0,) = torch.autograd.grad(score_fn(z_req).sum(), z_req)
    d_raw = 0.10 * norm(y_0) * unit(g0)

    # Draw 2 shared epsilons
    gen_r = torch.Generator(device=dev).manual_seed(999)
    eps_list = [torch.randn(y_0.shape, device=dev, generator=gen_r) for _ in range(2)]

    def recon(d_vec, guidance):
        acc = torch.zeros_like(y_0)
        set_lora_scale(p.model, 0.0)
        with torch.no_grad():
            for ep in eps_list:
                def phi(v):
                    zn = (1.0 - 0.27) * v + 0.27 * ep
                    return zn - 0.27 * p.predict_batch(zn, 0.27, cond, guidance).float()
                acc.add_(phi(y_0 + d_vec) - phi(y_0))
        set_lora_scale(p.model, None)
        jd = acc / 2.0
        return norm(d_vec) * unit(jd), float((norm(jd) / norm(d_vec)).item()), cos_vec(jd, d_vec)

    # M_tgt=2 displacements (exact pickapic/algo.py)
    rad = 0.10 * norm(y_0)
    u0 = unit(g0)
    m_pos = y_0 + 0.5 * rad * u0
    z_mp = m_pos.detach().requires_grad_(True)
    (g_mp,) = torch.autograd.grad(score_fn(z_mp).sum(), z_mp)
    d_m2_pos = m_pos + 0.5 * rad * unit(g_mp) - y_0

    m_neg = y_0 - 0.5 * rad * u0
    z_mn = m_neg.detach().requires_grad_(True)
    (g_mn,) = torch.autograd.grad(score_fn(z_mn).sum(), z_mn)
    d_m2_neg = m_neg - 0.5 * rad * unit(g_mn) - y_0

    print(f"Raw target cos: cos(g0, g_mp)={cos_vec(g0, g_mp):.4f}, cos(g0, g_mn)={cos_vec(g0, g_mn):.4f}, cos(d_m2_pos, d_m2_neg)={cos_vec(d_m2_pos, d_m2_neg):.4f}", flush=True)

    d_cfg3_pos, kr3p, c3p = recon(d_m2_pos, 3.0)
    d_cfg3_neg, kr3n, c3n = recon(d_m2_neg, 3.0)
    d_m1_cfg3, kr13, c13 = recon(d_raw, 3.0)
    d_m1_cfg1, kr11, c11 = recon(d_raw, 1.0)
    d_m1_cfg1_bl = norm(d_raw) * unit(band_limit(d_m1_cfg1, 7.0 / 16.0))
    d_m1_cfg3_bl = norm(d_raw) * unit(band_limit(d_m1_cfg3, 7.0 / 16.0))

    print(f"Recon stats: M2-CFG3(+) kept={kr3p:.3f} cos={c3p:.3f} | M2-CFG3(-) kept={kr3n:.3f} cos={c3n:.3f} | cos(+, -)={cos_vec(d_cfg3_pos, d_cfg3_neg):.3f}", flush=True)
    print(f"Recon stats: M1-CFG3    kept={kr13:.3f} cos={c13:.3f} | M1-CFG1    kept={kr11:.3f} cos={c11:.3f} | cos(CFG3, CFG1)={cos_vec(d_m1_cfg3, d_m1_cfg1):.4f}", flush=True)

    # Check actual Open3 reward of y_0 + each target displacement!
    with torch.no_grad():
        for name, dv in [
            ("raw d (no recon)", d_raw),
            ("M2-CFG3 pos", d_cfg3_pos),
            ("M2-CFG3 -neg", -d_cfg3_neg),
            ("M1-CFG3", d_m1_cfg3),
            ("M1-CFG3+BL", d_m1_cfg3_bl),
            ("M1-CFG1", d_m1_cfg1),
            ("M1-CFG1+BL (fast30_v2)", d_m1_cfg1_bl),
        ]:
            sc = r(pixels(p, y_0 + dv))[0].tolist()
            print(f"  Target {name:24s}: r(y0+d)={sum(sc):.5f} (delta={sum(sc)-r_y0:+.5f}) | cos(d_raw)={cos_vec(dv, d_raw):+.4f} | parts={[round(v,4) for v in sc]}", flush=True)

    # 4. Compute exact LoRA gradients for each variant and compare cosine + actual 1-step full-28-step ODE reward change!
    def get_grad_single(y_plus):
        p.model.train()
        p.model.zero_grad(set_to_none=True)
        pred = z_q - sigma_q * p.predict_batch(z_q, sigma_q, cond, 3.0)
        loss = objective_v2(pred, y_0, y_plus, beta=0.5, adv_clip_max=5.0)
        loss.backward()
        return torch.cat([v.grad.detach().float().flatten() for v in p.trainable.values() if v.grad is not None])

    def get_grad_pickapic_dual(y_pos_t, y_neg_t):
        p.model.train()
        p.model.zero_grad(set_to_none=True)
        pred = z_q - sigma_q * p.predict_batch(z_q, sigma_q, cond, 3.0)
        v = 0.1 * (pred - y_0)
        def br(e):
            a = e.flatten(1)
            return a.square().mean(1) / a.detach().abs().mean(1).clamp_min(1e-5)
        loss = 5.0 * (0.5 * br(y_0 + v - y_pos_t) + 0.5 * br(y_0 - v - y_neg_t)).mean()
        loss.backward()
        return torch.cat([v.grad.detach().float().flatten() for v in p.trainable.values() if v.grad is not None])

    grads = {
        "pickapic_dual_CFG3": get_grad_pickapic_dual(y_0 + d_cfg3_pos, y_0 + d_cfg3_neg),
        "M1_CFG3": get_grad_single(y_0 + d_m1_cfg3),
        "M1_CFG3_BL": get_grad_single(y_0 + d_m1_cfg3_bl),
        "M1_CFG1": get_grad_single(y_0 + d_m1_cfg1),
        "M1_CFG1_BL": get_grad_single(y_0 + d_m1_cfg1_bl),
        "M1_RAW": get_grad_single(y_0 + d_raw),
    }
    print("\n=== GRADIENT COSINE vs pickapic_dual_CFG3 ===", flush=True)
    ref_g = grads["pickapic_dual_CFG3"]
    for k, gv in grads.items():
        print(f"  {k:22s}: cos_vs_ref={cos_vec(gv, ref_g):+.4f} | cos_vs_M1_RAW={cos_vec(gv, grads['M1_RAW']):+.4f} | norm={gv.norm().item():.5f}", flush=True)

    # 5. Now take 1 sign-descent (Adam step 1!) of size lr=1e-4 on lora_B along each gradient and roll out FULL 28 steps!
    print("\n=== ACTUAL 1-STEP (Adam sign step lr=1e-4) FULL 28-STEP ODE REWARD CHANGE ===", flush=True)
    saved_B = {k: v.data.clone() for k, v in p.trainable.items() if k.endswith(".lora_B")}
    # Note: at step 1, lora_B == 0 so only lora_B has nonzero grad; Adam step 1 is -lr * sign(grad)!
    for name, y_tgt_info in [
        ("pickapic_dual_CFG3", ("dual", y_0 + d_cfg3_pos, y_0 + d_cfg3_neg)),
        ("M1_CFG3", ("single", y_0 + d_m1_cfg3)),
        ("M1_CFG3_BL", ("single", y_0 + d_m1_cfg3_bl)),
        ("M1_CFG1", ("single", y_0 + d_m1_cfg1)),
        ("M1_CFG1_BL", ("single", y_0 + d_m1_cfg1_bl)),
        ("M1_RAW", ("single", y_0 + d_raw)),
    ]:
        for k, v in p.trainable.items():
            if k.endswith(".lora_B"):
                v.data.copy_(saved_B[k])
        p.model.train()
        p.model.zero_grad(set_to_none=True)
        pred = z_q - sigma_q * p.predict_batch(z_q, sigma_q, cond, 3.0)
        if y_tgt_info[0] == "dual":
            v = 0.1 * (pred - y_0)
            def br(e):
                a = e.flatten(1)
                return a.square().mean(1) / a.detach().abs().mean(1).clamp_min(1e-5)
            loss = 5.0 * (0.5 * br(y_0 + v - y_tgt_info[1]) + 0.5 * br(y_0 - v - y_tgt_info[2])).mean()
        else:
            loss = objective_v2(pred, y_0, y_tgt_info[1], beta=0.5, adv_clip_max=5.0)
        loss.backward()
        with torch.no_grad():
            for k, v in p.trainable.items():
                if k.endswith(".lora_B") and v.grad is not None:
                    v.data.add_(-1e-4 * v.grad.sign())
        p.model.eval()
        with torch.no_grad():
            x_cur = x_init.clone()
            for i, (s, nxt) in enumerate(zip(grid, grid[1:])):
                vv = p.predict_batch(x_cur, s, cond, 3.0)
                if i == q:
                    y_new = x_cur - s * vv
                x_cur = x_cur + (nxt - s) * vv
            r_new_y = float(r(pixels(p, y_new)).sum().item())
            r_new_end = float(r(pixels(p, x_cur)).sum().item())
        print(f"  {name:22s}: d_r(y0)={r_new_y-r_y0:+.5f} | d_r(end_28step)={r_new_end-r_base_end:+.5f} | end={r_new_end:.5f}", flush=True)


if __name__ == "__main__":
    main()
