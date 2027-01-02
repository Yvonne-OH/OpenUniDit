# R-OPSD Dual-Branch Fast Training (5B Dense DiT + Qwen3.5-9B, Open3 Reward)

This directory contains the production-validated **R-OPSD / R-OPSD+ Dual-Branch** RL post-training implementation for 5B Dense DiT (`EMA48000`) with Open3 reward (`PickScore/26 + CLIPScore + HPSv2.1`).

## Key Findings (Causal Ablation on 5B Giga DiT + Wan 48ch VAE)

1. **Why Dual-Branch (`M_tgt=2`, `pos + neg`) is Essential**:
   - Open3 reward gradient has strong local curvature (`cos(g0, g_mid) = 0.005` within `0.05 * ||y0||`), so `M_tgt=2` yields **2.8x higher true target Open3 gain** than `M_tgt=1` (`+0.146` vs `+0.052`).
   - Paired frozen-base reconstruction `Phi(y +/- d) - Phi(y)` carries an even-order curvature bias `b_even` (same sign for `+d` and `-d`, manifesting as background blotches). Dual-branch loss (`pos + neg`) cancels `b_even` exactly; single-branch feeds `b_even` into gradients and causes rapid regression (`fast30` / `fast30_v2`).
2. **Engineering Speedups (4.4x throughput, zero math distortion)**:
   - Truncated ODE rollout stopped at query anchor `sigma_q = 1/3` (25/28 steps, no endpoint decode/scoring, neutral `w=0.5`).
   - CPU-cached pre-encoded text embeddings (Qwen3.5-9B offloaded after init).
   - `32 prompts x K=4 = 128 traj/step` -> **~153s/step** on 8x H800 80GB (`~51.6 GiB/GPU`), with built-in distributed 32-prompt (64-image) Open3 evaluation (~58s) and auto-early-stop guard.
3. **Optional R-OPSD+ Band Limit (`band_limit: true`)**:
   - Applies the paper's 2D FFT spatial band limit (`max(|fx|, |fy|) < 7/16`) symmetrically to both `dR+` and `dR-` after paired reconstruction to prevent high-frequency lattice artifacts at larger learning rates / longer horizons.

## Verified Progression on Fixed 32-Prompt (64-Image) Dev Set (`EMA48000`)

| Step | Open3 | Delta vs Base | Gain (sigma) | W / L (Win%) | Paired z | Pick/26 Delta | HPSv2.1 Delta | CLIP Delta | Mean Pixel MAE |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 (Base) | 1.41207 | +0.00000 | +0.000s | — | — | +0.00000 | +0.00000 | +0.00000 | 0.00 |
| 20 | 1.42203 | +0.00996 | +0.094s | 51 / 13 (79.7%) | +4.77 | +0.00480 | +0.00442 | +0.00074 | 2.74 |
| 30 | 1.43389 | +0.02181 | +0.206s | 51 / 11 (82.3%) | +5.61 | +0.01121 | +0.01053 | +0.00007 | 5.70 |
| 40 | 1.44900 | +0.03693 | +0.349s | 57 / 7 (89.1%) | +6.45 | +0.01926 | +0.01710 | +0.00057 | 7.94 |
| 50 | 1.46149 | +0.04942 | +0.467s | 58 / 5 (92.1%) | +6.42 | +0.02474 | +0.02282 | +0.00186 | 9.81 |
| 60 | 1.47296 | +0.06089 | +0.576s | 57 / 7 (89.1%) | +6.86 | +0.03128 | +0.02767 | +0.00194 | 11.62 |

## Usage

```bash
bash run.sh 160
```
