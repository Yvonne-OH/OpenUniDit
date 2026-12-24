"""DiT-only paired forward/backward benchmark on an explicitly reserved device."""
import argparse
import json
import os
from pathlib import Path
import statistics
import sys
import time

import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "thirdparty"))

from models import giga_transformer as giga
from models.model_factory import build_diffusion_model


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", required=True, help="cpu or a reserved cuda:N")
    parser.add_argument("--case", choices=("square", "landscape", "mixed"), required=True)
    parser.add_argument("--small", action="store_true", help="Reduced width/depth; retain production image and text row counts")
    parser.add_argument("--zero2", choices=("dense", "packed"),
                        help="Use torchrun and time complete ZeRO-2/AdamW updates for one layout")
    parser.add_argument("--verify-update", action="store_true",
                        help="Compare every parameter gradient and one fresh FP32 AdamW step")
    parser.add_argument("--include-encoders", action="store_true",
                        help="Time tokenizer, frozen Qwen/Wan and DiT through backward on the same GPU")
    parser.add_argument("--weights", type=Path, help="Read an existing DiT safetensors checkpoint")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--rounds", type=int, default=10)
    args = parser.parse_args()
    if args.warmup < 1 or args.rounds < 2:
        parser.error("use at least one warm-up and two timed rounds")
    return args


class FrozenInputs:
    """Controlled replay from CPU pixels/captions through the training components."""
    def __init__(self, cfg, device, dtype):
        from diffusers import AutoencoderKLWan
        from models.text_encoding import build_text_encoder, build_tokenizer
        self.device, self.dtype = device, dtype
        self.tc = cfg["components"]["text_encoder"]
        self.tokenizer = build_tokenizer(self.tc)
        self.encoder = build_text_encoder(self.tc, dtype, device)
        vae_cfg = cfg["components"]["wan_vae"]
        self.vae = AutoencoderKLWan.from_pretrained(
            vae_cfg["pretrained_path"], subfolder=vae_cfg["subfolder"], torch_dtype=dtype,
            local_files_only=True).eval().requires_grad_(False).to(device)
        shape = (1, self.vae.config.z_dim, 1, 1, 1)
        self.mean = torch.tensor(self.vae.config.latents_mean, device=device).view(shape)
        self.inv_std = torch.tensor(self.vae.config.latents_std, device=device).view(shape).reciprocal()

    def tokens(self, prompts):
        from models.text_encoding import chat_format_prompts
        formatted = chat_format_prompts(self.tokenizer, prompts, self.tc.get("use_chat_template"),
                                        self.tc.get("enable_thinking", True))
        return self.tokenizer(formatted, return_tensors="pt", padding=True, truncation=True,
                              max_length=self.tc.get("max_length", 512))

    def replay(self, sizes, h, w, ref_hw, seed):
        empty = self.tokenizer.eos_token
        base = self.tokens(["scene"]).input_ids.shape[1]
        prompts = [empty if n == 0 else "scene" + " scene" * max(0, n-base) for n in sizes]
        generator = torch.Generator().manual_seed(seed)
        def pixels(height, width):
            return torch.rand(len(sizes), 3, 1, height*16, width*16, generator=generator).mul_(2).sub_(1)
        images = [pixels(h, w)] + [pixels(rh,rw) for rh,rw in ref_hw]
        actual = self.tokens(prompts).attention_mask.sum(1).tolist()
        return (prompts, images, seed), actual

    @torch.no_grad()
    def encode(self, payload):
        from models.text_encoding import encode_text
        prompts, images, seed = payload
        generator = torch.Generator(device=self.device).manual_seed(seed)
        batch = self.tokens(prompts).to(self.device)
        text = encode_text(self.encoder, batch, self.tc.get("layer"))
        target, *refs = [self.vae.encode(img.to(self.device, self.dtype)).latent_dist for img in images]
        latent = (target.sample(generator=generator) - self.mean) * self.inv_std
        refs = [((r.mode() - self.mean) * self.inv_std).to(self.dtype) for r in refs]
        sigma = torch.rand(len(prompts), generator=generator, device=self.device)
        sigma = 3 * sigma / (1 + 2 * sigma)
        noise = torch.randn(latent.shape, generator=generator, device=self.device)
        xt = torch.lerp(latent, noise, sigma.view(-1,1,1,1,1))
        return xt.to(self.dtype), sigma * 1000, text, refs, noise - latent, batch.attention_mask.bool()


@torch.no_grad()
def compare_adamw(model, dense_grads, training):
    """Use FP32 master weights one tensor at a time. AdamW is elementwise."""
    device = next(model.parameters()).device
    sums = torch.zeros(4, device=device, dtype=torch.float64)
    maxima = torch.zeros(2, device=device)
    settings = training["adam"]
    for name, param in model.named_parameters():
        reference = dense_grads.pop(name).to(device).float()
        candidate = param.grad.float()
        base = param.detach().float()
        next_weights = []
        for gradient in (reference, candidate):
            master = base.clone()
            master.grad = gradient
            optimizer = torch.optim.AdamW([master], lr=training["learning_rate"],
                                          betas=tuple(settings["betas"]), eps=settings["epsilon"],
                                          weight_decay=settings["weight_decay"], foreach=False)
            optimizer.step()
            next_weights.append(master)
        grad_diff = candidate-reference
        step_diff = next_weights[1]-next_weights[0]
        for j, value in enumerate((grad_diff, reference, step_diff, next_weights[0]-base)):
            sums[j] += value.square().sum(dtype=torch.float64)
        maxima = torch.maximum(maxima, torch.stack((grad_diff.abs().amax(), step_diff.abs().amax())))
    grad_rms, step_rms = (sums[::2] / sums[1::2].clamp_min(1e-30)).sqrt().tolist()
    max_grad, max_weight = maxima.tolist()
    if not (grad_rms <= 0.04 and step_rms <= 0.12):
        raise RuntimeError(f"gradient/update relative RMS mismatch {grad_rms}, {step_rms}")
    return dict(gradient_relative_rms=grad_rms, step_delta_relative_rms=step_rms,
                max_gradient_abs=max_grad, max_updated_weight_abs=max_weight,
                total_parameters=sum(p.numel() for p in model.parameters()))


def distributed_updates(model, cfg, batches, samples, tokens, args, device):
    import deepspeed
    import torch.distributed as dist
    from scripts.train.train_giga_exp import build_optimizer, sample_loss_scale, set_lr

    deepspeed.init_distributed()
    world, rank = dist.get_world_size(), dist.get_rank()
    training = dict(cfg["training"], total_steps=args.warmup + args.rounds)
    accumulation = training["gradient_accumulation_steps"]
    ds = json.loads((ROOT / cfg["distributed"]["config"]).read_text())
    micro = training["batch_size_per_device"]
    ds.update(train_micro_batch_size_per_gpu=micro, gradient_accumulation_steps=accumulation,
              train_batch_size=micro*world*accumulation)
    optimizer = build_optimizer(model, training)
    engine, wrapped, _, _ = deepspeed.initialize(model=model, model_parameters=model.parameters(),
                                                  optimizer=optimizer, config=ds)
    times, peaks, losses = [], [], []
    for i in range(args.rounds + args.warmup):
        dist.barrier()
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter()
        set_lr(optimizer, wrapped, i+1, training)
        scale = sample_loss_scale(samples, accumulation, device)
        loss_sum = torch.zeros((), device=device)
        start_step = engine.global_steps
        for xt, timestep, txt, refs, target, mask in batches():
            pred = engine(xt, timestep, txt, mask, reference_latents=refs)
            per_sample = (pred.float() - target).square().flatten(1).mean(1)
            loss_sum += per_sample.detach().sum()
            engine.backward(per_sample.sum()*scale)
            engine.step()
        if engine.global_steps != start_step+1:
            raise RuntimeError("expected one optimizer update per accumulation window")
        torch.cuda.synchronize(device)
        elapsed = torch.tensor(time.perf_counter()-start, device=device)
        peak = torch.tensor(torch.cuda.max_memory_allocated(device), device=device)
        dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
        dist.all_reduce(peak, op=dist.ReduceOp.MAX)
        dist.all_reduce(loss_sum)
        losses.append(loss_sum.item() / (world*samples))
        if i >= args.warmup:
            times.append(elapsed.item())
            peaks.append(peak.item())
    if rank == 0:
        p50 = statistics.median(times)
        metrics = dict(case=args.case, zero2=args.zero2, world=world, warmup=args.warmup,
                       rounds=args.rounds, samples_per_update=world*samples,
                       tokens_per_update=world*tokens, optimizer_steps=engine.global_steps,
                       peak_allocated_bytes=max(peaks), seconds=times, p50_s=p50,
                       p95_s=torch.quantile(torch.tensor(times),0.95).item(),
                       effective_tokens_s=world*tokens/p50, samples_s=world*samples/p50,
                       losses=losses, weights=args.weights.name if args.weights else None)
        print("PACKED_DIT_ZERO2_RESULT", json.dumps(metrics), flush=True)
    dist.destroy_process_group()


def main():
    args = options()
    device = torch.device(args.device)
    if args.zero2:
        device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.set_device(device)
        if not giga._FA3:
            raise RuntimeError("FA3 missing; point PYTHONPATH at the training thirdparty directory")
    elif not args.small:
        raise ValueError("use --small for the reduced CPU benchmark")
    dtype = torch.bfloat16 if cuda else torch.float32
    mixed = args.case == "mixed"
    cfg_name = "stage_1_5b_qwen35_9b" + ("_t2i_ref2i" if mixed else "") + "_tar.yaml"
    cfg = yaml.safe_load((ROOT / "configs" / cfg_name).read_text())
    batch = cfg["dataset"]["bucket_batch_sizes"]["512_square" if args.case == "square" else "512x384"]
    accumulation = cfg["training"]["gradient_accumulation_steps"]
    # Wan2.2 VAE spatial stride 16. Reference grids are synthetic ordered inputs.
    h, w = (32, 32) if args.case == "square" else (24, 32)
    if args.small:
        cfg["model"].update(dim=64, ffn_dim=192, layers=3, heads=2, text_dim=32,
                            rope_axes_dims=[8] * 4, text_trans={"layers": 2, "heads": 2})
    lengths = [0, 16, 63, 128, 186, 257, 317, 353] if batch == 8 else [0, 130, 177, 353]
    if len(lengths) != batch:
        raise ValueError("update synthetic text lengths for this configured bucket batch")
    torch.manual_seed(20261214)
    if cuda:
        torch.cuda.manual_seed_all(20261214)
    with torch.device(device):
        # Construct parameters directly on the device to avoid a second 5B host copy.
        torch.set_default_dtype(dtype)
        try:
            if args.zero2:
                cfg["model"]["packed_dit"] = args.zero2 == "packed"
                if not cfg["model"]["packed_dit"]:
                    cfg["model"]["fused_ops"] = False
            model = build_diffusion_model(cfg)
        finally:
            torch.set_default_dtype(torch.float32)
    if args.weights:
        from safetensors import safe_open
        with torch.no_grad(), safe_open(args.weights, framework="pt", device="cpu") as ck:
            state = model.state_dict()
            if state.keys() != set(ck.keys()):
                raise ValueError("checkpoint keys differ from configured model")
            for name, value in state.items():
                weight = ck.get_tensor(name)
                if value.shape != weight.shape:
                    raise ValueError(f"checkpoint shape mismatch: {name}")
                value.copy_(weight)
    frozen = FrozenInputs(cfg, device, dtype) if args.include_encoders else None
    model.train()
    kwargs = dict(device=device, dtype=dtype)
    inputs = []
    metadata = []
    samples_total = edits_total = tokens_total = 0
    weights = cfg["dataset"].get("task_sample_weights", {})
    fraction = weights["ref2i"] / sum(weights.values()) if mixed else 0
    seed_offset = 10000 * int(os.environ.get("RANK", 0)) if args.zero2 else 0
    payloads = []
    for micro in range(accumulation):
        # Replay ReferenceMix.wants_edit from cursor zero; edit rows collate one sample.
        edit = edits_total < fraction * samples_total
        sizes = [165] if edit else lengths
        size, width = len(sizes), max(sizes)
        mask = torch.arange(width, device=device)[None] < torch.tensor(sizes, device=device)[:, None]
        latent = torch.randn(size, 48, 1, h, w, **kwargs)
        noise = torch.randn_like(latent)
        sigma = torch.rand(size, device=device)
        xt = torch.lerp(latent.float(), noise.float(), sigma[:, None, None, None, None]).to(dtype)
        txt = torch.randn(size, width, cfg["model"]["text_dim"], **kwargs)
        refs = ([torch.randn(size, 48, 1, h//2, w//2, **kwargs),
                 torch.randn(size, 48, 1, h//2, w//4, **kwargs)] if edit else [])
        if frozen:
            payload, sizes = frozen.replay(sizes, h, w, [ref.shape[-2:] for ref in refs], 913 + micro + seed_offset)
            payloads.append(payload)
        else:
            inputs.append((xt, sigma * 1000, txt, refs, noise.float() - latent.float(), mask))
        visual = h*w + sum(ref.shape[-2] * ref.shape[-1] for ref in refs)
        valid = size * visual + sum(sizes)
        tokens_total += valid
        samples_total += size
        edits_total += size if edit else 0
        metadata.append(dict(batch=size, text_lengths=sizes, valid_tokens=valid,
                             ref_hw=[list(v.shape[-2:]) for v in refs]))
    def batches():
        return (frozen.encode(payload) for payload in payloads) if frozen else iter(inputs)

    if args.zero2:
        distributed_updates(model, cfg, batches, samples_total, tokens_total, args, device)
        return

    def sync():
        if cuda:
            torch.cuda.synchronize(device)
    def step(packed, capture=False):
        model.packed_dit = packed
        model.zero_grad(set_to_none=True)
        results = []
        for xt, timestep, txt, refs, target, mask in batches():
            pred = model(xt, timestep, txt, mask, reference_latents=refs)
            loss = (pred.float() - target).square().flatten(1).mean(1).sum() / samples_total
            loss.backward()
            if capture:
                results.append((pred.detach().float().cpu(), loss.detach().float().cpu()))
        return results

    counts = {}
    def measure_rows(packed):
        rows = {}
        names = ["text_in", "text_refiner.blocks.0.qkv", "blocks.0.qkv", "blocks.0.ff.0",
                 "blocks.0.out", f"blocks.{len(model.blocks)-1}.ff.0"]
        handles = []
        for name in names:
            def count(module, args, key=name):
                rows[key] = args[0].numel() // args[0].shape[-1]
            handles.append(model.get_submodule(name).register_forward_pre_hook(count))
        observed = {}
        try:
            model.packed_dit = packed
            with torch.no_grad():
                for xt, timestep, txt, refs, _, mask in batches():
                    key = "ref2i" if refs else "t2i"
                    if key not in observed:
                        model(xt, timestep, txt, mask, reference_latents=refs)
                        observed[key] = dict(rows)
        finally:
            for handle in handles:
                handle.remove()
        return observed

    samples = {False: [], True: []}
    peaks = {False: [], True: []}
    for packed in samples:
        counts[packed] = measure_rows(packed)
    ref = step(False, True)
    dense_grads = ({name: p.grad.detach().to("cpu", copy=True)
                    for name, p in model.named_parameters()} if args.verify_update else None)
    result = step(True, True)
    update = compare_adamw(model, dense_grads, cfg["training"]) if args.verify_update else None
    diffs = [(a-b).abs() for (a,_), (b,_) in zip(ref, result)]
    max_loss_error = max((a-b).abs().item() for (_,a), (_,b) in zip(ref, result))
    max_error = max(d.max().item() for d in diffs)
    relative_rms = max(d.square().mean().sqrt().item() /
                       max(a.square().mean().sqrt().item(), 1e-12)
                       for d, (a, _) in zip(diffs, ref))
    if not all(torch.isfinite(d).all() for d in diffs) or relative_rms > (0.04 if cuda else 2e-5):
        raise RuntimeError(f"paired output mismatch: max_abs={max_error}, relative_rms={relative_rms}")
    for i in range(args.warmup + args.rounds):
        for packed in ((False, True) if i % 2 == 0 else (True, False)):
            model.zero_grad(set_to_none=True)
            sync()
            if cuda:
                torch.cuda.reset_peak_memory_stats(device)
            start = time.perf_counter()
            step(packed)
            sync()
            seconds = time.perf_counter() - start
            if i >= args.warmup:
                samples[packed].append(seconds)
                if cuda:
                    peaks[packed].append(torch.cuda.max_memory_allocated(device))
    summary = {}
    for packed, times in samples.items():
        p50 = statistics.median(times)
        p95 = torch.quantile(torch.tensor(times, dtype=torch.float64), 0.95).item()
        summary["packed" if packed else "dense"] = dict(
            seconds=times, p50_s=p50, p95_s=p95, effective_tokens_s=tokens_total/p50,
            samples_s=samples_total/p50, linear_rows=counts[packed],
            peak_allocated_bytes=max(peaks[packed], default=None))
    print(json.dumps(dict(case=args.case, small=args.small, device=str(device),
                          gpu=torch.cuda.get_device_name(device) if cuda else None,
                          adamw_check=update, include_encoders=bool(frozen), weights=args.weights.name if args.weights else None,
                          torch=torch.__version__, cuda=torch.version.cuda, dtype=str(dtype),
                          fa3_used=cuda and giga._FA3, layers=len(model.blocks), dim=model.dim,
                          ffn=model.ffn_dim, checkpoint_ratio=model.activation_checkpointing_ratio,
                          latent_hw=[h,w], microbatches=metadata, accumulation=accumulation,
                          valid_tokens_window=tokens_total, warmup=args.warmup, rounds=args.rounds,
                          max_output_abs=max_error, max_output_relative_rms=relative_rms,
                          max_loss_abs=max_loss_error, measurements=summary), indent=2))


if __name__ == "__main__":
    main()
