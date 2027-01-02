"""5B Dense DiT with full 36-layer LoRA, packed_dit=True, fused_ops=True, batched CFG, and zero-VRAM base_mode()."""
from collections import OrderedDict
import contextlib
import math
from pathlib import Path
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from safetensors.torch import load_file


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int = 32, alpha: float = 32.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scale = self.alpha / self.rank
        self.enabled = True
        self.lora_A = nn.Parameter(torch.empty(self.rank, base.in_features, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, self.rank, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x):
        out = self.base(x)
        if not self.enabled:
            return out
        delta = F.linear(F.linear(x, self.lora_A.to(x.dtype)), self.lora_B.to(x.dtype))
        return out + delta * self.scale


def inject_lora_36(model, rank=32, alpha=32.0, seed=861223):
    model.requires_grad_(False)
    for p in model.parameters():
        p.data = p.data.to(torch.bfloat16)
    cpu_state = torch.random.get_rng_state()
    torch.manual_seed(seed)
    try:
        for block in model.blocks:
            block.qkv = LoRALinear(block.qkv, rank, alpha)
            block.out = LoRALinear(block.out, rank, alpha)
            block.ff[0] = LoRALinear(block.ff[0], rank, alpha)
            block.ff[2] = LoRALinear(block.ff[2], rank, alpha)
    finally:
        torch.random.set_rng_state(cpu_state)
    return trainable_dict(model)


def trainable_dict(model):
    return OrderedDict((k, v) for k, v in model.named_parameters() if v.requires_grad)


class GigaV2:
    def __init__(self, base, cfg, sft_path, device):
        from scripts.infer import infer_giga_exp as api
        self.api = api
        self.device = torch.device(device)
        self.dtype = torch.bfloat16
        self.tc = dict(base["components"]["text_encoder"], reference_gdn_cuda_graph=False)
        dc = base["components"]["wan_vae"]

        ac_ratio = float(cfg.get("ac_ratio", 0.75))
        base["model"].update(
            packed_dit=True,
            fused_ops=True,
            activation_checkpointing=(ac_ratio > 0),
            activation_checkpointing_ratio=max(ac_ratio, 1e-6),
        )
        model = api.build_diffusion_model(base)
        state = (
            load_file(str(sft_path))
            if Path(sft_path).suffix == ".safetensors"
            else torch.load(sft_path, map_location="cpu", weights_only=True)
        )
        model.load_state_dict(state, strict=True)
        del state
        lora_cfg = cfg["lora"]
        self.trainable = inject_lora_36(
            model,
            rank=lora_cfg["rank"],
            alpha=lora_cfg["alpha"],
            seed=cfg["seed"],
        )
        self.model = model.to(self.device)
        self._lora_modules = [m for m in self.model.modules() if isinstance(m, LoRALinear)]

        self.tok = api.build_tokenizer(self.tc)
        self.text = api.build_text_encoder(self.tc, self.dtype, self.device).eval().requires_grad_(False)
        self.vae = api.AutoencoderKLWan.from_pretrained(
            dc["pretrained_path"],
            subfolder=dc.get("subfolder", "vae"),
            torch_dtype=torch.float32,
            local_files_only=True,
        ).eval().requires_grad_(False).to(self.device)
        self.mean, self.inv = api.wan_latent_stats(self.vae, self.device)
        scale = self.vae.config.scale_factor_spatial
        side = cfg["size"] // scale
        self.shape = (1, self.vae.config.z_dim, 1, side, side)
        self.last_encode_seconds = 0.0

    @contextlib.contextmanager
    def base_mode(self):
        """Temporarily bypass all LoRA adapters to query the exact frozen SFT Base velocity (zero extra VRAM)."""
        prev_mode = self.model.training
        self.model.eval()
        for m in self._lora_modules:
            m.enabled = False
        try:
            yield
        finally:
            for m in self._lora_modules:
                m.enabled = True
            self.model.train(prev_mode)

    @torch.no_grad()
    def encode(self, prompt):
        t0 = time.monotonic()
        tc = self.tc
        pos, mask, neg, nmask = self.api.encode_cfg_prompts(
            self.tok, self.text, [prompt], "", self.device,
            tc["layer"], tc["max_length"], tc["use_chat_template"], tc["enable_thinking"],
        )
        self.last_encode_seconds = time.monotonic() - t0
        return torch.cat((neg, pos), dim=0), torch.cat((nmask, mask), dim=0)

    def predict_batch(self, x, s, condition, guidance):
        K = x.shape[0]
        if K == 1:
            txt, msk = condition[0], condition[1]
        else:
            neg, pos = condition[0][0:1].expand(K, -1, -1), condition[0][1:2].expand(K, -1, -1)
            nmask, pmask = condition[1][0:1].expand(K, -1), condition[1][1:2].expand(K, -1)
            txt = torch.cat((neg, pos), dim=0)
            msk = torch.cat((nmask, pmask), dim=0)
        t = torch.full((2 * K,), 1000.0 * s, device=x.device)
        with torch.autocast(x.device.type, dtype=self.dtype):
            u, c = self.model(torch.cat((x, x), dim=0).to(self.dtype), t, txt, msk).float().chunk(2, dim=0)
        return u + guidance * (c - u)

    @torch.no_grad()
    def decode_batch(self, ends):
        imgs = []
        for j in range(ends.shape[0]):
            frame = self.vae.decode(ends[j:j+1].to(self.device) / self.inv + self.mean).sample[0]
            if not torch.isfinite(frame).all():
                raise FloatingPointError("nonfinite VAE output")
            imgs.append(Image.fromarray(self.api.to_uint8(frame)))
        return imgs
