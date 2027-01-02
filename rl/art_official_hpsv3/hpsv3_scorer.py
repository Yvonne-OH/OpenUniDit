"""In-memory HPSv3 (Qwen2-VL-7B) scorer using official weights on PFS, with GPU/CPU swap for zero-OOM RL."""
import ast
from pathlib import Path
from typing import List, Optional, Tuple, Union

import torch
from torch import nn
from PIL import Image, ImageOps
from safetensors.torch import load_file
from transformers import AutoConfig, AutoProcessor, Qwen2VLForConditionalGeneration
from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize


def _official_components(assets: Path):
    upstream = assets / "official"
    tree = ast.parse((upstream / "qwen2vl_trainer.py").read_text())
    node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Qwen2VLRewardModelBT")
    symbols = dict(globals())
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(upstream / "qwen2vl_trainer.py"), "exec"), symbols)
    strings = {}
    for n in ast.parse((upstream / "data_collator_qwen.py").read_text()).body:
        if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) and n.targets[0].id in ("INSTRUCTION", "prompt_with_special_token"):
            strings[n.targets[0].id] = ast.literal_eval(n.value)
    return symbols[node.name], strings["INSTRUCTION"] + strings["prompt_with_special_token"]


class HPSv3Scorer:
    def __init__(self, assets: Path, device: torch.device):
        assets = Path(assets)
        cls, self.template = _official_components(assets)
        self.device = device
        folder = assets / "qwen2vl_processor"
        self.proc = AutoProcessor.from_pretrained(folder, padding_side="right", local_files_only=True)
        self.proc.tokenizer.add_special_tokens({"additional_special_tokens": ["<|Reward|>"]})
        self.token = self.proc.tokenizer.convert_tokens_to_ids("<|Reward|>")
        config = AutoConfig.from_pretrained(folder, local_files_only=True)
        config.vocab_size = len(self.proc.tokenizer)
        config._attn_implementation = "sdpa"
        config.use_cache = False
        config.pad_token_id = self.proc.tokenizer.pad_token_id
        from accelerate import init_empty_weights
        with init_empty_weights(include_buffers=False):
            model = cls(config, output_dim=2, rm_head_type="ranknet", reward_token="special", special_token_ids=[self.token])
        state = load_file(str(assets / "HPSv3.safetensors"))
        model.load_state_dict(state, assign=True, strict=True)
        model.rm_head.float()
        model.rm_head.register_forward_pre_hook(lambda module, inputs: (inputs[0].float(),))
        # Keep on CPU initially; move to GPU only during scoring phase
        self.model = model.eval().cpu()

    def to_gpu(self):
        self.model.to(self.device)

    def to_cpu(self):
        self.model.cpu()
        torch.cuda.empty_cache()

    @torch.inference_mode()
    def score_pil_batch(self, pil_imgs: List[Image.Image], prompt: str, microbatch: int = 4) -> List[float]:
        msg = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": self.template.format(text_prompt=prompt)}]}]
        text = self.proc.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
        resized = []
        for im in pil_imgs:
            rgb = ImageOps.exif_transpose(im).convert("RGB")
            h, w = smart_resize(rgb.height, rgb.width, factor=28, min_pixels=200704, max_pixels=200704)
            resized.append(rgb.resize((w, h), Image.Resampling.BICUBIC))

        scores = []
        for start in range(0, len(resized), microbatch):
            chunk = resized[start : start + microbatch]
            batch = self.proc(text=[text] * len(chunk), images=chunk, padding=True, return_tensors="pt").to(self.device)
            if (batch["input_ids"] == self.token).sum().item() != len(chunk):
                raise ValueError("unexpected reward token count")
            logits = self.model(**batch, return_dict=True)["logits"].float()
            mus = logits[:, 0].tolist()
            for v in mus:
                if not torch.isfinite(torch.tensor(v)):
                    raise ValueError(f"non-finite HPSv3 score: {v}")
                scores.append(float(v))
        return scores
