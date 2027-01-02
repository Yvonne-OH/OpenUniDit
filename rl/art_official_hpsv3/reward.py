from pathlib import Path
import torch
import torch.nn.functional as F
from transformers import CLIPModel, CLIPTokenizer
import open_clip

PFS_OPEN3_CACHE = Path("/home/jovyan/pfs/users/zhanqian.wu/ckpt/open3_hf_cache")

def vector(out):
    return F.normalize((out if torch.is_tensor(out) else out.pooler_output).float(), dim=-1)

class Open3:
    def __init__(self, device):
        self.device = device
        self.models = []
        self.tokens = []
        for sub in ("PickScore_v1", "clip-vit-large-patch14"):
            p = PFS_OPEN3_CACHE / sub
            assert p.is_dir(), f"Missing PFS Open3 model dir: {p}"
            self.tokens.append(CLIPTokenizer.from_pretrained(str(p), local_files_only=True))
            self.models.append(
                CLIPModel.from_pretrained(str(p), local_files_only=True, attn_implementation="sdpa")
                .eval().requires_grad_(False).to(device)
            )
        h = open_clip.create_model("ViT-H-14", pretrained=None)
        h.load_state_dict(torch.load("hps.pt", map_location="cpu", weights_only=True)["state_dict"], strict=True)
        self.h = h.eval().requires_grad_(False).to(device)
        self.tok = open_clip.get_tokenizer("ViT-H-14")
        self.mu = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=device)[None, :, None, None]
        self.std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=device)[None, :, None, None]

    @torch.no_grad()
    def condition(self, prompt):
        self.features = []
        for tok, m in zip(self.tokens, self.models):
            t = tok([prompt], return_tensors="pt", max_length=77, truncation=True, padding="max_length").to(self.device)
            self.features.append(vector(m.get_text_features(input_ids=t.input_ids, attention_mask=t.attention_mask)))
        self.features.append(vector(self.h.encode_text(self.tok([prompt]).to(self.device))))

    def __call__(self, img):
        x = (F.interpolate(img, (224, 224), mode="bicubic", align_corners=False, antialias=True) - self.mu) / self.std
        pick, clip = [(vector(m.get_image_features(pixel_values=x)) * t).sum(-1) * m.logit_scale.exp() for m, t in zip(self.models, self.features)]
        hps = (vector(self.h.encode_image(x)) * self.features[2]).sum(-1)
        return torch.stack((pick / 26, clip / 100, hps), 1)

def pixels(p, y):
    return ((p.vae.decode(y.float() / p.inv + p.mean).sample[:, :, 0] + 1) * 0.5).clamp(0, 1)
