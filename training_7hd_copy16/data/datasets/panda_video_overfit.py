"""Fixed PFS clips for a small text-to-video memorization experiment."""
import json
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageOps


def read_clip(path, count, fps, size):
    frames = []
    with av.open(str(path)) as container:
        first_time = None
        for frame in container.decode(video=0):
            if frame.pts is None:
                continue
            timestamp = frame.pts * frame.time_base
            if first_time is None:
                first_time = timestamp
            if timestamp - first_time < Fraction(len(frames), fps):
                continue
            image = ImageOps.fit(frame.to_image(), size, method=Image.Resampling.BICUBIC)
            frames.append(np.asarray(image))
            if len(frames) == count:
                break
    if len(frames) != count:
        raise ValueError(f"{path}: decoded {len(frames)} of {count} requested frames")
    return np.stack(frames)


class PandaVideoOverfitDataset:
    def __init__(self, cfg):
        root = Path(cfg["database_path"])
        cases = cfg["clips"]
        ids = [case["sample_id"] for case in cases]
        if not cases or len(set(ids)) != len(ids):
            raise ValueError("dataset.clips must contain unique sample IDs")
        self.count, self.fps = cfg["num_frames"], cfg["fps"]
        self.size = tuple(cfg["size_wh"])
        if (self.count < 5 or (self.count - 1) % 4 or self.fps < 1
                or len(self.size) != 2 or any(s <= 0 or s % 16 for s in self.size)):
            raise ValueError("Wan video needs 4k+1 frames, positive fps, and dimensions divisible by 16")
        self.bucket = "%dx%d" % self.size
        self.records = []
        for case in cases:
            sid = case["sample_id"]
            meta_path = root / f"samples/{sid % 256:02x}/sample-{sid:06d}-id-{sid}/metadata.json"
            meta = json.loads(meta_path.read_text())
            path = Path(meta["video"])
            if meta["sample_id"] != sid or not path.is_file() or not case["prompt"].strip():
                raise ValueError(f"Invalid clip or prompt: {meta_path}")
            self.records.append((sid, path, case["prompt"]))
        self.bucket_indices = {self.bucket: list(range(len(cases)))}
        self._frames = {}

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        sid, path, prompt = self.records[idx]
        if idx not in self._frames:
            self._frames[idx] = read_clip(path, self.count, self.fps, self.size)
        pixels = self._frames[idx].transpose(3, 0, 1, 2).astype(np.float32)
        pixels *= 2 / 255
        pixels -= 1
        return dict(pixel_values=pixels, caption=prompt, sample_id=sid,
                    width=self.size[0], height=self.size[1], bucket=self.bucket,
                    image_path=str(path), source="sft_panda_gt5_nosub")


def write_comparison(path, source, prediction, fps):
    """Save aligned GT and generated clips side by side, both in [-1, 1]."""
    import torch
    if source.shape != prediction.shape or source.shape[0] != 3:
        raise ValueError(f"Video validation shape mismatch: {source.shape} vs {prediction.shape}")
    pair = torch.cat((source, prediction), dim=-1).float().clamp(-1, 1)
    frames = ((pair + 1) * 127.5).round().byte().permute(1, 2, 3, 0).contiguous().cpu().numpy()
    with av.open(str(path), "w", format="mp4") as container:
        stream = container.add_stream("libx264", rate=fps)
        stream.height, stream.width = frames.shape[1:3]
        stream.pix_fmt = "yuv420p"
        for frame in frames:
            for packet in stream.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
