"""Subprocess client for bit-exact official HPSv3 (compat_lib transformers 4.45.2) with zero version conflict."""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import List

from PIL import Image


class HPSv3Scorer:
    def __init__(self, assets: Path, device):
        self.assets = Path(assets)
        self.device_str = str(device)
        worker = Path(__file__).resolve().parent / "hpsv3_worker.py"
        env = os.environ.copy()
        compat = str(self.assets / "compat_lib")
        model_exp = "/home/jovyan/pfs/users/zhanqian.wu/code/model_exp"
        env["PYTHONPATH"] = f"{compat}:{model_exp}" + (f":{env['PYTHONPATH']}" if env.get("PYTHONPATH") else "")
        self.proc = subprocess.Popen(
            [sys.executable, "-B", "-u", str(worker), "--assets", str(self.assets), "--device", self.device_str],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=sys.stderr,
            text=True,
            env=env,
            bufsize=1,
        )
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError(f"hpsv3_worker exited early with code {self.proc.poll()}")
        resp = json.loads(line)
        assert resp.get("ready") is True, f"unexpected worker handshake: {resp}"

    def to_gpu(self):
        # Worker handles GPU residency per score_pil_batch call and immediately offloads to CPU
        pass

    def to_cpu(self):
        pass

    def score_pil_batch(self, pil_imgs: List[Image.Image], prompt: str, microbatch: int = 4) -> List[float]:
        return self.score_pairs([(im, prompt) for im in pil_imgs])

    def score_pairs(self, pairs: List[tuple]) -> List[float]:
        shm_root = "/dev/shm" if os.path.isdir("/dev/shm") else None
        with tempfile.TemporaryDirectory(prefix="hpsv3_", dir=shm_root) as td:
            items = []
            for idx, (im, prompt) in enumerate(pairs):
                fp = os.path.join(td, f"{idx:04d}.png")
                im.save(fp, compress_level=1)
                items.append({"path": fp, "prompt": prompt})
            self.proc.stdin.write(json.dumps({"cmd": "score_batch", "items": items}) + "\n")
            self.proc.stdin.flush()
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError(f"hpsv3_worker died during scoring (code={self.proc.poll()})")
            return json.loads(line)["scores"]

    def close(self):
        if self.proc.poll() is None:
            try:
                self.proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                self.proc.stdin.flush()
                self.proc.wait(timeout=10)
            except Exception:
                self.proc.kill()
