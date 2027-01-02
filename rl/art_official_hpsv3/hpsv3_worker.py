#!/usr/bin/env python3
"""Persistent per-rank HPSv3 worker running under official compat_lib (transformers 4.45.2)."""
import argparse
import json
import sys
from pathlib import Path

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--assets", type=Path, required=True)
    ap.add_argument("--device", type=str, required=True)
    args = ap.parse_args()

    from rl.reward.hps_score import HPS
    hps = HPS(args.assets, "cpu")
    dev = torch.device(args.device)
    print(json.dumps({"ready": True}), flush=True)

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req = json.loads(line)
        cmd = req.get("cmd")
        if cmd == "quit":
            break
        if cmd == "score_batch":
            hps.device = dev
            hps.model.to(dev)
            scores = []
            try:
                for it in req["items"]:
                    res = hps.score(it["path"], it["prompt"])
                    scores.append(float(res["mu"]))
            finally:
                hps.model.cpu()
                hps.device = torch.device("cpu")
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
            print(json.dumps({"scores": scores}), flush=True)
        else:
            raise ValueError(f"unknown cmd: {cmd}")


if __name__ == "__main__":
    main()
