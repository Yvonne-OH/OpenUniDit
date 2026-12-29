"""Prepare a size-limited #185 offline ABBA replay. Never submit or start jobs."""
import argparse
import json
from pathlib import Path

import yaml

from materialize import HERE, ROOT, materialize

BUCKETS = ("1280x720", "1024_square", "1920x1088", "2048_square")
STAGE1 = ("256_square", "256x192", "192x256", "512_square", "512x384", "384x512")
SIZES = ((1280, 720), (1024, 1024), (1920, 1088), (2048, 2048))
ROUNDS = {"r10": (0, 1), "r14": (2,), "r13": (3,)}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate(cfg):
    spec = cfg["replay_185"]
    name = spec["round"]
    sizes = ROUNDS[name]
    keys = [BUCKETS[i] for i in sizes]
    require(list(spec["profiles"]) == keys, "wrong replay profiles or order")
    require((spec["world_size"], spec["global_batch"], spec["warmup"], spec["measured"])
            == (16, 64, 12, 48), "unsupported window or world size")
    tr, ds, dist = cfg["training"], cfg["dataset"], cfg["distributed"]
    native = ds["buckets"]
    expected_buckets = set(keys) | set(BUCKETS[:sizes[0]]) | set(STAGE1)
    require(len(native) == len(expected_buckets) and set(native) == expected_buckets
            and native[:len(keys)] == keys, "missing, duplicate or unexpected training buckets")
    bos = ds.get("bos_dataset", {})
    prefetch = bos.get("async_prefetch", {})
    if bos.get("enabled") and prefetch.get("enabled"):
        require(prefetch.get("mode") == "fixed_quota", "BOS must share the weighted bucket plan")
    require(tr["mixed_precision"] == "bf16" and tr["optimizer"] == "adamw", "precision or optimizer")
    require(dist["world_size"] == 16 and dist["backend"] == "deepspeed", "requires 16 GPUs and DeepSpeed")
    require((tr["batch_size_per_device"], tr["gradient_accumulation_steps"]) == (1, 4)
            and ds["bucket_batch_sizes"] == dict.fromkeys(native, 1), "native batch must be 1 x 4")
    weights = ds["bucket_sampling_weights"]
    require(set(weights) == set(native) and all(weights[k] > 0 for k in native)
            and abs(sum(weights.values()) - 1) < 1e-8, "invalid sampling weights")
    require(sum(weights[k] for k in keys) > 0.5, "primary buckets must have majority weight")
    template = yaml.safe_load((HERE / "common/test.yaml").read_text())
    model = cfg["model"].copy()
    n = round(model["activation_checkpointing_ratio"] * model["layers"]) if model["activation_checkpointing"] else 0
    require(n == (0, 0, 16, 27)[sizes[0]], "unexpected control checkpoint count")
    for field in ("activation_checkpointing", "activation_checkpointing_ratio"):
        model[field] = template["model"][field]
    require(model == template["model"] and cfg["ema"] == template["ema"], "model or EMA drift")
    zero = json.loads((ROOT / dist["config"]).read_text())
    require(zero["zero_optimization"]["stage"] == 2 and zero["bf16"]["enabled"]
            and not zero["fp16"]["enabled"] and dist["zero_optimization"] == template["distributed"]["zero_optimization"],
            "expected original ZeRO-2 settings")
    refs = json.loads((HERE / "common/anchors.json").read_text())
    for k in sizes:
        bs, ac, pipe, mode, keep, _, shape, early, comm, planar = refs[str(k)]
        width, height = SIZES[k]
        expected = dict(width=width, height=height, micro_batch=bs, gradient_accumulation=4 // bs,
                        checkpoint_blocks=ac, ffn_mode=mode, fa3_keep=keep,
                        ffn_projection="up" if k == 3 else "down", ffn_keep=(6, 4, 7, 3)[k],
                        prefetch=("sync", "vae", "h2d")[pipe], planar_qkv=planar,
                        attention_shape="single" if shape else "off",
                        qk_kernel=("original", "original", "mode3", "vector")[k],
                        overlap_comm=comm == "overlap", gc_steps=[18, 43] if k == 2 else [])
        require(not early and spec["profiles"][BUCKETS[k]] == expected, "unverified profile " + BUCKETS[k])
    return name, sizes


def prepare(cfg, dest):
    name, sizes = validate(cfg)
    target = materialize(name, dest)
    # The trainer and independent audit import the same schedule. Restrict both
    # in the disposable copy, keeping every parity, memory and overlap gate.
    plan = target / ("schedule10_185.py" if name == "r10" else "plan19.py")
    text = plan.read_text()
    loop = "    for k in range(4):" if name == "r10" else "    for k in (2,3):"
    require(text.count(loop) == 1, "archive schedule changed")
    text = text.replace(loop, f"    for k in {sizes!r}:")
    if name == "r10":
        # Do not measure a different retention count under the same label.
        # A host with less headroom must skip the candidate.
        limits = {i: cfg["replay_185"]["profiles"][BUCKETS[i]]["ffn_keep"] for i in sizes}
        gate = "        if not n:continue"
        require(text.count(gate) == 1, "archive projection gate changed")
        text = text.replace(gate, f"        target = {limits!r}[k]\n"
                                  "        if n < target:continue\n"
                                  "        n = target")
    compile(text, str(plan), "exec")
    plan.write_text(text)
    (target / "target185.json").write_text(json.dumps(cfg["replay_185"], indent=2) + "\n")
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--dest", type=Path, help="new offline directory; omit to validate only")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    selected, indices = validate(config)
    print("checked", selected, "training buckets", len(config["dataset"]["buckets"]),
          "replay", [BUCKETS[i] for i in indices])
    if args.dest:
        print("prepared", prepare(config, args.dest))
