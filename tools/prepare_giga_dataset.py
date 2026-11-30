"""Incremental, CPU-only preprocessing for explicitly selected giga_dataset parts.

python tools/prepare_giga_dataset.py --config configs/stage_1_5b_qwen35_9b_tar.yaml \
    --report /tmp/giga_caption_preprocess.json
Transfers arriving after this run are picked up by the next invocation.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.datasets.giga_dataset import normalize_giga_config
from data.datasets.giga_preprocess import prepare_one


def main():
    import yaml
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--report", required=True)
    p.add_argument("--limit-per-part", type=int, default=0, help="pilot only; 0 means all")
    args = p.parse_args()
    if args.workers < 1 or args.limit_per_part < 0:
        p.error("workers must be positive and limit-per-part nonnegative")
    cfg = normalize_giga_config(yaml.safe_load(Path(args.config).read_text())["dataset"]["giga_dataset"])
    tasks = []
    for source in cfg["sources"]:
        part = Path(cfg["database_path"]) / source
        if not part.is_dir():
            raise FileNotFoundError(part)
        shards = sorted(part.glob("shard-*.parquet"))
        if args.limit_per_part:
            shards = [s for s in shards if s.with_suffix(".tar").is_file()][:args.limit_per_part]
        tasks.extend(shards)
    counts, totals, errors = Counter(), Counter(), []
    start = time.monotonic()
    report = Path(args.report)
    report.parent.mkdir(parents=True, exist_ok=True)
    with report.with_suffix(".jsonl").open("w") as out, ThreadPoolExecutor(max_workers=args.workers) as pool:
        def work(path):
            try:
                return prepare_one(path)
            except Exception as exc:
                return {"path": str(path), "status": "error", "error": f"{type(exc).__name__}: {exc}"}
        for i, result in enumerate(pool.map(work, tasks), 1):
            counts[result["status"]] += 1
            for k in ("rows", "missing_pair", "filled_long", "filled_short", "output_bytes"):
                totals[k] += result.get(k, 0)
            if result["status"] == "error":
                errors.append(result)
            out.write(json.dumps(result, ensure_ascii=False) + "\n")
            out.flush()
            if i % 25 == 0 or i == len(tasks):
                print(json.dumps({"done": i, "total": len(tasks), "counts": counts,
                                  "seconds": round(time.monotonic() - start, 1)}), flush=True)
    result = {"parts": cfg["sources"], "counts": counts, "totals_newly_written": totals,
              "errors": errors, "seconds": round(time.monotonic() - start, 2)}
    report.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(json.dumps(result, ensure_ascii=False), flush=True)
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
