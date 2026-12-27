"""Expand a run's original prompts once, recording the exact prompts used for sampling."""
import argparse
import json
import hashlib
import os
from pathlib import Path
import subprocess
import sys

from prompt_format import CHECK_SYSTEM, FORMAT_VERSION, SYSTEM
from qwen_image21 import FORMAT as OFFICIAL_FORMAT, MODEL_ID, ROOT
from minimax_h3 import FORMAT as H3_FORMAT, MODEL_ID as H3_MODEL_ID


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("counts", type=int, nargs=3)
    args = parser.parse_args()
    prompts = sys.stdin.buffer.read().decode().split("\0")
    if prompts.pop() != "" or len(prompts) != sum(args.counts):
        raise ValueError("Prompt group counts differ from the shell inputs")
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(f"Use a fresh PE output directory: {out}")
    backend = os.environ.get("PE_BACKEND", "adapter")
    standalone = {
        "qwen-image-2.1": (OFFICIAL_FORMAT, MODEL_ID, "qwen_image21.py"),
        "h3": (H3_FORMAT, H3_MODEL_ID, "minimax_h3.py"),
    }
    if backend != "adapter" and backend not in standalone:
        raise ValueError(f"Unknown PE_BACKEND: {backend}")
    official = backend in standalone
    here = Path(__file__).resolve().parent
    profile = os.environ.get("PE_PROFILE") if not official else None
    profile_info = {}
    if profile:
        rules = here / "skills/giga-pe-bench/scripts/expand.py"
        profile_info = {"profile": profile, "profile_sha256": hashlib.sha256(rules.read_bytes()).hexdigest()}
    expected_format = standalone[backend][0] if official else FORMAT_VERSION
    if reuse_dir := os.environ.get("PE_REUSE_DIR"):
        source = Path(reuse_dir)
        if backend == "h3" and not (source / "manifest.json").exists() and (source / "progress.json").is_file():
            print(f"Resuming H3 captions from {source}", flush=True)
            worker = ROOT / "env/gwp_qwen35_fast/bin/python"
            subprocess.run([str(worker), str(here / standalone[backend][2]), str(out), *map(str, args.counts)],
                           input=json.dumps(prompts, ensure_ascii=False), text=True, check=True)
            return
        manifest = (source / "manifest.json").read_bytes()
        saved = json.loads(manifest)
        if saved.get("format_version") != expected_format:
            raise ValueError(f"Cache does not match {expected_format}. Unset PE_REUSE_DIR to regenerate: {source}")
        if saved.get("draft_mode") != ("official" if official else os.environ.get("PE_DRAFT_MODE", "adapter")):
            raise ValueError(f"Requested draft mode differs from {source}")
        if not official and (saved.get("profile") != (profile or None) or
                             any(saved.get(key) != value for key, value in profile_info.items())):
            raise ValueError(f"Requested PE profile or rules differ from the cache in {source}")
        rows = saved["prompts"]
        if [row["prompt"] for row in rows] != prompts:
            raise ValueError(f"Original prompts or their order differ from {source}")
        if official and saved.get("model") != standalone[backend][1]:
            raise ValueError(f"Cache does not contain {standalone[backend][1]}")
        if not official and os.environ.get("PE_ADAPTER") and Path(os.environ["PE_ADAPTER"]) != Path(saved["adapter"]):
            raise ValueError(f"Requested PE adapter differs from the one in {source}")
        files = {"manifest.json": manifest}
        start = 0
        for group, count in zip(("short", "mid", "long"), args.counts):
            group_rows = rows[start:start + count]
            data = (source / f"{group}.txt").read_bytes()
            if (any(row["group"] != group or row["index"] != i for i, row in enumerate(group_rows))
                    or data.decode("utf-8").splitlines() != [row["effective_prompt"] for row in group_rows]):
                raise ValueError(f"Saved {group} prompts disagree with {source}/manifest.json")
            files[f"{group}.txt"] = data
            start += count
        for name, data in files.items():
            (out / name).write_bytes(data)
        print(f"Reused {len(rows)} PE prompts from {source} ({saved.get('model') or saved.get('adapter')})", flush=True)
        return
    if official:
        worker = ROOT / "env/gwp_qwen35_fast/bin/python"
        subprocess.run([str(worker), str(here/standalone[backend][2]), str(out), *map(str, args.counts)],
                       input=json.dumps(prompts, ensure_ascii=False), text=True, check=True)
        return
    command = [str(here/"run.sh"), "--stdin"]
    draft_mode = os.environ.get("PE_DRAFT_MODE", "adapter")
    if draft_mode not in ("adapter", "base"):
        raise ValueError("PE_DRAFT_MODE must be adapter or base")
    if draft_mode == "base":
        command.append("--base-draft")
    if os.environ.get("PE_ADAPTER"):
        command.extend(["--adapter",os.environ["PE_ADAPTER"]])
    result = subprocess.run(command,input=json.dumps(prompts,ensure_ascii=False),capture_output=False,
                            stdout=subprocess.PIPE,text=True,encoding="utf-8",check=True)
    rows = [json.loads(line) for line in result.stdout.splitlines()]
    if ([r["prompt"] for r in rows] != prompts or len({r["adapter"] for r in rows}) != 1):
        raise ValueError("PE results did not match the requested prompt order or adapter")
    start = 0
    for name,count in zip(("short","mid","long"),args.counts):
        actual = []
        for i,row in enumerate(rows[start:start+count]):
            row.update(group=name,index=i)
            if row["format_version"] != FORMAT_VERSION or not row["expanded"].strip():
                raise ValueError("Invalid caption from PE worker")
            row["effective_prompt"] = row["expanded"]
            row["fallback_reason"] = row["keep_reason"]
            actual.append(row["effective_prompt"])
        (out/f"{name}.txt").write_text("".join(line + "\n" for line in actual), encoding="utf-8")
        start+=count
    (out/"manifest.json").write_text(json.dumps(dict(adapter=rows[0]["adapter"],draft_mode=draft_mode,format_version=FORMAT_VERSION,system_prompt=SYSTEM,draft_system_prompt=SYSTEM,draft_reasoning_effort="off",check_system_prompt=CHECK_SYSTEM,prompts=rows,**profile_info),
                                               indent=2,ensure_ascii=False),encoding="utf-8")
    print(f"PE prepared {len(rows)} prompts using {rows[0]['adapter']}; original prompt fallbacks: "
          f"{sum(bool(r['fallback_reason']) for r in rows)}",flush=True)


if __name__=="__main__":
    main()
