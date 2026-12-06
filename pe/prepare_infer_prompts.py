"""Expand a run's original prompts once, recording the exact prompts used for sampling."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys

from prompt_format import SYSTEM, DRAFT_SYSTEM, CHECK_SYSTEM, USER_INSTRUCTION


def literals(prompt):
    # Includes bare, capitalized titles such as STORIES OF THE SEA in the standard suite.
    quoted = re.findall(r'"([^"]+)"|“([^”]+)”|「([^」]+)」', prompt)
    explicit = [next(value for value in match if value) for match in quoted]
    return explicit + re.findall(r'\b[A-Z]{2,}(?: [A-Z]{2,})+\b', prompt)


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
    here = Path(__file__).resolve().parent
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
            candidate=" ".join(row["expanded"].split())
            missing=[literal for literal in literals(row["prompt"]) if literal not in candidate]
            reason=("missing lettering: "+", ".join(missing) if missing else
                    "generation length limit" if row["truncated"] else "empty expansion" if not candidate else row.get("keep_reason"))
            row["fallback_reason"]=reason
            row["effective_prompt"]=row["prompt"] if reason else candidate
            actual.append(row["effective_prompt"])
        (out/f"{name}.txt").write_text("\n".join(actual)+"\n",encoding="utf-8")
        start+=count
    (out/"manifest.json").write_text(json.dumps(dict(adapter=rows[0]["adapter"],draft_mode=draft_mode,user_instruction=USER_INSTRUCTION,system_prompt=SYSTEM,draft_system_prompt=DRAFT_SYSTEM,check_system_prompt=CHECK_SYSTEM,prompts=rows),
                                               indent=2,ensure_ascii=False),encoding="utf-8")
    print(f"PE prepared {len(rows)} prompts using {rows[0]['adapter']}; original prompt fallbacks: "
          f"{sum(bool(r['fallback_reason']) for r in rows)}",flush=True)


if __name__=="__main__":
    main()
