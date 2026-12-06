"""Text-to-image prompt expansion from a model_exp Python process."""
import json
from pathlib import Path
import subprocess


def expand_prompts(prompts, *, adapter=None, max_new_tokens=None):
    """Expand one batch in an isolated PE worker. Return English strings in input order."""
    if isinstance(prompts, str):
        raise TypeError("Pass a sequence of prompt strings")
    prompts = list(prompts)
    if any(not isinstance(p, str) or not p.strip() for p in prompts):
        raise ValueError("Each prompt must be a nonempty string")
    if not prompts:
        return []
    command = [str(Path(__file__).resolve().with_name("run.sh")), "--stdin"]
    if adapter is not None:
        command.extend(["--adapter", str(adapter)])
    if max_new_tokens is not None:
        command.extend(["--max-new-tokens", str(max_new_tokens)])
    process = subprocess.run(command, input=json.dumps(prompts, ensure_ascii=False),
                             text=True, encoding="utf-8", stdout=subprocess.PIPE, check=True)
    records = [json.loads(line) for line in process.stdout.splitlines()]
    if [record["prompt"] for record in records] != prompts:
        raise RuntimeError("Prompt expansion returned incomplete or misordered results")
    return [record["expanded"] for record in records]
