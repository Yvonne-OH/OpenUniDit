"""Build a separate offline replay tree. No scheduler, network, or GPU calls."""
import argparse
from pathlib import Path
import shutil

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def materialize(round_name, dest):
    if round_name not in {"r10", "r13", "r14"}:
        raise ValueError("unknown replay")
    dest = Path(dest).resolve()
    if dest.is_relative_to(HERE):
        raise ValueError("choose a destination outside the archive")
    dest.mkdir(mode=0o700, exist_ok=False)
    for folder in ("models", "optimizations", "data"):
        shutil.copytree(ROOT / folder, dest / folder, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for tree in (HERE / "common", HERE / round_name):
        shutil.copytree(tree, dest, dirs_exist_ok=True)
    for folder in ("logs", "out"):
        (dest / folder).mkdir()
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("round", choices=["r10", "r13", "r14"])
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    print(materialize(args.round, args.dest))
