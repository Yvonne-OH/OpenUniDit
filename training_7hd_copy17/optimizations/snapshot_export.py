"""Rank-zero supervisor. Children receive only published paths, never engine objects."""
import hashlib
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
import time
import zipfile

from .checkpoint_storage import _check_mount

logger = logging.getLogger("giga_exp")
MANIFEST = "export-v1.json"


def validate_local(directory, state, ema):
    """Called under a collective vote after DS and EMA writers have closed."""
    from .tar_usage import TarUsageTracker
    from .tar_locality_state import saved_tar_order
    from .ready_data_stream import select_data_state

    cursor = state["data_cursor"]
    spec = state["zero2_ema"]
    if (cursor.get("stream_kind") != "ready_first_distributed" or cursor.get("version") != 2
            or not saved_tar_order(cursor) or (ema.world, ema.signature, ema.decay, ema.updates) !=
            (spec["world"], spec["layout"], spec["decay"], spec["updates"])):
        raise ValueError("inconsistent distributed cursor or EMA")
    local = select_data_state(cursor, cursor["rank_cursors"][0]["sampler_signature"],
                              ema.rank, ema.world, cursor["rank_cursors"][0]["epoch_length"])
    if local is None:
        raise ValueError("invalid BOS cursor")
    ref = local["tar_usage_reference"]
    if (ref["rank"], ref["step"]) != (ema.rank, state["step"]):
        raise ValueError("stale TAR cursor")
    TarUsageTracker.load(ref)
    for _ in ema._read(directory, ema.rank, spec):
        pass
    paths = [directory / f"{prefix}zero_pp_rank_{ema.rank}_mp_rank_00_optim_states.pt"
             for prefix in ("bf16_", "") if
             (directory / f"{prefix}zero_pp_rank_{ema.rank}_mp_rank_00_optim_states.pt").is_file()]
    if len(paths) != 1:
        raise OSError("missing or ambiguous optimizer shard")
    if ema.rank == 0:
        paths.append(directory / "mp_rank_00_model_states.pt")
    for path in paths:
        with zipfile.ZipFile(path) as archive:
            if not any("/data/" in name for name in archive.namelist()):
                raise OSError(f"empty DS archive {path}")


def seal(directory, state, ema, atomic_write):
    if ema.rank:
        return
    # File stamps also detect accidental replacement after publication.
    files = {p.name: [p.stat().st_size, p.stat().st_mtime_ns] for p in directory.iterdir()
             if p.name.endswith(("_states.pt", ".safetensors"))}
    if len(files) != 2 * ema.world + 1 or not all(v[0] for v in files.values()):
        raise OSError("incomplete checkpoint")
    payload = dict(layout=ema.layout, spec=state["zero2_ema"], files=files,
                   cursor_sha256=hashlib.sha256(json.dumps(state["data_cursor"], sort_keys=True).encode()).hexdigest())
    atomic_write(directory / MANIFEST, lambda p: p.write_text(json.dumps(payload)))


def pending(path):
    try:
        payload = json.loads((path / MANIFEST).read_text())
    except FileNotFoundError:
        return False  # pre-async or synchronous snapshot
    generation = payload["spec"]["generation"]
    try:
        return (path / "export.done").read_text() != generation
    except FileNotFoundError:
        return True


class ExportQueue:
    """One child, no in-memory backlog. Disk manifests survive crashes."""
    # Entire sweep, including lock acquisition. Two attempts fit inside the
    # trainer process-group timeout even if a filesystem stops responding.
    timeout_seconds = 1800

    def __init__(self, primary, backup):
        self.roots = primary, backup
        self.child = None
        self.failed = set()

    def wait(self):
        if self.child is None:
            return
        try:
            remaining = max(0, self.started + self.timeout_seconds - time.monotonic())
            rc = self.child.wait(timeout=remaining)
        except subprocess.TimeoutExpired:
            logger.error("EXPORT_TIMEOUT retained for retry %s", self.jobs)
            self.child.kill()
            try:
                rc = self.child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                # A kernel-blocked process can keep the lock after SIGKILL.
                # Never launch a competing exporter or block the rank forever.
                self.failed.update(self.jobs)
                self.child = None
                raise RuntimeError("EXPORT_TIMEOUT child could not be reaped")
        self.child = None
        logger.log(logging.ERROR if rc else logging.INFO,
                   "EXPORT_EXIT rc=%d elapsed=%.2fs", rc, time.monotonic() - self.started)
        if rc:
            for path in self.jobs:
                try:
                    if pending(path):
                        self.failed.add(path)
                    else:
                        self.failed.discard(path)
                except Exception:
                    self.failed.add(path)
                    logger.exception("EXPORT_STATUS_FAILED %s", path)
        else:
            self.failed.difference_update(self.jobs)

    def launch(self):
        self.wait()  # backpressure only on startup / checkpoint boundaries
        jobs = []
        for root in self.roots:
            try:
                if not root.exists():
                    continue
                _check_mount(root)
                state = root / "checkpoints/state"
                if not state.exists():
                    continue
                last = int((state / "latest").read_text().strip().removeprefix("step-"))
                for path in state.iterdir():
                    if not path.name.startswith("step-") or not path.name[5:].isdigit():
                        continue
                    if int(path.name[5:]) <= last and pending(path):
                        jobs.append(path)
            except FileNotFoundError:
                logger.warning("EXPORT_SCAN no published state at %s", root)
            except Exception:
                logger.exception("EXPORT_SCAN_FAILED %s", root)
                self.failed.add(root)
                continue
            self.failed.discard(root)
        if not jobs:
            return
        self.jobs = sorted(jobs, key=lambda path: int(path.name[5:]))
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                   OPENBLAS_NUM_THREADS="1", RAYON_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
        env.pop("SWANLAB_API_KEY", None)
        self.started = time.monotonic()
        logger.info("EXPORT_START %s", self.jobs)
        try:
            self.child = subprocess.Popen([sys.executable, "-B", "-u",
                str(Path(__file__).with_name("export_cpu.py")), *self.jobs], env=env)
        except OSError:
            self.failed.update(jobs)
            logger.exception("EXPORT_SPAWN_FAILED")

    def drain(self):
        self.wait()
        if self.failed:
            self.launch()
            self.wait()
        if self.failed:
            raise RuntimeError(f"EXPORT_FAILED retained snapshots for retry: {self.failed}")
