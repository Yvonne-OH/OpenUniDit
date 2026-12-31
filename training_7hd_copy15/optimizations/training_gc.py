"""Optional process-local GC scheduling at synchronized optimizer boundaries."""
import gc
import os
import time


def _rss_mib():
    # RssAnon excludes file-backed dataset mmaps and shared memory.
    rss = anon = -1
    try:
        with open("/proc/self/status") as stream:
            for line in stream:
                if line.startswith("VmRSS:"):
                    rss = int(line.split()[1]) // 1024
                elif line.startswith("RssAnon:"):
                    anon = int(line.split()[1]) // 1024
    except (OSError, ValueError, IndexError):
        pass
    return rss, anon


class TrainingGC:
    """Schedule only cyclic GC. Do not flush CUDA or change reference counting."""

    def __init__(self, interval):
        if type(interval) is not int or interval < 0:
            raise ValueError("training.manual_gc_interval must be a nonnegative integer")
        self.interval = interval
        self.active = False

    def start(self, step, rank, logger, device):
        if not self.interval:
            return
        self.rank, self.logger, self.device = rank, logger, device
        self.was_enabled = gc.isenabled()
        self.active = True
        if self.was_enabled and hasattr(os, "register_at_fork"):
            os.register_at_fork(after_in_child=self.close)
        gc.disable()
        self._record(step, "start")

    def after_update(self, step):
        if not self.active:
            return
        if step % self.interval == 0:
            self._record(step, "before")
            start = time.monotonic()
            reclaimed = gc.collect(2)
            elapsed = (time.monotonic() - start) * 1000
            self._record(step, "after", elapsed, reclaimed)
        elif step % 20 == 0:
            self._record(step, "sample")

    def _record(self, step, phase, elapsed=0.0, reclaimed=0):
        rss, anon = _rss_mib()
        allocated = reserved = -1
        if self.device.type == "cuda":
            import torch
            allocated = torch.cuda.memory_allocated(self.device) // 2**20
            reserved = torch.cuda.memory_reserved(self.device) // 2**20
        self.logger.info(
            "TRAIN_GC step=%d rank=%d phase=%s interval=%d auto=%d rss_mib=%d "
            "anon_mib=%d allocated_mib=%d reserved_mib=%d elapsed_ms=%.2f collected=%d",
            step, self.rank, phase, self.interval, gc.isenabled(), rss, anon,
            allocated, reserved, elapsed, reclaimed,
        )

    def close(self):
        if self.active:
            self.active = False
            if self.was_enabled:
                gc.enable()
