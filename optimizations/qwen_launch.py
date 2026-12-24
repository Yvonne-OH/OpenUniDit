"""Submit a frozen Qwen lookahead on its existing CUDA stream."""

from concurrent.futures import ThreadPoolExecutor

import torch


class QwenLauncher:
    """A single host worker. Only prepared, rank-local text goes to it."""

    def __init__(self, device, stream, encoder, encode):
        self.device = device
        self.stream = stream
        self.encode = encode
        self.cache = getattr(encoder, "_giga_reference_graph_cache", None)
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="qwen-launch")

    def close(self):
        self.pool.shutdown(wait=True)

    def can_submit(self, tokens):
        if tokens is None:
            return False
        # Cold graph capture can synchronize the device. Keep that on the
        # training thread, outside concurrent backward and NCCL launches.
        if self.cache is None:
            return True
        batch, length = tokens[0].attention_mask.shape
        return self.cache.has_capture(batch, length)

    def submit(self, captions, cursor, tokens):
        return self.pool.submit(self._run, captions, cursor, tokens)

    def _run(self, captions, cursor, tokens):
        with torch.cuda.device(self.device), torch.cuda.stream(self.stream), torch.no_grad():
            return self.encode(captions, cursor, tokens)
