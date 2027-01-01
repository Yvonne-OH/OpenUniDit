"""One selected CPU plan in flight, joined before Qwen dispatch.

The trainer lends its tokenizer exclusively to this worker between start and
finish. All current text is already encoded. Qwen accepts prepared tokens
only and the previous submission has joined. Validation runs outside this
interval. Never run two HF calls concurrently (padding/truncation mutate).
"""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter_ns, time_ns


def _plan(parts, prompts, encode, order):
    start = perf_counter_ns()
    prepared = iter(prompts)

    def tokenize(captions, cursor):
        expected, values = next(prepared)
        if cursor != expected:
            raise RuntimeError("CFG cursor changed")
        return encode(*values)

    plan = order(parts, None, tokenize)
    return plan, start, perf_counter_ns()


class CpuPlan:
    def __init__(self):
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="cpu-plan")
        self.future = None
        self.raw = None

    def close(self):
        # On a foreground exception preserve its traceback, drain any running
        # tokenizer and drop references. Normal finish propagates worker errors.
        self.pool.shutdown(wait=True, cancel_futures=True)
        self.future = self.raw = None

    def start(self, policy, fetch, draw, encode, order, step, row):
        if self.future is not None:
            raise RuntimeError("unconsumed CPU plan")
        wall = time_ns()
        begin = perf_counter_ns()
        raw = fetch(0)
        fetched = perf_counter_ns()
        parts = policy.split_request(raw)
        prompts = [(cursor, draw(batch["captions"], cursor)) for batch, cursor in parts]
        submitted = perf_counter_ns()
        self.future = self.pool.submit(_plan, parts, prompts, encode, order)
        self.raw = raw
        self.stats = None
        if row is not None:
            self.stats = row["cpu_plan"] = dict(
                target_step=step+1, target_bucket=policy.pending_name,
                target_gas=len(parts), start_ns=wall,
                fetch_ms=(fetched-begin)/1e6, split_cfg_ms=(submitted-fetched)/1e6,
                submit_ms=(perf_counter_ns()-submitted)/1e6)
        self.submitted = submitted

    def finish(self):
        join = perf_counter_ns()
        future, raw = self.future, self.raw
        self.future = self.raw = None
        plan, start, end = future.result()
        if self.stats is not None:
            self.stats.update(queue_ms=(start-self.submitted)/1e6,
                              tokenize_sort_ms=(end-start)/1e6,
                              before_join_ms=(join-self.submitted)/1e6,
                              join_ms=(perf_counter_ns()-join)/1e6)
        return deque([raw]), plan, (plan[0].batch, plan[0].cursor)
