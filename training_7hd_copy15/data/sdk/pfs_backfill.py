"""Same-rank batch permutations in a checkpoint interval. Dispatcher thread only."""
from collections import deque
import time


class BucketBackfill:
    def __init__(self, stream):
        opts = stream.options
        cursor = stream.cursor
        self.period = stream.training_cfg['checkpointing_steps']
        self.scan = opts['pfs_scan_batches']
        wait = opts['pfs_wait_ms']
        self.order = stream.sampler.order
        self.records = stream.data.records
        self.fit = getattr(stream.data,'reserve185',None) is not None
        self.cached = stream.data.large_images.rows if self.fit else {}
        if (cursor.epoch or cursor.ranges or stream._background_poll or
                not opts.get('fixed_quota_node_download') or not opts.get('decode_window') or
                opts.get('mode') != 'fixed_quota' or len(self.order) != cursor.length or
                not all(type(i) is int and i > 0 for i in (wait,self.scan,self.period)) or
                self.scan > 2048 or stream.training_cfg.get('max_epochs') != 1):
            raise ValueError('backfill requires one fixed contiguous cached plan')
        self.wait = wait / 1000.
        self.schemes = self.records._store.uri_schemes
        self.reserve = deque()
        self.held = set()
        self.waiting = None
        self.checked = None
        self.start = cursor.frontier
        self.cursor = cursor

    def pull(self, source):
        if not self.reserve:
            return next(source)
        return self.reserve.popleft()

    def reap(self, prefetch, pending):
        # Far-away requests keep the original retries and in-flight slots.
        # Drop their pins once complete; normal admission can hit node cache.
        for tag in tuple(self.held):
            # A deferred pin must never prevent an earlier, not-yet-admitted
            # request from entering the rank's byte budget, even in the near window.
            admitted = (pending and tag[1] <= pending[-1][0][1] and
                        all(not specs or t in prefetch.requests
                            for t,_,specs in pending if t[1] < tag[1]))
            if admitted:
                self.held.remove(tag)
            elif prefetch.ready(tag):
                try:
                    prefetch.release(tag)
                except TimeoutError:
                    continue
                self.held.remove(tag)

    @staticmethod
    def retag(request, tag):
        if len(request) != 4 or any(row[:2] != request[0][:2] for row in request):
            raise ValueError('expected a complete four-image request')
        return [(*tag, row[2]) for row in request]

    def distant(self, dispatcher, pending, end, bucket):
        # Only materialize sampler indices. Do not expand the network or decode window.
        first = pending[-1][0][1]+1
        if first >= end or len(self.held) >= 2:
            return None
        while len(self.reserve) < end-first:
            req = next(dispatcher.requests, None)
            if req is None or req[0][:2] != (0, first+len(self.reserve)):
                raise ValueError('non-contiguous backfill plan')
            self.reserve.append(req)
        for j, req in enumerate(self.reserve):
            if first+j >= end:
                break
            if self.order[first+j] != bucket:
                continue
            ids = [row[2] for row in req]
            if any(int(i) in self.cached for i in ids):continue
            if all(self.schemes[int(s)] == 'tar' for s in self.records.read_source_ids(ids)):
                if not dispatcher.specs_fn(ids):
                    return j
        return None

    def try_swap(self, dispatcher, pending):
        tag, req, specs = pending[0]
        start = tag[1]
        pre = dispatcher.prefetcher
        # Only a real foreground stall. Do not burn reserves during startup.
        if (start < self.start+dispatcher.decode_window or
                start > self.cursor.frontier+1 or tag not in pre.requests):
            return
        now = time.monotonic()
        if self.waiting != tag:
            self.waiting = tag
            self.since = now
            return
        if now-self.since < self.wait:
            return
        end = min(len(self.order), (start//self.period+1)*self.period, start+1+self.scan)
        bucket = self.order[start]
        nearby = [i for i,(other,_,_) in enumerate(pending) if i and
                  other[1] < end and self.order[other[1]] == bucket]
        hit = next((i for i in nearby if not pending[i][2]), None)
        far = None
        if hit is None and self.checked != tag:
            self.checked = tag
            far = self.distant(dispatcher, pending, end, bucket)
        if hit is None and far is None:
            hit = next((i for i in nearby if pre.ready(pending[i][0])), None)
            if hit is None:
                return
        if far is not None:
            donor = self.reserve[far]
            other, other_specs = donor[0][:2], []
        else:
            other, donor, other_specs = pending[hit]
        if (other[0] != tag[0] or not start < other[1] < end or
                self.order[other[1]] != bucket or bool(other_specs) != (other in pre.requests)):
            raise ValueError('invalid backfill pair')
        hold = far is not None or any(sp and t not in pre.requests for t,_,sp in pending[:hit])
        if hold and len(self.held) >= 2:
            return
        head = self.retag(donor, tag)
        later = self.retag(req, other)
        # No job for either tag has entered a decoder yet. Reservations are
        # keyed by tag, download slots by block. No duplicate pin or download.
        pins = pre.requests.pop(tag)
        if other_specs:
            pre.requests[tag] = pre.requests.pop(other)
        pre.requests[other] = pins
        pending[0] = (tag, head, other_specs)
        if hold:
            self.held.add(other)
        if far is not None:
            self.reserve[far] = later
        else:
            pending[hit] = (other, later, specs)
        stats = dispatcher.stats
        stats['ready_bos_swaps' if other_specs else 'pfs_swaps'] += 1
        stats['last_swap_from'] = start+1
        stats['last_swap_to'] = other[1]+1
