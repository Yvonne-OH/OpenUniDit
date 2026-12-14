import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import queue
import threading
import time
from urllib.parse import urlsplit
from unittest.mock import MagicMock, Mock

from data.sdk.async_cache import BlockPrefetcher, _range_fetch, new_cache, remove_cache
from data.sdk.bos import BosReadError
from data.sdk.node_cache import NodeCache
from data.sdk.node_download import NodeDownloadClient
from data.sdk.resilient import _read_cached_image, adjacent_ranges, block_key
from test_bos_optional import MixedDataset, Tests


class NodePipeline(Tests):
    def setUp(self):
        super().setUp()
        self.cfg['async_prefetch']['node_shared_cache'] = True

    def test_exact_image_range_decodes_both_captions_with_one_get(self):
        class PairedCaptions(MixedDataset):
            def bos_prefetch_specs(self, indices):
                return [self.spec for index in indices if index in self.bos]

        self.cfg['async_prefetch']['read_range'] = 'image'
        # The containing extent would exceed the cache and the HTTP fixture's
        # content range. Both caption records point to one smaller image.
        spec = dict(self.spec, block_size=len(self.blob)*3)
        stream = self.stream(PairedCaptions(self.cfg, spec, pfs=8, bos=2))
        deadline = time.monotonic()+10
        while stream._bos_queue.empty() and time.monotonic() < deadline:
            time.sleep(.01)
        self.assertFalse(stream._bos_queue.empty(), stream._bos_error)
        values = [sample for batch in self.drain(stream) for sample in batch['values']]
        self.assertEqual(sorted(values), list(range(10)))
        self.assertEqual(self.network['calls'], 1)
        self.assertEqual(stream.summary()['unconsumed_bos_batches'], 0)

    def test_block_range_serves_multiple_images_and_batches_with_one_get(self):
        class SameTar(MixedDataset):
            def bos_prefetch_specs(self, indices):
                return [specs[index % len(specs)] for index in indices if index in self.bos]

        midpoint = len(self.blob) // 2
        ranges = ((0, self.blob[:midpoint]), (midpoint, self.blob[midpoint:]))
        specs = [dict(self.spec, offset=offset, size=len(payload),
                      sha256=hashlib.sha256(payload).hexdigest()) for offset, payload in ranges]
        self.cfg['async_prefetch']['read_range'] = 'block'
        stream = self.stream(SameTar(self.cfg, self.spec, pfs=8, bos=4))
        deadline = time.monotonic() + 10
        while stream._bos_queue.qsize() < 2 and time.monotonic() < deadline:
            time.sleep(.01)
        self.assertEqual(stream._bos_queue.qsize(), 2, stream._bos_error)
        values = [sample for batch in self.drain(stream) for sample in batch['values']]
        self.assertEqual(sorted(values), list(range(12)))
        self.assertEqual(self.network['calls'], 1)
        self.assertEqual(stream.summary()['unconsumed_bos_batches'], 0)

    def test_cached_decode_reads_only_the_selected_image(self):
        payload = b'selected image'
        prefix = b'previous image'
        blob = prefix + payload + b'following image'
        block = Mock(wraps=io.BytesIO(blob))
        path = MagicMock()
        path.open.return_value.__enter__.return_value = block
        spec = dict(block_offset=4096, block_size=len(blob), offset=4096 + len(prefix),
                    size=len(payload), sha256=hashlib.sha256(payload).hexdigest())
        self.assertEqual(_read_cached_image(path, spec), payload)
        block.seek.assert_called_once_with(len(prefix))
        block.read.assert_called_once_with(len(payload))
        with self.assertRaises(BosReadError):
            _read_cached_image(path, dict(spec, sha256='0' * 64))

    def test_node_coalesces_ranges_across_ranks_and_isolates_bad_sha(self):
        root = Path(self.cfg['cache_dir'])
        root.mkdir()
        runtime = dict(self.cfg, node_cache_dir=str(root / 'shared-v1'),
                       node_cache_bytes=4 * len(self.blob), concurrency_per_node=2)
        runtime['async_prefetch'] = dict(runtime['async_prefetch'], read_range='image', coalesce_ranges=True)
        cache = NodeCache(runtime)
        owners = [new_cache(root, rank) for rank in range(2)]
        clients = [NodeDownloadClient(owner, 2) for owner, _ in owners]
        midpoint = len(self.blob) // 2
        specs = []
        for index, (owner, _) in enumerate(owners):
            start, end = (0, midpoint) if index == 0 else (midpoint, len(self.blob))
            specs.append(dict(self.spec, offset=start, size=end - start, block_offset=start,
                              block_size=end - start, runtime=dict(runtime, cache_dir=str(owner)),
                              sha256=hashlib.sha256(self.blob[start:end]).hexdigest() if index == 0 else '0' * 64))
        try:
            for (owner, _), client, spec in zip(owners, clients, specs):
                self.assertTrue(cache.reserve(owner, {block_key(spec): spec['block_size']}))
                client.submit(spec)
            replies = {}
            deadline = time.monotonic() + 12
            while len(replies) < len(clients) and time.monotonic() < deadline:
                for index, client in enumerate(clients):
                    if index not in replies:
                        try:
                            replies[index] = client.poll()
                        except queue.Empty:
                            continue
                time.sleep(.01)
            self.assertEqual(replies, {0: [True, None, None], 1: [False, 'ImageHashMismatch', None]})
            self.assertEqual(self.network['calls'], 1)
            self.assertTrue((owners[0][0] / (block_key(specs[0]) + '.block')).is_file())
            self.assertFalse((owners[1][0] / (block_key(specs[1]) + '.block')).exists())
        finally:
            for client, (owner, fd) in zip(clients, owners):
                client.close()
                remove_cache(owner, fd)

    def test_coalesced_416_falls_back_to_exact_ranges(self):
        cache = Mock()
        first = dict(self.spec, block_offset=0, block_size=3)
        second = dict(self.spec, block_offset=5, block_size=3)
        cache.fetch.side_effect = [BosReadError('HTTPError', 416), b'abc', BosReadError('HTTPError', 416)]
        fetch = _range_fetch(cache, [first, second])
        self.assertEqual(fetch(first, 100), b'abc')
        with self.assertRaises(BosReadError) as error:
            fetch(second, 100)
        self.assertEqual(error.exception.status_code, 416)
        self.assertEqual([(c.args[0]['block_offset'], c.args[0]['block_size'])
                          for c in cache.fetch.call_args_list], [(0, 8), (0, 3), (5, 3)])

    def test_coalesced_403_does_not_retry_each_image(self):
        cache = Mock()
        first = dict(self.spec, block_offset=0, block_size=3)
        second = dict(self.spec, block_offset=5, block_size=3)
        cache.fetch.side_effect = BosReadError('AccessDenied', 403)
        fetch = _range_fetch(cache, [first, second])
        for spec in (first, second):
            with self.assertRaises(BosReadError) as error:
                fetch(spec, 100)
            self.assertEqual(error.exception.status_code, 403)
        cache.fetch.assert_called_once()

    def test_coalescing_obeys_gap_and_http_range_limit(self):
        runtime = {'connection': {'max_range_bytes': 128 * 2**10}}
        first = dict(self.spec, runtime=runtime, block_offset=0, block_size=64 * 2**10)
        second = dict(first, block_offset=64 * 2**10)
        third = dict(first, block_offset=128 * 2**10)
        fourth = dict(first, block_offset=256 * 2**10 + 1)
        self.assertEqual(list(adjacent_ranges([fourth, second, third, first])),
                         [[first, second], [third], [fourth]])

    def test_node_pool_is_shared_and_deduplicates_requests(self):
        root = Path(self.cfg['cache_dir'])
        root.mkdir()
        runtime = dict(self.cfg, node_cache_dir=str(root / 'shared-v1'),
                       node_cache_bytes=4*len(self.blob), concurrency_per_node=2)
        cache = NodeCache(runtime)
        owners = [new_cache(root, i) for i in range(4)]
        clients = [NodeDownloadClient(owner, 2) for owner, _ in owners]
        specs = [dict(self.spec, key=f'{i//2}.tar', runtime=dict(runtime, cache_dir=str(owner)))
                 for i, (owner, _) in enumerate(owners)]
        self.network['delay'] = .3
        try:
            for (owner, _), client, spec in zip(owners, clients, specs):
                self.assertTrue(cache.reserve(owner, {block_key(spec): len(self.blob)}))
                client.submit(spec)
            replies = {}
            deadline = time.monotonic()+12
            while len(replies) < len(clients) and time.monotonic() < deadline:
                for index, client in enumerate(clients):
                    if index in replies:
                        continue
                    try:
                        replies[index] = client.poll()
                    except queue.Empty:
                        continue
                time.sleep(.01)
            self.assertEqual(replies, {index: [True, None, None] for index in range(4)})
            self.assertEqual(self.network['calls'], 2)
            events = [json.loads(line) for line in (root / 'events.jsonl').read_text().splitlines()]
            self.assertEqual([(event['concurrency']) for event in events
                              if event['event'] == 'node_scheduler_started'], [2])
        finally:
            for client, (owner, fd) in zip(clients, owners):
                client.close()
                remove_cache(owner, fd)


    def test_eight_rank_prefetchers_reach_32_simultaneous_http_requests(self):
        class Server(ThreadingHTTPServer):
            request_queue_size = 64

        blob = self.blob
        count = {"active": 0, "peak": 0, "calls": 0}
        lock = threading.Lock()
        ready = threading.Event()

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                with lock:
                    count["active"] += 1
                    count["calls"] += 1
                    count["peak"] = max(count["peak"], count["active"])
                    if count["active"] == 32:
                        ready.set()
                try:
                    if not ready.wait(15):
                        self.send_error(503)
                        return
                    self.send_response(206)
                    self.send_header("Content-Length", str(len(blob)))
                    self.send_header("Content-Range", f"bytes 0-{len(blob)-1}/{len(blob)}")
                    self.end_headers()
                    self.wfile.write(blob)
                finally:
                    with lock:
                        count["active"] -= 1

        server = Server(("0.0.0.0", 0), Handler)
        background = threading.Thread(target=server.serve_forever, daemon=True)
        background.start()
        root = Path(self.cfg["cache_dir"])
        root.mkdir()
        host = urlsplit(self.cfg["connection"]["endpoint"]).hostname
        runtime = dict(
            self.cfg, node_cache_dir=str(root / "shared-v1"), node_download_service=True,
            concurrency_per_node=32, node_download_slots=4, node_cache_bytes=64*len(blob),
            cache_bytes=6*len(blob), sample_deadline_seconds=30, retry_budget_seconds=25,
        )
        runtime["connection"] = dict(self.cfg["connection"],
                                     endpoint=f"http://{host}:{server.server_port}", timeout=20)
        owners = [new_cache(root, rank) for rank in range(8)]
        prefetchers = [BlockPrefetcher(dict(runtime, cache_dir=str(owner)), {})
                       for owner, _ in owners]
        stripes = set()
        try:
            for rank, prefetcher in enumerate(prefetchers):
                specs = []
                for number in range(400):
                    spec = dict(self.spec, key=f"{rank}-{number}.tar")
                    stripe = block_key(spec)[:3]
                    if stripe not in stripes:
                        stripes.add(stripe)
                        specs.append(spec)
                    if len(specs) == 6:
                        break
                self.assertEqual(len(specs), 6)
                self.assertTrue(prefetcher.admit((0, 0), specs))
            deadline = time.monotonic()+28
            while time.monotonic() < deadline and not all(p.ready((0, 0)) for p in prefetchers):
                for p in prefetchers:
                    p.poll()
                time.sleep(.01)
            self.assertTrue(all(p.ready((0, 0)) for p in prefetchers), count)
            self.assertEqual(count["peak"], 32)
            self.assertEqual(count["calls"], 48)
            for p in prefetchers:
                self.assertEqual(p.stats["peak_download_inflight"], 4)
                p.release((0, 0))
            events = [json.loads(line) for line in (root / "events.jsonl").read_text().splitlines()]
            self.assertEqual(sum(v["event"] == "node_scheduler_started" for v in events), 1)
            self.assertEqual(max(v["active"] for v in events if v["event"] == "node_scheduler_peak"), 32)
        finally:
            ready.set()
            for prefetcher, (owner, fd) in zip(prefetchers, owners):
                prefetcher.close()
                remove_cache(owner, fd)
            server.shutdown()
            server.server_close()
            background.join(timeout=2)
