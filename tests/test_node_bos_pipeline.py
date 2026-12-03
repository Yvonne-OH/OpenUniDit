from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import queue
import threading
import time
from urllib.parse import urlsplit

from data.sdk.async_cache import BlockPrefetcher, new_cache, remove_cache
from data.sdk.node_cache import NodeCache
from data.sdk.node_download import NodeDownloadClient
from data.sdk.resilient import block_key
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
