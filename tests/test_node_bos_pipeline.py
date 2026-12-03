import json
from pathlib import Path
import queue
import time

from data.sdk.async_cache import new_cache, remove_cache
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
