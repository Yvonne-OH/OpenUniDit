"""Per-rank data and slow-step telemetry without extra synchronization."""
from contextlib import contextmanager
import json
import time


def _qsize(q):
    try:
        return q.qsize() if q is not None else None
    except (AttributeError, NotImplementedError, OSError):
        return None


def buffer_state(stream):
    optional = getattr(stream, 'optional_bos', False)
    primary = getattr(stream, '_pfs_stream', None) if optional else stream
    secondary = getattr(stream, '_bos_stream', None) if optional else stream
    iterator = getattr(primary, 'iterator', None)
    dispatcher = getattr(secondary, '_dispatcher', None)
    stats = dict(dispatcher.stats) if dispatcher is not None else {}
    prefetch = getattr(dispatcher, 'prefetcher', None)
    plan = getattr(secondary, '_epoch_plan', None)
    download = dict(prefetch.stats) if prefetch is not None else {}
    return {
        'pfs_warm_batches': len(getattr(primary, '_warm_buffer', ())),
        'pfs_worker_queue_batches_approx': _qsize(getattr(iterator, '_data_queue', None)),
        'pfs_outstanding_tasks': getattr(iterator, '_tasks_outstanding', None),
        'bos_decoded_queue_batches': _qsize(getattr(stream, '_bos_queue', None)),
        'bos_decoded_queue_capacity': getattr(getattr(stream, '_bos_queue', None), 'maxsize', None),
        'bos_decoded_pending_batches': int(getattr(stream, '_bos_pending', None) is not None) if optional else None,
        'bos_plan_state': getattr(plan, 'state', None),
        'bos_dispatch_pending_batches': stats.get('pending_batches'),
        'bos_ready_blocks': stats.get('ready_blocks'),
        'bos_reserved_mib': round(stats['reserved_bytes']/2**20, 2) if 'reserved_bytes' in stats else None,
        'bos_cache_capacity_mib': round(prefetch.limit/2**20, 2) if prefetch is not None else None,
        'bos_download_scheduler': ('node' if getattr(prefetch, 'runtime', {}).get('node_download_service') else 'rank') if prefetch is not None else None,
        'bos_admission_busy_total': download.get('admission_busy', 0),
        'bos_release_busy_total': stats.get('release_busy', 0),
        'bos_download_active': bool(prefetch.active is not None) if prefetch is not None else None,
        'bos_retry_rounds_total': download.get('retry_rounds', 0),
        'bos_completed_block_bytes_total': download.get('completed_block_bytes', 0) if prefetch is not None else None,
        'pfs_remaining_batches': getattr(stream, '_pfs_remaining', None),
        'bos_remaining_batches': getattr(stream, '_bos_remaining', None),
        'bos_background_error': getattr(stream, '_bos_error', None),
    }


class DataStepInfo:
    def __init__(self, config, rank, logger, stream, clock=time.monotonic, device=None):
        self.enabled = bool(config.get('enabled', False))
        self.rank, self.logger, self.stream, self.clock = rank, logger, stream, clock
        self.device = device if getattr(device, 'type', None) == 'cuda' else None
        mode = config.get('async_prefetch', {}).get('mode', 'pfs_backed') if config.get('async_prefetch', {}).get('enabled') else 'synchronous'
        logger.info('========== BOS DATA %s | rank=%d mode=%s sources=%d caption_mode=%s ==========',
                    'ENABLED' if self.enabled else 'DISABLED', rank, mode if self.enabled else 'PFS_ONLY',
                    len(config.get('sources', ())) if self.enabled else 0, config.get('caption_mode', 'long'))
        if self.enabled:
            logger.info('DATA_IO units: per-rank samples/s and logical encoded MiB/s over update wall time; '
                        'BOS cache_fill is completed block bytes, NOT wire bandwidth; queue sizes approximate; null=unavailable. '
                        'Counts describe completed training windows, not prefetched examples; each caption counts as a sample.')

    def begin(self):
        if self.enabled:
            self.start = self.clock()
            self.before = buffer_state(self.stream)['bos_completed_block_bytes_total']
            self._phase_cpu = {}
            self._phase_events = []
            self._fetch_read = self._fetch_sync = 0.
            self._micro_shapes = []

    def record_fetch(self, wall, read):
        if self.enabled:
            self._fetch_read += read
            self._fetch_sync += max(0., wall - read)

    def record_shape(self, pixels, padded_text_tokens):
        if self.enabled:
            self._micro_shapes.append([list(pixels.shape), int(padded_text_tokens)])

    @contextmanager
    def phase(self, name, gpu=True):
        if not self.enabled:
            yield
            return
        started = time.perf_counter()
        if gpu and self.device is not None:
            import torch
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
        else:
            start = end = None
        try:
            yield
        finally:
            if end is not None:
                end.record()
                self._phase_events.append((name, start, end))
            self._phase_cpu[name] = self._phase_cpu.get(name, 0.) + time.perf_counter() - started

    def _log_slow(self, step, elapsed, result):
        # The training loop already waits for reduced loss via .tolist().
        # A phase that is still outstanding is reported without waiting on it.
        gpu_ms = {}
        pending = {}
        for name, start, end in self._phase_events:
            if end.query():
                gpu_ms[name] = gpu_ms.get(name, 0.) + start.elapsed_time(end)
            else:
                pending[name] = pending.get(name, 0) + 1
        values = dict(step=step, rank=self.rank, wall_s=round(elapsed, 4),
                      fetch_read_s=round(self._fetch_read, 4), fetch_sync_s=round(self._fetch_sync, 4),
                      cpu_ms={k: round(v*1000, 2) for k, v in self._phase_cpu.items()},
                      gpu_ms={k: round(v, 2) for k, v in gpu_ms.items()}, gpu_events_pending=pending,
                      micro_shapes=self._micro_shapes, bos_samples=result['bos_samples'],
                      pfs_samples=result['pfs_samples'], bos_plan_state=result['bos_plan_state'])
        self.logger.info('SLOW_STEP step=%d rank=%d %s', step, self.rank, json.dumps(values, sort_keys=True))

    def end(self, step, window):
        if not self.enabled:
            return None
        elapsed = max(self.clock()-self.start, 1e-9)
        counts = dict(pfs=0, bos=0, unknown=0)
        sizes = dict(pfs=0, bos=0)
        unknown_bytes = dict(pfs=0, bos=0)
        padding_batches = 0
        for batch, _ in window:
            if batch.get('_optional_bos_padding'):
                padding_batches += 1
                continue
            paths = batch.get('image_paths')
            if paths is None:
                paths = [x.get('image_path') for x in batch.get('sample_metadata', ())]
            n = len(batch['pixel_values'])
            for i in range(n):
                path = paths[i] if i < len(paths) else None
                lane = 'bos' if isinstance(path, str) and path.startswith('bostar://') else 'pfs' if isinstance(path, str) else 'unknown'
                counts[lane] += 1
                if lane == 'unknown':
                    continue
                try:
                    if not path.startswith(('tar://', 'bostar://')):
                        raise ValueError('not a TAR byte range')
                    sizes[lane] += int(path.rsplit('/', 1)[-1].split(':')[1])
                except (ValueError, IndexError):
                    unknown_bytes[lane] += 1
        state = buffer_state(self.stream)
        completed = state.pop('bos_completed_block_bytes_total')
        result = dict(step=step, rank=self.rank, scope='rank_local', update_wall_s=round(elapsed, 4),
                      pfs_samples=counts['pfs'], bos_samples=counts['bos'], unknown_source_samples=counts['unknown'],
                      bos_tail_padding_batches=padding_batches,
                      pfs_samples_s=round(counts['pfs']/elapsed, 2), bos_samples_s=round(counts['bos']/elapsed, 2),
                      pfs_logical_mib_s=round(sizes['pfs']/2**20/elapsed, 3) if not unknown_bytes['pfs'] else None,
                      bos_logical_mib_s=round(sizes['bos']/2**20/elapsed, 3) if not unknown_bytes['bos'] else None,
                      bos_cache_fill_mib_s=(round(max(0, completed-self.before)/2**20/elapsed, 3)
                                            if completed is not None and self.before is not None else None),
                      **state)
        self.logger.info('DATA_IO step=%d rank=%d BOS=ENABLED %s', step, self.rank, json.dumps(result, sort_keys=True))
        if elapsed >= 5.:
            self._log_slow(step, elapsed, result)
        return result
