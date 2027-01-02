"""Training console summaries and per-rank telemetry without extra synchronization."""
from contextlib import contextmanager
from itertools import zip_longest
import json
import math
import os
import time
from typing import NamedTuple


DATA_SOURCES = ('pfs', 'bos', 'unknown')
QUEUE_METRICS = (
    'bos_ready_samples','pfs_ready_samples','unknown_ready_samples',
    'bos_ready_capacity','pfs_ready_capacity',
    'mixed_decoded_capacity', 'mixed_decoded_batches',
    'pfs_worker_queue_batches_approx',
    'bos_decoded_queue_batches',
    'bos_decoded_queue_capacity',
    'bos_decoded_pending_batches',
)
RECOVERY_METRICS = ('bos_deferred_batches_total', 'bos_producer_restarts_total', 'bos_degraded_ranks')
RANK0_CACHE_METRICS = (
    'bos_cache_fill_mib_s',
    'bos_reserved_mib',
    'bos_cache_capacity_mib',
    'bos_retry_rounds_total',
    'bos_recovery_wait_s',
)


class WindowConsumption(NamedTuple):
    counts: dict
    sizes: dict
    unknown_bytes: dict
    padding_batches: int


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
    switch = getattr(stream, 'switch', None)
    split=switch is not None and hasattr(switch.items,'credits')
    download = dict(prefetch.stats) if prefetch is not None else {}
    return {
        'mixed_decoded_capacity': getattr(switch,'decoded_cap',None),
        'mixed_decoded_batches': sum(switch.items.samples)//4 if split else (sum(not entry[2] for entry in switch.items.values()) if switch is not None else None),
        'bos_ready_samples':switch.items.samples[0] if split else None,
        'pfs_ready_samples':switch.items.samples[1] if split else None,
        'unknown_ready_samples':0 if split else None,
        'ready_samples_per_batch':4 if split else None,
        'bos_ready_capacity':switch.items.credits.capacity[0]//4 if split else None,
        'pfs_ready_capacity':switch.items.credits.capacity[1]//4 if split else None,
        'common_ready_at_vote': getattr(switch,'common_ready',None),
        'native_pending': int(switch.native is not None) if switch is not None else None,
        'pfs_warm_batches': len(getattr(primary, '_warm_buffer', ())),
        'pfs_worker_queue_batches_approx': _qsize(getattr(iterator, '_data_queue', None)),
        'pfs_outstanding_tasks': getattr(iterator, '_tasks_outstanding', None),
        'bos_decoded_queue_batches': _qsize(getattr(stream, '_bos_queue', None)),
        'bos_decoded_queue_capacity': getattr(getattr(stream, '_bos_queue', None), 'maxsize', None),
        'bos_decoded_pending_batches': int(getattr(stream, '_bos_pending', None) is not None) if optional else None,
        'bos_plan_state': getattr(plan, 'state', None),
        'bos_dispatch_pending_batches': stats.get('pending_batches'),
        'bos_ready_blocks': stats.get('ready_blocks'),
        'pfs_backfill_batches_total': stats.get('pfs_swaps', 0),
        'bos_ready_swaps_total': stats.get('ready_bos_swaps', 0),
        'backfill_last_pair': [stats.get('last_swap_from'), stats.get('last_swap_to')],
        'bos_reserved_mib': round(stats['reserved_bytes']/2**20, 2) if 'reserved_bytes' in stats else None,
        'bos_cache_capacity_mib': round(prefetch.limit/2**20, 2) if prefetch is not None else None,
        'bos_download_scheduler': ('node' if getattr(prefetch, 'runtime', {}).get('node_download_service') else 'rank') if prefetch is not None else None,
        'bos_admission_busy_total': download.get('admission_busy', 0),
        'bos_release_busy_total': stats.get('release_busy', 0),
        'bos_download_active': bool(prefetch.active is not None) if prefetch is not None else None,
        'bos_download_inflight': len(getattr(prefetch, 'inflight', {})) if prefetch is not None else None,
        'bos_download_slots': getattr(prefetch, 'download_slots', None),
        'bos_retry_rounds_total': download.get('retry_rounds', 0),
        'bos_completed_block_bytes_total': download.get('completed_block_bytes', 0) if prefetch is not None else None,
        'pfs_remaining_batches': getattr(stream, '_pfs_remaining', None),
        'bos_remaining_batches': getattr(stream, '_bos_remaining', None),
        'bos_background_error': getattr(stream, '_bos_error', None),
        'bos_download_error': getattr(prefetch, 'last_failure', None),
        'bos_deferred_batches_total': getattr(stream, '_bos_deferred', 0),
        'bos_producer_restarts_total': getattr(stream, '_bos_restarts', 0),
        'bos_recovery_wait_s': max(0., getattr(stream, '_bos_retry_at', 0.) - time.monotonic()),
    }


def data_console_color(stream):
    """Use the launcher's terminal detection when the worker runs behind tee."""
    setting = os.environ.get('GIGA_DATA_COLOR', 'auto').lower()
    if 'NO_COLOR' in os.environ or setting == 'never':
        return False
    return setting == 'always' or (stream.isatty() and os.environ.get('TERM') != 'dumb')


def _format_value(value, spec):
    return '—' if value is None else format(value, spec)


def _meter(used, capacity, width=6):
    if used is None or capacity is None or capacity <= 0:
        return '—'
    filled = min(width, max(0, round(width * used / capacity)))
    return f"{'█' * filled}{'░' * (width - filled)} {used}/{capacity}"



def _paint(text, code, color):
    return f'\x1b[{code}m{text}\x1b[0m' if color else text


def _training_lines(step, total, loss, lr, sigma_mean, samples_per_s, color):
    fraction = min(1., max(0., step / total)) if total > 0 else 0.
    width = 12
    full, partial = divmod(round(fraction * width * 8), 8)
    partial_block = '▏▎▍▌▋▊▉'[partial - 1] if partial else ''
    filled = '█' * full + partial_block
    track = _paint(filled, '1;36', color) + _paint('░' * (width - len(filled)), '90', color)
    header = _paint('🚂 训练进度', '1;36', color)
    progress = _paint(f'{step:,}/{total:,}', '1;36', color)
    throughput = _paint(f"{_format_value(samples_per_s, '.1f')} 样本/s", '1;32', color)
    objective = _paint(f'{loss:.6f}', '1;32', color)
    rate = _paint(f'{lr:.2e}', '1;35', color)
    sigma = _paint(f'{sigma_mean:.5f}', '1;34', color)
    return (
        f'{header}  {progress}  {track}  {fraction:.2%}',
        f'🎯 Loss {objective} · 🔧 LR {rate} · 🌡️ σ 均值 {sigma} · {throughput}',

    )


def _sigma_lines(payload, color):
    """Format only the global sigma buckets for the interactive console."""
    if not payload:
        return []
    updates = int(payload['diagnostics/window_updates'])
    samples = int(payload['diagnostics/samples'])
    nonfinite = int(payload['diagnostics/nonfinite_samples'])
    title = _paint('🧪 Sigma 诊断', '1;35', color)
    health = _paint(f'非有限 {nonfinite:,}', '1;33' if nonfinite else '32', color)
    lines = [f'{title} · 最近 {updates:,} 步 · {samples:,} 样本 · {health}']

    prefix = 'diagnostics/all/sigma_'
    buckets = sorted(key.removesuffix('/samples') for key in payload
                     if key.startswith(prefix) and key.endswith('/samples'))
    if not buckets:
        return lines

    def columns(interval, count, loss):
        return f'{interval:<9}  {count:>7}  {loss:>15}'

    header = columns('σ', 'n', 'Loss μ ± std')
    lines.append(f'{header}   │   {header}')
    rows = []
    for key in buckets:
        interval = key.removeprefix(prefix).replace('-', '–', 1)
        count = int(payload[f'{key}/samples'])
        mean = payload.get(f'{key}/loss_mean')
        std = payload.get(f'{key}/loss_std')
        loss = _format_value(mean, '.4f')
        if mean is not None and std is not None:
            loss += f' ± {std:.4f}'
        rows.append(columns(interval, f'{count:,}', loss))
    half = (len(rows)+1)//2
    for left, right in zip_longest(rows[:half], rows[half:]):
        lines.append(f'{left}   │   {right}' if right is not None else left)
    return lines


def log_training_step(logger, rank, step, total, *, loss, lr, sigma_mean, data_hash,
                      samples_per_s, display=None, color=False, sigma_payload=None):
    """Keep reproducible per-rank records and show the reduced metrics once."""
    logger.info(
        "rank=%d step=%d loss=%.6f data=%s lr=%.3e time=%s sigma_mean=%.5f",
        rank, step, loss, data_hash, lr, time.strftime("%H:%M:%S"), sigma_mean,
        extra={"file_only": True},
    )
    if rank == 0 and display is not None:
        lines = _training_lines(step, total, loss, lr, sigma_mean, samples_per_s, color)
        display('\n'.join((*lines, *_sigma_lines(sigma_payload, color))))


def data_supply_metrics(state, total_steps):
    """Export the panel's numeric metrics with their original rank scope."""
    if state is None:
        return {}
    keys = {'update_wall_s': 'update_wall_s'}
    for source in DATA_SOURCES:
        for period in ('step', 'run'):
            key = f'global_{period}_{source}_samples'
            keys[key] = key
    for source in ('pfs', 'bos'):
        for unit in ('samples_s', 'logical_mib_s'):
            key = f'global_{source}_{unit}'
            keys[key] = key
    for metric in (*QUEUE_METRICS, *RECOVERY_METRICS):
        key = f'global_{metric}'
        keys[key] = key
    keys.update({key: f'{key}_rank0' for key in RANK0_CACHE_METRICS})
    metrics = {}
    for key, label in keys.items():
        value = state.get(key)
        if type(value) in (int, float) and math.isfinite(value):
            metrics[f'data_supply/{label}'] = value
    if total_steps > 0:
        metrics['train/planned_steps'] = total_steps
        metrics['train/progress_fraction'] = state['step'] / total_steps
    return metrics


def format_data_panel(state, *, total, loss, lr, sigma_mean, samples_per_s, samples_seen,
                      color=False, sigma_payload=None):
    """Show global consumption and queue totals with the local downloader status."""
    def paint(text, code):
        return _paint(text, code, color)

    def lane(name):
        return (f"{state[f'global_step_{name}_samples']:,} 样本 · "
                f"{state[f'global_{name}_samples_s']:.2f} 样本/s · "
                f"{_format_value(state[f'global_{name}_logical_mib_s'], '.2f')} MiB/s")

    wall = state['update_wall_s']
    duration = paint(f'{wall:.2f} 秒/步', '1;33' if wall >= 5. else '1;36')
    pfs_queue = _format_value(state['global_pfs_worker_queue_batches_approx'], ',d')
    if pfs_queue != '—':
        pfs_queue = f'≈{pfs_queue} 批'
    pfs_label = paint('🟩 PFS · 全局', '1;32')
    bos_label = paint('🟦 BOS · 全局', '1;34')
    ready_count = state['global_bos_decoded_queue_batches']
    ready = _meter(ready_count, state['global_bos_decoded_queue_capacity'])
    pending = state['global_bos_decoded_pending_batches']
    staged = f' + {pending:,} 批待取' if pending else ''
    bos_queue = paint(ready, '1;34' if ready_count else '90')

    plan = state['bos_plan_state']
    scheduler = state['bos_download_scheduler']
    if state.get('bos_recovery_wait_s', 0.) > 0:
        status = paint(f"⚠️ PFS 保底 · BOS {state['bos_recovery_wait_s']:.0f}s 后重试", '1;33')
    elif state['bos_background_error'] or plan == 'failed':
        status = paint('⚠️ BOS 后台故障 · PFS 保底', '1;33')
    elif plan in {'building', 'waiting'}:
        status = '🛠 生成采样计划' if plan == 'building' else '🛠 等待节点计划'
    elif state.get('bos_download_error'):
        status = paint('↻ BOS 补货重试 · PFS 保底', '33')
    elif state['bos_download_active']:
        status = '☁️ 节点补货中' if scheduler == 'node' else '☁️ BOS 补货中'
    elif state['bos_samples'] or state['bos_decoded_queue_batches'] or pending:
        status = '✓ BOS 已供数'
    elif scheduler:
        status = '○ 等待 BOS 数据'
    else:
        status = '○ BOS 已启用'

    fill = _format_value(state['bos_cache_fill_mib_s'], '.2f')
    reserved = _format_value(state['bos_reserved_mib'], ',.0f')
    capacity = _format_value(state['bos_cache_capacity_mib'], ',.0f')
    retries = state['bos_retry_rounds_total']
    retry_label = paint(f'↻ {retries:,} 次重试', '33' if retries else '90')
    deferred = state.get('global_bos_deferred_batches_total', 0)
    if deferred:
        retry_label += f' · 全局推迟 {deferred:,} 批'
    degraded = state.get('global_bos_degraded_ranks', 0)
    if degraded:
        retry_label += f' · {degraded:,} rank 重试中'
    progress, metrics = _training_lines(state['step'], total, loss, lr, sigma_mean, samples_per_s, color)
    unknown_step = state['global_step_unknown_samples']
    unknown_run = state['global_run_unknown_samples']
    unknown_now = f' · 本步来源未知 {unknown_step:,}' if unknown_step else ''
    unknown_total = f' · 来源未知 {unknown_run:,}' if unknown_run else ''
    pfs_total = paint(f"PFS {state['global_run_pfs_samples']:,}", '1;32')
    bos_total = paint(f"BOS {state['global_run_bos_samples']:,}", '1;34')
    lines = [
        f"╭─ {progress} · {duration}",
        f"│ {metrics}",
        f"│ {pfs_label}  {lane('pfs')}  │ 取数后队列 {pfs_queue}",
        f"│ {bos_label}  {lane('bos')}  │ 取数后就绪 {bos_queue}{staged}",
        f"│ 🧮 本次启动累计  {pfs_total} · {bos_total}{unknown_total} 样本",
        f"│ 🌐 全程已训练 {samples_seen:,} 样本{unknown_now}",
        f"│ 📦 rank 0 缓存填充 {fill} MiB/s · 预留 {reserved} MiB · 容量上限 {capacity} MiB",
    ]
    diagnostics = _sigma_lines(sigma_payload, color)
    if diagnostics:
        lines.append(f"├─ {diagnostics[0]}")
        lines.extend(f"│  {line}" for line in diagnostics[1:])
    lines.append(f"╰─ rank 0 · {status} · {retry_label}")
    return '\n'.join(lines)


class DataStepInfo:
    def __init__(self, config, rank, logger, stream, clock=time.monotonic, device=None):
        self.enabled = bool(config.get('enabled', False))
        self.rank, self.logger, self.stream, self.clock = rank, logger, stream, clock
        self.device = device if getattr(device, 'type', None) == 'cuda' else None
        self.run_samples = dict.fromkeys(DATA_SOURCES, 0)
        mode = config.get('async_prefetch', {}).get('mode', 'pfs_backed') if config.get('async_prefetch', {}).get('enabled') else 'synchronous'
        logger.info('========== BOS DATA %s | rank=%d mode=%s sources=%d caption_mode=%s ==========',
                    'ENABLED' if self.enabled else 'DISABLED', rank, mode if self.enabled else 'PFS_ONLY',
                    len(config.get('sources', ())) if self.enabled else 0, config.get('caption_mode', 'long'),
                    extra={'file_only': rank != 0})
        if self.enabled:
            logger.info('DATA_IO units: sample and logical encoded MiB rates over update wall time; global fields sum all ranks. '
                        'BOS cache_fill is completed block bytes, NOT wire bandwidth; queue sizes approximate; null=unavailable. '
                        'Counts describe completed training windows, not prefetched examples; each caption counts as a sample.',
                        extra={'file_only': True})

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
        if getattr(self, 'fetch_trace', None):
            values['fetch_trace'] = self.fetch_trace
        self.logger.info('SLOW_STEP step=%d rank=%d %s', step, self.rank, json.dumps(values, sort_keys=True),
                         extra={'file_only': True})

    def measure_window(self, window):
        if not self.enabled:
            return None
        counts = dict.fromkeys(DATA_SOURCES, 0)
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
        return WindowConsumption(counts, sizes, unknown_bytes, padding_batches)

    def reduction_input(self, window_io):
        if window_io is None:
            return None
        values = {f'step_{source}_samples': window_io.counts[source] for source in DATA_SOURCES}
        for source in ('pfs', 'bos'):
            values[f'{source}_logical_mib'] = window_io.sizes[source] / 2**20
            values[f'{source}_unknown_size'] = window_io.unknown_bytes[source]
        # Sample queue depth right after fetching the training window. Mark
        # unavailable queues explicitly so partial rank data never looks global.
        state = buffer_state(self.stream)
        for key in QUEUE_METRICS:
            value = state[key]
            values[key] = value or 0
            values[f'{key}_unavailable'] = int(value is None)
        values.update({key: state[key] for key in RECOVERY_METRICS[:-1]})
        values['bos_degraded_ranks'] = int(bool(state['bos_download_error'] or state['bos_background_error']))
        return values

    def end(self, step, window_io, *, global_totals=None):
        if window_io is None:
            return None
        counts, sizes, unknown_bytes, padding_batches = window_io
        elapsed = max(self.clock()-self.start, 1e-9)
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
        if global_totals is not None:
            for source in DATA_SOURCES:
                count = int(global_totals[f'step_{source}_samples'])
                self.run_samples[source] += count
                result[f'global_step_{source}_samples'] = count
                result[f'global_run_{source}_samples'] = self.run_samples[source]
            for source in ('pfs', 'bos'):
                result[f'global_{source}_samples_s'] = round(result[f'global_step_{source}_samples']/elapsed, 2)
                mib = global_totals[f'{source}_logical_mib']
                result[f'global_{source}_logical_mib_s'] = (
                    None if global_totals[f'{source}_unknown_size'] else round(mib/elapsed, 3)
                )
            for key in QUEUE_METRICS:
                result[f'global_{key}'] = None if global_totals[f'{key}_unavailable'] else int(global_totals[key])
            for key in RECOVERY_METRICS:
                result[f'global_{key}'] = int(global_totals.get(key, 0))
        self.logger.info('DATA_IO step=%d rank=%d BOS=ENABLED %s', step, self.rank, json.dumps(result, sort_keys=True),
                         extra={'file_only': True})
        if elapsed >= 5.:
            self._log_slow(step, elapsed, result)
        return result
