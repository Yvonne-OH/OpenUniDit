"""Tune native ZeRO-2 gradient overlap on completed updates, independently by image shape."""
import math
import statistics
import time

BASE = 256_000_000
SMALL = 134_217_728


def validate(options, zero):
    if not (options == dict(baseline_elements=BASE, candidate_elements=SMALL,
                            abba_steps_per_leg=12, min_gain=.01, max_p95_regression=.02)
            and zero['reduce_bucket_size'] == BASE and zero['reduce_scatter'] is False
            and zero['overlap_comm'] is False):
        raise ValueError("unexpected ZeRO-2 communication options")


def summarize(samples):
    def p95(seq):
        return sorted(seq)[math.ceil(.95*len(seq))-1]
    bwd = [statistics.median(x[0] for x in leg) for leg in samples]
    base = samples[0]+samples[3]
    trial = samples[1]+samples[2]
    return dict(ab=bwd[0]/bwd[1]-1, ba=bwd[3]/bwd[2]-1,
                p95=p95([x[0] for x in trial])/p95([x[0] for x in base])-1,
                step=statistics.median(x[1] for x in base)/statistics.median(x[1] for x in trial)-1)


class Trial:
    """A/B/B/A ordinary training updates; never re-run or skip an update."""
    def __init__(self, opts):
        self.opts=opts
        self.warmed=set()
        self.legs=[[] for _ in range(4)]
        self.leg=0
        self.decision=None
        self.report=None

    def candidate(self):
        return self.decision if self.decision is not None else self.leg in (1,2)

    def add(self, bwd, wall, *, check, fallback, free, peak):
        if self.decision is not None:
            return
        trial=self.candidate()
        if fallback or free<6 or peak>69 or not (0<bwd<math.inf and 0<wall<math.inf):
            self.decision=False
            self.report=dict(safety_revert=True)
            return
        self.warmed.add(trial)
        if check:
            return
        self.legs[self.leg].append((bwd,wall))
        if len(self.legs[self.leg]) < self.opts['abba_steps_per_leg']:
            return
        self.leg+=1
        if self.leg==2:
            a,b=self.legs[:2]
            if statistics.median(x[0] for x in b)>1.1*statistics.median(x[0] for x in a):
                self.decision=False
                self.report=dict(slow_revert=True)
        if self.leg==4:
            r=self.report=summarize(self.legs)
            self.decision=(min(r['ab'],r['ba']) >= self.opts['min_gain']
                           and r['p95'] <= self.opts['max_p95_regression'] and r['step'] >= 0)


class Comm:
    def __init__(self, cfg, zero, cuda, log, rank):
        self.opts=cfg['fast_185']['communication']
        validate(self.opts,cfg['distributed']['zero_optimization'])
        if max(p.numel() for g in zero.bit16_groups for p in g) > SMALL:
            raise ValueError("extra-large gradient outside validated path")
        self.base_only=set(cfg['fast_185'].get('comm_base_only',()))
        self.trials={}
        self.cuda,self.log,self.rank=cuda,log,rank

    def choose(self, name, keep, hd, enabled, step):
        self.key=(name,keep)
        self.trial=self.trials.setdefault(self.key,Trial(self.opts)) if enabled and name not in self.base_only else None
        self.candidate=bool(self.trial and self.trial.candidate())
        self.overlap=enabled and (hd or self.candidate)
        self.size=SMALL if hd and self.candidate else BASE
        self.check=bool(self.trial and self.candidate not in self.trial.warmed)
        self.testing=bool(self.trial and self.trial.decision is None)
        self.timing=self.testing or step%50==0
        self.sample=step%50==0 or self.check
        self.bwd=[]
        self.reductions=[]
        self.started=time.perf_counter()
        return self.overlap,self.size,self.check

    def stamp(self, series):
        event=self.cuda.Event(enable_timing=True)
        event.record()
        series.append(event)

    def begin_backward(self):
        if self.timing:
            self.stamp(self.bwd)

    def end_backward(self):
        if self.timing:
            self.stamp(self.bwd)

    def reduction(self):
        if self.sample:
            self.stamp(self.reductions)

    def values(self):
        # Called after train_giga_exp's metric all_reduce + host read. No new barrier.
        def elapsed(events):
            if len(events)%2:
                raise RuntimeError("unmatched CUDA event")
            return sum(a.elapsed_time(b) for a,b in zip(events[::2],events[1::2]))
        return [elapsed(self.bwd),1000*(time.perf_counter()-self.started),elapsed(self.reductions)]

    def finish(self, step, maxima, check, fallback, free, peak, calls, elements):
        bwd,wall,comm=maxima
        if self.testing:
            self.trial.add(bwd,wall,check=check,fallback=fallback,free=free,peak=peak)
            if self.trial.decision is not None and self.rank==0:
                self.log.info("COMM6 decision shape=%s keep=%d trial_won=%s stats=%s",
                              *self.key,self.trial.decision,self.trial.report)
        if self.rank==0 and (self.timing or check):
            self.log.info("COMM6 step=%d shape=%s keep=%d overlap=%s bucket=%d trial=%s check=%s "
                          "backward_ms=%.2f compute_window_ms=%.2f sampled_ar_ms=%.2f calls=%d elements=%d",
                          step,*self.key,self.overlap,self.size,self.candidate,check,
                          bwd,wall,comm if self.sample else -1.,calls,elements)
