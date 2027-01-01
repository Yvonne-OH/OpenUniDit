from pathlib import Path
import math,json,statistics
from collections import defaultdict
groups=defaultdict(dict)
root=Path(__file__).resolve().parent
for f in sorted((root/'logs').glob('result-*.jsonl')):
    for line in f.read_text().splitlines():
        if not line.strip(): continue
        try:d=json.loads(line)
        except json.JSONDecodeError: print("partial line",f.name);continue
        key=d['seq']
        assert d['rank'] not in groups[key],(f.name,key)
        groups[key][d['rank']]=d
print('seq tag size bs gas ac pipe n ips p95 peak_alloc reserved min_free retry fb graphs max_vae_ms max_fwd_ms max_bwd_ms max_opt_ms checks probes mode selective prefetch_kind keep saved_per_rank reused_per_rank project mm_saved mm_reused tail_saved tail_reused')
baselines={}
comp=defaultdict(dict)
last_ema=0
for idx,rs in sorted(groups.items()):
    if set(rs)!=set(range(16)):print('PARTIAL',idx,len(rs));continue
    v=list(rs.values())
    d=max(v,key=lambda r:r['seconds'])
    n=len(d['steps'])
    tag=d['tag']
    from proof24 import verify24
    for x in v:verify24(x)
    assert all(x['gc13']['trial'] is (tag in ('Fprobe','FB1','FB2')) for x in v)
    shape_trial=d['shape_trial']
    early=d['early']
    shape_pair=tag in ('SA1','SB1','SB2','SA2')
    numa=tag in ('NA1','NB1','NB2','NA2')
    layout=tag in ("QA1","QA2","QB1","QB2")
    trade=tag in ('Tref','Tprobe','TA1','TB1','TB2','TA2')
    projection=tag in ('layout_ref','ref','overlap','Dref','Dprobe','DA1','DB1','DB2','DA2')
    stream_trial=tag in ('Fctrl','Fprobe','FA1','FB1','FB2','FA2')
    if stream_trial:
        from plan24 import variant as variant24
        assert d['overlap'] and not early and shape_trial==(d['width']==2048)
        assert all(x['direction']==('down' if d['width']==1920 and d['project'] else 'up') and x['down_parity']==[4,18] for x in v)
        assert all(x['reduction_priority']==0 and x['vec_arm']==variant24(tag,2 if x['width']==1920 else 3) and x['qk_active']==(x['vec_arm']!='original') and x['qk_calls']==((36+x['ac'])*(n+12)*x['gas'] if x['qk_active'] else 0) for x in v)
        projection=True
        size_suffix='-GC24'
        tag='overlap' if tag in ('Fprobe','Fctrl') else tag[1:]
    elif projection:
        assert d['direction']==('down' if tag in ('Dref','Dprobe','DB1','DB2') else 'up')
        assert d['overlap']==(tag in ('overlap','Dprobe','DA1','DB1','DB2','DA2'))
        assert all(x['direction']==d['direction'] and x['down_parity']==[4,18] for x in v)
        size_suffix='-DOWN'
        tag={'layout_ref':'ref','Dref':'ref','Dprobe':'overlap'}.get(tag,tag[1:] if tag.startswith('D') else tag)
    elif trade:
        layers=5 if tag in ('TA1','TA2') else 7
        assert (d['width'],d['height'],d['bs'],d['ac'],d['pipe'],d['mode'],d['keep'],d['project'],early,shape_trial)==(1920,1088,1,layers,2,'remat',layers,0,False,False)
        assert d['planar'] and d['overlap']==(tag in ('Tprobe','TB1','TB2'))
        size_suffix='-AC7'
        tag={'Tref':'ref','Tprobe':'overlap'}.get(tag,tag[1:])
    elif tag in ('Rref','Rprobe','RA1','RA2','RB1','RB2'):
        high=d['width']==2048
        selected=(24 if high else 5)+int(tag in ('Rref','Rprobe','RB1','RB2'))
        assert (d['width'],d['height'],d['bs'],d['ac'],d['pipe'],d['mode'],d['keep'],d['project'],early,shape_trial)==(
            (2048,2048,1,selected,2,'tail',selected,3,False,True) if high else (1920,1088,1,selected,2,'remat',selected,0,False,False))
        size_suffix='-AC25' if high else '-AC6'
        tag={'Rref':'ref','Rprobe':'overlap'}.get(tag,tag[1:])
    elif shape_pair:
        assert d['shape_eligible']
        size_suffix='-FA3'
        tag=tag[1:]
    elif numa:
        assert d['topology_approved'] and (d['width'],d['height']) in ((1280,720),(1024,1024),(1920,1088),(2048,2048))
        size_suffix='-NUMA'
        tag=tag[1:]
    elif layout:
        assert d['planar_ok']
        size_suffix='-QKV'
        tag=tag[1:]
    else:size_suffix=''
    assert n==(48 if tag in ('A1','A2','B1','B2') else 24)
    assert tag in ('base','ref','overlap','A1','A2','B1','B2')
    if not (numa or layout or shape_pair or projection):assert d['overlap']==(tag in ('overlap','B1','B2'))
    if d['topology_approved']:
        assert {(x['clock_node'],x['smi_index']) for x in v}=={(i,j) for i in range(2) for j in range(8)}
        assert all(x['affinity_phase']=='ready' and 16<=x['cpu_subset']<x['cpu_total'] for x in v)
    assert not (early and shape_trial)
    for x in v:
        assert all(d[q]==x[q] for q in ('overlap','early','shape_trial','comm_probe','room','comm_expected','topology_approved','planar_ok','planar'))
        if shape_pair or numa or trade or projection:
            assert not x['planar'] or x['planar_ok']
        else:assert x['planar']==(layout and tag.startswith('B'))
        assert x['planar_calls']==x['planar_expected']==((36+x['ac'])*(n+12)*x['gas'] if x['planar'] else 0)
        assert x['cpu_local']==(numa and tag.startswith('B'))
        assert (16<=x['cpu_active']<x['cpu_total']) if x['cpu_local'] else (x['cpu_active']==x['cpu_total']>0)
        if x['cpu_local']:assert x['cpu_active']==x['cpu_subset']
        assert x['producer_calls']>0
        if x['overlap'] or x['room']:assert x['foreign_streams']==0
        assert not (x['comm_bad'] or x['sample_bad'] or x['ema_error'])
        assert 0<=x['sample_ratio']<=1 and math.isfinite(x['sample_error'])
        assert math.isfinite(x['comm_probe_ms']) and x['comm_probe_ms']>=0
        assert x['sample_count']>0 and x['comm_micro']==(n+12)*x['gas']
        assert x['comm_calls']==len(x['comm_probe'])*x['comm_micro']>0
        assert x['comm_elements']==x['comm_expected']==sum(a for a,b in x['comm_probe'])*x['comm_micro']>0
        assert all(math.isfinite(val) for triple in x['probes'] for val in triple)
    print("COMM",idx,tag,"overlap",d['overlap'],"calls/rank",d['comm_calls'],"elements/rank",d['comm_elements'],
          "probe_ms_median",round(statistics.median(x['comm_probe_ms'] for x in v),3),
          "sample_max_error",max(x['sample_error'] for x in v),"min_free_safe",d['room'])
    if early:
        assert (d['width'],d['height'],d['bs'],d['ac'],d['pipe'],d['mode'],d['keep'],d['project'])==(1280,720,2,6,1,'tail',6,0)
    assert all(x['early_count']==(n+11 if early else 0) for x in v)
    for x in v:
        assert all(d[q]==x[q] for q in ('width','height','tag','bs','gas','ac','pipe','ema','mode','selective','updates','keep','project'))
        assert x['prefetch_kind']==('sync','vae','h2d')[int(x['pipe'])]
        assert x['ema']==x['updates'] and x['bs']*x['gas']==4 and len(x['steps'])==n and all(math.isfinite(t) and t>0 for t in x['steps'])
        assert math.isclose(sum(x['steps']),x['seconds']) and len(x['loss'])==len(x['grad'])==n
        assert all(math.isfinite(t) for t in x['loss']+x['grad'])
        assert not x['pipe'] or (x['posterior_error']==[0] and x['prefetch']==(n+11)*x['gas'])
    retain_ok=True
    mm_ok=True
    shape_ok=True
    tail_ok=True
    for x in v:
        keys=sorted(round(i*36/x['ac']) for i in range(x['ac']))
        expected=x['keep']*x['gas']*(n+12)
        retain_ok &= (0<=x['keep']<=x['ac'] and keys[:x['keep']]==x['keep_ids']
                      and not x['attn_bad'] and x['attn_saved']==x['attn_reused']==x['attn_expected']==expected)
        tail=(36-x['ac'])*x['gas']*(n+12) if x['mode']=='remat' else 0
        tail_ok &= (x['selective']==(0 if x['mode']=='none' else 36-x['ac']) and
                    not x['tail_bad'] and x['tail_saved']==x['tail_reused']==x['tail_expected']==tail)
        shape_expected=(36+x['ac'])*(n+12)*x['gas'] if shape_trial else 0
        shape_kind=('single' if x['bs']==1 else 'tight') if shape_trial else 'off'
        shape_ok &= (x['shape_kind']==shape_kind and not x['shape_bad'] and
                     x['shape_expected']==x['shape_calls']==shape_expected)
        if shape_trial:shape_ok &= bool(x['shape_eligible'])
        if shape_trial:
            visual={1280:3600,1024:4096,1920:8160,2048:16384}[x['width']]
            shape_ok &= (visual<=x['shape_min']<=x['shape_max']<=visual+2048)
        mm=x['project']*x['gas']*(n+12)
        mm_ok &= (0<=x['project']<=x['keep'] and x['projection_ids']==x['keep_ids'][:x['project']]
                  and not x['mm_bad'] and x['mm_saved']==x['mm_reused']==x['mm_expected']==mm)
    size=str(d['width'])+'x'+str(d['height'])
    key=(size,d['bs'])
    if key not in baselines:baselines[key]=rs
    probes=sum(1 for r,x in rs.items() if len(x['probes'])==x['gas'] and key in baselines and x['probes']==baselines[key][r]['probes'])
    worst=[max(step) for step in zip(*(r['steps'] for r in v))]
    p95=sorted(worst)[math.ceil(n*.95)-1]
    ips=64*n/d['seconds']
    if d['ema']!=last_ema+n+12:raise ValueError('non-contiguous update count')
    last_ema=d['ema']
    print(idx,d['tag'],size,d['bs'],d['gas'],d['ac'],int(d['pipe']),n,round(ips,4),round(p95,4),round(max(x['allocated'] for x in v),3),round(max(x['reserved'] for x in v),3),round(min(x['free'] for x in v),3),sum(x['retries'] for x in v),sum(x['fallbacks'] for x in v),max(x['cache_stats']['graphs'] for x in v),*[round(max(x[m] for x in v),1) for m in ('vae_ms','fwd_ms','bwd_ms','opt_ms')],sum(len(x['posterior_error']) for x in v),probes,d['mode'],d['selective'],d['prefetch_kind'],d['keep'],d['attn_saved'],d['attn_reused'],d['project'],d['mm_saved'],d['mm_reused'],d['tail_saved'],d['tail_reused'])
    if not shape_ok:
        print('EXCLUDED_SHAPE',idx,size,tag)
        continue
    if not tail_ok:
        print('EXCLUDED_TAIL',idx,size,tag)
        continue
    if not mm_ok:
        print('EXCLUDED_PROJECTION',idx,size,tag)
        continue
    if not retain_ok:
        print('EXCLUDED_ATTENTION',idx,size,tag)
        continue
    if probes!=16 or any(x['mismatch'] for x in v):
        print('EXCLUDED_PROBE',idx,size,tag)
        continue
    size+=size_suffix
    if tag in ('A1','A2','B1','B2'):
        if any(x.get('gc13',{}).get('fallback',False) or x['free']<5 or x['allocated']>71 or x['retries'] or x['fallbacks'] for x in v):
            print('EXCLUDED_LIMIT',idx,size,tag)
            continue
        if tag in comp[size]:raise ValueError('duplicate paired window')
        comp[size][tag]=(max(x['seconds'] for x in v),d['bs'],d['ac'],d['pipe'],d['mode'],d['keep'],d['project'],probes,worst,idx,early,shape_trial,d['comm_probe'],d['overlap'] if (numa or layout or shape_pair or projection) else None,d['planar'] if (shape_pair or numa or projection) else None)
print('complete',sum(len(v)==16 for v in groups.values()),'ranks',sum(len(v) for v in groups.values()),'updates',last_ema)
for size,results in comp.items():
    if len(results)!=4: continue
    a,b,c,e=[results[t] for t in ('A1','B1','B2','A2')]
    if size.endswith('-GC24'):
        assert a[1:7]==e[1:7]==b[1:7]==c[1:7] and a[10:]==b[10:]==c[10:]==e[10:]
        assert a[13] and a[14] in (True,False)
    elif size.endswith('-DOWN'):
        assert a[1:7]==e[1:7] and b[1:7]==c[1:7]
        assert a[1:6]==b[1:6] and b[6]>a[6] and a[10:]==b[10:]==c[10:]==e[10:]
        assert a[13] and a[14] in (True,False)
    elif size.endswith('-P0'):
        assert a[1:7]==e[1:7]==(1,24,2,'tail',24,3)
        assert b[1:7]==c[1:7]==(1,24,2,'tail',24,0)
        assert a[10:]==e[10:] and b[10:]==c[10:] and a[10:13]==b[10:13]
        assert a[14]==b[14] and a[13]!=a[14] and b[13]
    elif size.endswith('-AC7'):
        assert a[1:7]==e[1:7]==(1,5,2,'remat',5,0)
        assert b[1:7]==c[1:7]==(1,7,2,'remat',7,0)
        assert a[10:]==e[10:] and b[10:]==c[10:]
        assert sum(t[0] for t in a[12])==sum(t[0] for t in b[12])
    elif size.endswith(('-AC6','-AC25')):
        high=size.endswith('-AC25')
        assert a[1:7]==e[1:7]==((1,24,2,'tail',24,3) if high else (1,5,2,'remat',5,0))
        assert b[1:7]==c[1:7]==((1,25,2,'tail',25,3) if high else (1,6,2,'remat',6,0))
        assert a[10:]==e[10:] and b[10:]==c[10:]
        assert sum(t[0] for t in a[12])==sum(t[0] for t in b[12])
    elif size.endswith('-FA3'):
        assert a[11]==e[11] and b[11]==c[11] and a[11]!=b[11]
        assert all(x[1:7]==a[1:7] and x[10]==a[10] and x[12:]==a[12:] for x in (b,c,e))
    else:assert all(x[1:7]==a[1:7] and x[10:]==a[10:] for x in (b,c,e))
    assert [x[9] for x in (a,b,c,e)]==list(range(a[9],a[9]+4))
    print('PAIR',size,'ref(bs,ac,pipe,mode,keep,project)',a[1:7],(('fa3_default' if a[11] else 'fa3_compact') if size.endswith('-FA3') else 'cpu_local' if size.endswith('-NUMA') else 'planar_qkv' if size.endswith('-QKV') else 'FFN_down' if size.endswith('-DOWN') else 'P0_overlap' if size.endswith('-P0') else 'AC25_overlap' if size.endswith('-AC25') else 'AC7_overlap' if size.endswith('-AC7') else 'AC6_overlap' if size.endswith('-AC6') else 'gen2_aligned24' if size.endswith('-GC24') else 'overlap_on'),b[1:7],'early',a[10],'shape',a[11],'A/B',round(6144/(a[0]+e[0]),4),round(6144/(b[0]+c[0]),4),'deltas%',*[round(100*(x/y-1),3) for x,y in [(a[0],b[0]),(e[0],c[0]),(a[0]+e[0],b[0]+c[0])]],'probe_min',min(x[7] for x in (a,b,c,e)))
    def p95(x,y):
        t=sorted(x[8]+y[8])
        return round(t[math.ceil(.95*len(t))-1],5)
    print('PAIRED_STATS',size,'p95',p95(a,e),p95(b,c),'min_saved_per_M',round(((a[0]+e[0])-(b[0]+c[0]))*1e6/(6144*60),3))

    # Report target margins independently on both repetitions; never round into a pass.
    target={"1280x720":50,"1920x1088":25,"2048x2048":10}.get(size.split("-")[0])
    if target:
        for arm,x,y in (("A",a,e),("B",b,c)):
            speed=6144/(x[0]+y[0])
            print("GOAL",size,arm,"target",target,"ips",round(speed,5),
                  "both_above",all(3072/r[0]>target for r in (x,y)),
                  "need_pct",round(max(0,target/speed-1)*100,3),
                  "save_ms_per_update",round(max(0,64/speed-64/target)*1000,2))
