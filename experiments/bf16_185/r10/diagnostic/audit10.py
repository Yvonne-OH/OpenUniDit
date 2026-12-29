"""Read-only consistency check for the tenth replay. Only complete, adjacent ABBA groups score."""
from pathlib import Path
import math,json,sys,subprocess
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from prior5_185 import DIMS,check
from schedule10_185 import schedule,LONG,down,safe as ok

from locality6_185 import mapping_ok

def read_rows(root,partial):
    windows={}
    for f in (root/'logs').glob('result-*.jsonl'):
        for line in f.read_text().splitlines(keepends=True):
            if partial and not line.endswith('\n'):continue
            r=json.loads(line)
            w=windows.setdefault(r['seq'],{})
            check(f.name==f"result-{r['rank']}.jsonl" and r['rank'] not in w,'duplicate or mixed ranks')
            w[r['rank']]=r
    check(sorted(windows)==list(range(len(windows))),'non-contiguous windows')
    if windows and partial and len(windows[max(windows)])<16:windows.pop(max(windows))
    return windows

def audit(windows,refs,partial):
    if not windows and partial:return [],0
    devices={}
    capabilities={}
    probes={}
    buckets={}
    for i,row in windows.items():
        check(set(row)==set(range(16)),'rank count')
        for rank,x in row.items():
            k=DIMS.index((x['width'],x['height']))
            check(x['rank']==rank and x['seq']==i,'identity')
            cap=(x['shape_eligible'],x['planar_ok'])
            check(capabilities.setdefault(k,cap)==cap,'unstable kernel eligibility')
            dev=(x['clock_node'],x['smi_index'],int(x['affinity_phase']=='ready' and 16<=x['cpu_subset']<x['cpu_total']))
            check(devices.setdefault(rank,dev)==dev,'rank mapping changed')
    topo=mapping_ok(list(devices.values()))
    caps=[capabilities.get(k,(False,False)) for k in range(4)]
    records=[]
    plan=schedule(records,refs,[a for a,b in caps],local=topo,layout=[b for a,b in caps])
    step=0
    for i,row in sorted(windows.items()):
        item=next(plan,None)
        check(item is not None,'extra window')
        tag,k,bs,ac,pipe,mode,keep,project,shape,early,overlap,planar=item
        n=48 if tag in ('DA1','DB1','DB2','DA2') else 24
        step+=n+12
        for rank,x in row.items():
            check((x['tag'],DIMS.index((x['width'],x['height'])),x['bs'],x['ac'],x['pipe'],x['mode'],x['keep'],x['project'],x['shape_trial'],x['early'],x['overlap'],x['planar'])==item,'plan mismatch')
            check(x['updates']==x['ema']==step and len(x['steps'])==n and x['gas']*bs==4,'update mismatch')
            check(x['topology_approved']==topo and x['cpu_local']==(tag in ('NB1','NB2')) and x['planar']==planar,'trial isolation')
            if topo:check(type(x['numa_node']) is int and x['numa_node']>=0,'unknown locality')
            check(x['cpu_active']==(x['cpu_subset'] if x['cpu_local'] else x['cpu_total']),'wrong cpu mask')
            check(x['direction']==('down' if down(tag) else 'up') and x['down_parity']==[4,18],'parity or direction')
            check(x['mm_saved']==x['mm_reused']==x['mm_expected']==project*(n+12)*x['gas'],'projection reuse')
            if tag in ('layout_ref','ref'):buckets.setdefault((k,ac),x['comm_probe'])
            if tag!='base':check(buckets[k,ac]==x['comm_probe'],'bucket drift')
            check(x['shape_calls']==x['shape_expected']==((36+ac)*(n+12)*x['gas'] if shape else 0),'attention calls')
            check(x['shape_kind']==(('single' if bs==1 else 'tight') if shape else 'off'),'attention route')
            check(x['planar_calls']==x['planar_expected']==((36+ac)*(n+12)*x['gas'] if x['planar'] else 0),'layout calls')
            check(x['room']==row[0]['room'] and x['comm_probe']==row[0]['comm_probe'],'communication mismatch')
            check(not any(x[f] for f in ('ema_error','comm_bad','sample_bad','attn_bad','shape_bad','tail_bad','mm_bad','mismatch')),'numerical error')
            check(x['probes']==probes.setdefault((rank,k,bs),x['probes']) and len(x['probes'])==x['gas'],'replay changed')
            check(all(math.isfinite(x[f]) for f in ('seconds','allocated','free','sample_ratio','sample_error')),'nonfinite')
            check(x['posterior_error']==([0.] if pipe else []),'posterior')
            check(0<=x['sample_ratio']<=1 and math.isclose(sum(x['steps']),x['seconds']),'timing or tolerance')
        v=list(row.values())
        records.append(dict(seq=i,k=k,b=bs,tag=tag,keep=keep,project=project,ref=item[2:-2],planar=planar,comm=row[0]['comm_probe'],sec=max(x['seconds'] for x in v)/n,
                            overlap=overlap,room=row[0]['room'],peak=max(x['allocated'] for x in v),free=min(x['free'] for x in v),
                            retry=max(x['retries'] for x in v),fallback=max(x['fallbacks'] for x in v),mismatch=0,
                            tail=[max(t) for t in zip(*(x['steps'] for x in v),strict=True)]))
    if not partial:check(next(plan,None) is None,'incomplete schedule')
    return records,step

def score(records):
    for k,dims in enumerate(DIMS):
        rows={r['tag']:r for r in records if r['k']==k}
        if not rows:continue
        base=rows['base']['sec']
        for prefix,what in [('D','FFN_down')]:
            g=[rows.get(prefix+t) for t in ('A1','B1','B2','A2')]
            if not any(g):continue
            if not all(g) or not all(ok(x) for x in g):
                print('UNSCORED',dims,what,'incomplete' if not all(g) else 'excluded')
                continue
            check([r['seq'] for r in g]==list(range(g[0]['seq'],g[0]['seq']+4)),'pair adjacency')
            planar=g[0]['planar']
            up=g[0]['project']
            n=g[1]['project']
            check([r['project'] for r in g]==[up,n,n,up] and n>=max(up+1,2),'projection arms')
            check(all(r['overlap'] and r['planar']==planar and r['comm']==g[0]['comm'] and
                      r['ref'][:5]+r['ref'][6:]==g[0]['ref'][:5]+g[0]['ref'][6:] for r in g),'unpaired control')
            shape=g[0]['ref'][6]
            a,b,c,d=(r['sec'] for r in g)
            ref=(a+d)/2
            trial=(b+c)/2
            p95=lambda i,j:sorted(g[i]['tail']+g[j]['tail'])[math.ceil(.95*96)-1]
            yield dict(size=dims,trial=what,control='up' if up else 'FA3_only',layers=[up,n],shape_ab=[shape,g[1]["ref"][6]],planar=g[1]["planar"],overlap=g[1]['overlap'],won=b<a and c<d,
                       ips=64/trial,ref=64/ref,base=64/base,deltas=[a/b-1,d/c-1,ref/trial-1],
                       p95=[p95(0,3),p95(1,2)],min_free=min(g[1]['free'],g[2]['free']),control_free=min(g[0]['free'],g[3]['free']),
                       saved_minutes_M=[(s-trial)*1e6/(64*60) for s in (ref,base)])
if __name__=='__main__':
    check(sys.argv[1:] in ([],['--complete']),'options')
    partial=not sys.argv[1:]
    refs=json.loads((ROOT/'anchors.json').read_text())
    records,total=audit(read_rows(ROOT,partial),refs,partial)
    report=subprocess.run([sys.executable,'-B','summary.py'],cwd=ROOT,capture_output=True,text=True,timeout=60)
    check(report.returncode==0 and 'EXCLUDED_' not in report.stdout.replace('EXCLUDED_LIMIT','LIMIT'),'independent summary')
    if not partial:check(f'complete {len(records)} ranks {16*len(records)} updates {total}\n' in report.stdout,'totals')
    print('VALIDATED',len(records),total)
    for r in score(records):print(json.dumps(r))
