from pathlib import Path
from statistics import median, mean
import csv, re
base=Path(__file__).resolve().parent
runs={'s03':('4096',25,88.768071),'d02':('2048+2048',25,81.148066),'d03':('2048+2048',40,112.404092),'s04':('4096',40,138.148116),'w01':('2560+1536',40,109.720107),'t172':('2048+2048',40,'')}
summary=[]
detail=[]
for name,(layout,count,wall) in runs.items():
    s=(base/(name+'.log')).read_text(encoding='utf8',errors='replace')
    assert int((base/(name+'.status')).read_text())==0
    ranks=1+layout.count('+')
    bench={(int(i),int(r)):(float(a),float(b),float(t)) for r,i,a,b,t in re.findall(r'BENCH ([01]) (\d+) ([\d.]+) ([\d.]+) ([\d.]+)',s)}
    if name=='s03':
        data=list(map(float,re.findall(r'Iteration time:\s+([\d.]+)s',s)))
    else:
        data=[sum(bench[i,0][:2]) for i in range(count)]
    assert len(data)==count
    end=[]
    for i in range(count):
        pair=[bench.get((i,k),('','','')) for k in range(2)]
        end.append(max(x[2] for x in pair[:ranks]) if all(x[2] for x in pair[:ranks]) else None)
        gap=end[i]-end[i-1] if i and end[i] and end[i-1] else ''
        detail.append([name,i,int(i<5),data[i],*pair[0],*pair[1],gap])
    delta=[end[i]-end[i-1] for i in range(5,count)] if all(end) else []
    digests=re.findall(r'(?:SPEED_CHECK|^) ([01]) final ([a-f0-9]{64})',s,re.M)
    if ranks==2:
        assert {r for r,d in digests}=={'0','1'} and len(set(d for r,d in digests))==1
    for k in range(ranks):
        a=[v[0] for (i,r),v in bench.items() if i>=5 and r==k]
        if a:print(name,k,'collection',median(a))
    vals=data[5:];mid=median(vals);avg=mean(vals)
    total=float(re.findall(r'Total time:\s+([\d.]+)s',s)[-1]) if name=='s03' else sum(data)
    summary.append([name,layout,count,mid,avg,total,wall,98304/avg,mid*5000/60,avg*5000/60,median(delta) if delta else '',mean(delta) if delta else '',digests[0][1] if digests else '',0])
    print(name,*(round(x,4) if isinstance(x,float) else x for x in summary[-1][3:12]))
for fname,header,rows in [('summary','run,env_split,iterations,median_s,mean_s,loop_total_s,wall_s,samples_per_s,median_5000_min,mean_5000_min,median_interval_s,mean_interval_s,final_sha256,exit_code',summary),('iterations','run,iteration_0based,warmup,rank0_loop_s,rank0_collect_s,rank0_learn_s,rank0_clock_s,rank1_collect_s,rank1_learn_s,rank1_clock_s,global_interval_s',detail)]:
    with (base/(fname+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        out=csv.writer(f);out.writerow(header.split(','));out.writerows(rows)
