from pathlib import Path
import json, csv, re, sys, io, tarfile, statistics, hashlib
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parents[1]/'tmp'))
from amp_speed_ssh import remote
run=root/'run'
remote_dir='~/WMZ/amp_ball_20261222'
cmd=f'''set -e
cd {remote_dir}
grep -qx 0 ball4096_20261222_145807.status
tar czf - ball4096_20261222_145807.log ball4096_20261222_145807.status logs/rsl_rl/g1_punch_hit/*145807/model_5000.pt check5000/ball_*json check5000/run.log eval_final.sh'''
if '--download' in sys.argv:
    res=remote('205',cmd,capture=True,timeout=75);res.check_returncode()
    with tarfile.open(fileobj=io.BytesIO(res.stdout),mode='r:gz') as tf:
        for f in tf:
            if not f.isfile():continue
            data=tf.extractfile(f).read(); name=Path(f.name).name
            if name=='run.log':name='evaluation.log'
            (run/name).write_bytes(data)
print('sha256',hashlib.sha256((run/'model_5000.pt').read_bytes()).hexdigest())
log=(run/'ball4096_20261222_145807.log').read_text(encoding='utf8',errors='replace')
steps=[int(i) for i in re.findall('Learning iteration (\\d+)/5000',log)]
assert steps==list(range(5000))
train=[]
for line in log.splitlines():
    if line.startswith('BALL_METRICS '):
        _,step,n,h,ratio,r,box=line.split(maxsplit=6)
        train.append([int(step),int(n),int(h),float(ratio),round(float(r)*100,2)])
assert train[-1][0]==5000
print('last',train[-5:],log.splitlines()[-1]);print('last250',sum(a[2] for a in train[-5:])/sum(a[1] for a in train[-5:]))
with (run/'training.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.writer(f);w.writerow(['iteration','episodes','hits','rate','radius_cm']);w.writerows(train)
seeds=[73,137,211]
bench={}
for ep in [3000,3750,4750,5000]:
    for seed in seeds if ep>=4750 else [73]:
        blob=json.loads((run/f'ball_{ep}_320_seed{seed}.json').read_text())
        assert blob['seed']==seed and blob['checkpoint'].endswith(f'/model_{ep}.pt')
        a=blob['rows'];assert len(a)==320
        for r in a:
            assert r['hit']==(r['qualified_min'] is not None and r['qualified_min']<.05)
            assert r['steps']<=150 and (not r['timeout'] or r['steps']==150)
        bench[ep,seed]=a
        assert all(r['target']==s['target'] for r,s in zip(a,bench.get((3000,seed),bench[4750,seed] if ep>=4750 else a)))
        print(ep,seed,sum(r['hit'] for r in a),sum(not r['timeout'] for r in a))
allrows=lambda ep:sum([bench[ep,seed] for seed in seeds],[])
rows=allrows(5000);old=allrows(4750)
assert len({tuple(r['target']) for r in rows})==960
hit=lambda data:sum(r['hit'] for r in data)
print('total',hit(old),hit(rows),'gained',sum(b['hit'] and not a['hit'] for a,b in zip(old,rows)),'lost',sum(a['hit'] and not b['hit'] for a,b in zip(old,rows)))
print('geom',sum(r['geom'] for r in rows),'inside window',sum(r['window_min'] is not None and r['window_min']<.05 for r in rows),'early',sum(not r['timeout'] for r in rows),'hit_then_early',sum(not r['timeout'] and r['hit'] for r in rows))
print('timing',statistics.median(r['first_hit_s'] for r in rows if r['hit']))
for rad in [2,3,4,5,6,8]:
    print('radius',rad,sum(r['qualified_min'] is not None and r['qualified_min']<rad/100 for r in rows))
for axis in (0,2):
    for ep in [3750,5000]:
        part=sorted(bench[ep,73],key=lambda r:r['target'][axis]);print('quartiles',axis,ep,[hit(part[j:j+80]) for j in range(0,320,80)])
for lo,hi in [(.30,.35),(.35,.40),(.40,.45),(.45,.50)]:
    subset=[r for r in rows if lo<=r['target'][0]<hi];print('dist',lo,hi,hit(subset),len(subset))
with (run/'evaluation.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.writer(f);w.writerow(['model','seed','env','x_m','y_m','z_m','hit_5cm','geometry_5cm','timeout','first_hit_s','window_min_m','qualified_min_m'])
    for (ep,seed),a in bench.items():
        for i,r in enumerate(a):w.writerow([ep,seed,i,*r['target'],r['hit'],r['geom'],r['timeout'],r.get('first_hit_s'),r['window_min'],r['qualified_min']])
html='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>G1 出拳训练与仿真评估</title><style>
*{box-sizing:border-box}body{margin:0;background:#f3f6f8;color:#18334a;font:16px/1.6 'Microsoft YaHei',sans-serif}main{max-width:990px;margin:auto;padding:32px 18px}h1{font-size:30px;margin:4px 0}h2{font-size:21px;margin:0 0 8px}p{margin:8px 0;color:#486477}section,article{background:white;border:1px solid #d8e4e7;border-radius:14px;padding:22px;margin:14px 0}header,.cols{display:flex;flex-wrap:wrap;align-items:center;gap:12px}article{flex:1;min-width:185px;margin:0;padding:16px}strong{font-size:32px;display:block}small{color:#557385}svg{width:100%;height:auto}button,select{border:1px solid #acc3ce;border-radius:6px;padding:6px 10px;font:inherit;color:inherit;background:#fff}button{cursor:pointer}button.on{background:#123754;color:white}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}td,th{padding:8px 5px;text-align:right;border-bottom:1px solid #e5ecef}td:first-child,th:first-child{text-align:left}.cells{display:grid;grid-template-columns:repeat(3,1fr);gap:5px;margin:12px 0}.cells div{border-radius:6px;text-align:center;padding:12px 3px}.cells b{font-size:23px}.cells span{display:block;font-size:13px}a{color:#096c63}svg text{fill:#506b7e;font-size:14px}#sub{font-weight:600} @media(max-width:620px){main{padding:14px 9px}section{padding:12px}table,button{font-size:13px}h1{font-size:24px}article{min-width:120px}strong{font-size:24px}}
</style><main><small>2026.12.22　/　G1　·　AMPPPOWeighted　·　4096 个并行环境</small><h1>出拳训练与仿真评估</h1>
<p>5000 轮训练完成。独立评估使用策略均值动作，保留模拟的目标定位误差和延迟。每个目标固定在世界坐标系中，每回合最多 3 秒。</p>
<section><h2>独立评估 · 第 5000 轮</h2><header>命中距离小于 <span id="buttons"></span><select id="seed" aria-label="评估种子"><option value="0">全部 960 回合</option><option>73</option><option>137</option><option>211</option></select></header>
<p>同时要求在 0.5～1 秒内，右手前端朝球心的速度大于 0.5 米/秒。改变距离阈值会用相同的动作轨迹重新计数。</p><div class="cols" id="cards"></div><p id="sub"></p>
<table><thead><tr><th>随机种子</th><th>第 4750 轮</th><th>第 5000 轮</th><th>变化（百分点）</th></tr></thead><tbody id="pair"></tbody></table><small>表中每行 320 个相同目标。到达 3 秒上限与命中可同时发生。</small></section>
<section><h2>哪些位置容易命中？</h2><p>按初始骨盆坐标分组。每行从左至右依次为前方 30～37、37～43、43～50 厘米，横向位置覆盖右侧 0～24 厘米。格内显示成功数和总数。</p><div class="cells" id="cells"></div><small>随机测试按位置分组，格中成功率同时受其他方向、初始姿态和样本量影响。</small></section>
<section><h2>训练过程中，命中率怎样变化？</h2><p>曲线为每 50 轮结束的回合中按时命中的比例，包含探索动作。第 500 轮开始扩大目标范围，第 1500 轮开始收紧距离，第 3000 轮起固定为 5 厘米。</p><svg viewBox="0 0 900 300" id="chart"></svg><small>将鼠标移至曲线上查看统计。评估选项仅影响上方的独立测试结果。</small></section>
<section><h2>实验范围</h2><p>本次以仿真模型的手部前端参考点到虚拟球心的距离计分，未测实体接触、真实相机识别或机器人硬件表现。</p><a href="evaluation.csv">逐回合数据</a>　<a href="training.csv">训练统计</a>　<a href="../eval_final.py">评估脚本</a></section></main>
<script>
const train=TRAINARRAY,data=EVALARRAY,el=id=>document.getElementById(id),pct=r=>(100*r).toFixed(1)+'%';let radius=5;
const filtered=(e,s)=>data.filter(r=>r[0]==e&&(!s||r[1]==s)),hits=a=>a.filter(r=>r[5]!=null&&r[5]<radius/100).length,rate=a=>hits(a)/a.length;
function render(){const seed=Number(el('seed').value),a=filtered(5000,seed),b=filtered(4750,seed);
el('buttons').innerHTML=[2,3,4,5,6,8].map(r=>`<button class="${radius===r?'on':''}" onclick="radius=${r};render()">${r} cm</button>`).join(' ');
el('cards').innerHTML=[['按时命中率',pct(rate(a))],['按时命中回合',`${hits(a)} / ${a.length}`],['提前结束回合',a.filter(r=>!r[6]).length]].map(([k,v])=>`<article><small>${k}</small><strong>${v}</strong></article>`).join('');
el('sub').textContent=`同组目标，第 4750 轮命中率 ${pct(rate(b))}，第 5000 轮命中率 ${pct(rate(a))}。`;
el('pair').innerHTML=[73,137,211].map(s=>{let x=filtered(4750,s),y=filtered(5000,s);return `<tr><td>${s}</td><td>${pct(rate(x))}</td><td>${pct(rate(y))}</td><td>${((rate(y)-rate(x))*100).toFixed(1)}</td></tr>`}).join('');
let cells='';for(let [lo,hi] of [[.25,.321],[.17,.25],[.10,.17]])for(let [l,h] of [[.3,.37],[.37,.43],[.43,.501]]){let g=a.filter(r=>r[2]>=l&&r[2]<h&&r[4]>=lo&&r[4]<hi),k=rate(g); cells+=`<div style="background:rgba(18,144,125,${.06+.7*k})"><span>高 ${Math.round(lo*100)}～${Math.round(hi*100)} cm</span><b>${pct(k)}</b><span>${hits(g)} / ${g.length}</span></div>`}el('cells').innerHTML=cells;}
el('seed').onchange=render;render();const X=i=>60+810*i/5000,Y=v=>254-290*v;let svg=`<rect x="${X(3000)}" y="22" width="324" height="232" fill="#eff9f6"/>`;
for(let k of [0,20,40,60,80])svg+=`<text x="9" y="${Y(k/100)+5}">${k}%</text><path d="M60 ${Y(k/100)}H870" stroke="#d8e4e7"/>`;
for(let k of [0,500,1500,2500,3000,4000,5000])svg+=`<text x="${X(k)}" y="281" text-anchor="middle">${k}</text>`;
svg+=`<polyline points="${train.map(r=>X(r[0])+','+Y(r[3])).join(' ')}" stroke="#007c6e" stroke-width="3" fill="none"/>`;
for(let r of train)svg+=`<circle cx="${X(r[0])}" cy="${Y(r[3])}" r="5" fill="transparent"><title>第 ${r[0]} 轮　${pct(r[3])}　命中 ${r[2]}/${r[1]}　距离阈值 ${r[4]} cm</title></circle>`;el('chart').innerHTML=svg;
</script></html>'''
plot=[[ep,seed,*r['target'],r['qualified_min'],r['timeout']] for (ep,seed),data in bench.items() if ep>=4750 for r in data]
(run/'G1出拳训练与评估.html').write_text(html.replace('TRAINARRAY',json.dumps(train[1:])).replace('EVALARRAY',json.dumps(plot)),encoding='utf8')
