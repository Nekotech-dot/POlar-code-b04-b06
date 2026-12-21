"""Run from package root after compiling test/tb_b6.cpp. Synthetic inputs only."""
import numpy as np
import re, subprocess, csv, json, hashlib
from pathlib import Path
root=Path('hardware/designs/mlp_b6_ranker')
out=Path('results')
out.mkdir(exist_ok=True)
def save(name,fields,rows):
    with open(out/name,'w',newline='',encoding='utf-8') as f:
        w=csv.writer(f);w.writerow(fields);w.writerows(rows)
src=(root/'mlp_b6_weights.vh').read_text()
w=np.full((16,12),999,dtype=np.int64);v=np.full(16,999,dtype=np.int64)
for i,s,x in re.findall(r"8'h(\w\w):\s+get_w1\s*=\s*(-?)8'sd(\d+);",src):
    h,k=divmod(int(i,16),16)
    assert w[h,k]==999
    w[h,k]=int(s+x)
for i,s,x in re.findall(r"4'd(\d+):\s+get_w2\s*=\s*(-?)8'sd(\d+);",src):
    assert v[int(i)]==999
    v[int(i)]=int(s+x)
assert all(a.min()>=-128 and a.max()<=127 for a in [w,v])
save('weights.csv',['neuron',*['f%d'%i for i in range(12)],'w_out'],[[i,*a,b] for i,(a,b) in enumerate(zip(w,v))])
def score(x):
    mac=x@w.T
    q=np.maximum(mac,0)//128
    act=(q+128)%256-128
    y=(act@v)//64
    sat=(np.minimum(q,127)@v)//64
    assert abs(mac).max()<2**19 and abs(y).max()<2**15
    return y,sat,q,act,mac
def run(x,idx,resets):
    lines=''.join(' '.join(map(str,[int(r),i,*a]))+'\n' for a,i,r in zip(x,idx,resets))
    result=subprocess.run(['test/obj_dir/Vmlp_b6_ranker'],input=lines,text=True,capture_output=True,check=True)
    a=np.fromstring(result.stdout,dtype=np.int64,sep=' ').reshape(-1,3)
    assert len(a)==len(x)
    return a.T
def count(a):return int(np.count_nonzero(a))
rng=np.random.default_rng(20261220)
summary={}
for key,l,u in [('narrow',-16,15),('full',-128,127)]:
    n=32768
    x=rng.integers(l,u+1,(n,12),dtype=np.int64)
    idx=np.arange(n)%1024
    y,sat,q,act,mac=score(x)
    a,b,t=run(x,idx,np.ones(n))
    resets=np.arange(n)%32==0
    ii,ss,tt=run(x,idx,resets)
    yy=y.reshape(-1,32)
    best=np.argmax(yy,axis=1)
    pick=best+np.arange(n//32)*32
    top_diff= count(best!=np.argmax(sat.reshape(-1,32),axis=1))
    at=np.arange(31,n,32)
    summary[key]=dict(n=n,wrong_score=count(b!=y),wrong_idx=count(a!=idx),lists=len(at),
        wrong_top1=count((ii[at]!=idx[pick])|(ss[at]!=y[pick])),cycles_min=int(min(t.min(),tt.min())),
        cycles_max=int(max(t.max(),tt.max())),vectors_above127=count((q>127).any(1)),
        vectors_negative_act=count((act<0).any(1)),scores_different_from_sat=count(y!=sat),
        top1_different_from_sat=top_diff)
    save(key+'_lists.csv',['list','expected_idx','rtl_idx','expected_score','rtl_score','sat_idx'],
        zip(range(len(at)),idx[pick],ii[at],y[pick],ss[at],idx[np.argmax(sat.reshape(-1,32),axis=1)+at-31]))
    assert np.array_equal(y,b) and np.array_equal(a,idx) and not summary[key]['wrong_top1']
    assert np.all(t==18) and np.all(tt==18)
# Find the first symmetric input box that can wrap, and check two directed vectors.
norms=np.abs(w).sum(1)
h=int(np.argmax(norms))
limit=int(16383//norms[h])
xx=np.sign(w[h])*np.array([[limit],[limit+1]])
y2,sat2,q2,act2,m2=score(xx)
a2,b2,t2=run(xx,[1,2],[1,1])
aa,bb,tt=run(xx,[1,2],[1,0])
assert np.array_equal(b2,y2) and aa[-1]==1+np.argmax(y2)
assert (t2==18).all() and (tt==18).all()
summary['boundary']={'hidden':h,'max_row_l1':int(norms[h]),'safe_limit':limit,'rtl_top':int(aa[-1]),'sat_top':int(np.argmax(sat2)+1)}
save('boundary.csv',['idx',*['f%d'%i for i in range(12)],'hidden','mac','shifted','act','rtl_score','sat_score','running_idx'],
     [[i+1,*x0,h,m2[i,h],q2[i,h],act2[i,h],b2[i],sat2[i],aa[i]] for i,x0 in enumerate(xx)])
# Independent stress tests of boundary inputs.
edge=np.asarray([np.zeros(12,dtype=int),np.full(12,127),np.full(12,-128),
                 *np.where(w>0,127,-128),*np.where(w<0,127,-128),
                 *(np.eye(12,dtype=int)*127),*(np.eye(12,dtype=int)*-128)])
y,sat,q,act,mac=score(edge)
a,b,t=run(edge,np.arange(len(edge)),np.ones(len(edge)))
assert (y==b).all() and (a==np.arange(len(a))).all() and (t==18).all()
summary['directed']={'n':len(edge),'wrong_score':count(b!=y)}
save('directed.csv',['id',*['f%d'%i for i in range(12)],'max_mac','h','before_narrow','act','score','rtl','sat_score'],
     [[j,*row,mac[j,i],i,q[j,i],act[j,i],y[j],b[j],sat[j]] for j,(row,i) in enumerate(zip(edge,mac.argmax(axis=1)))])
# Two ties and two frame boundaries: best is retained unless explicitly reset.
best=edge[y.argmax()]
test=np.stack([best,best,edge[0],edge[0]])
assert max(y)>0
ids=[23,31,8,8]
clear=[1,0,0,1]
ai,bs,ct=run(test,ids,clear)
assert ai.tolist()==[23,23,23,8] and bs.tolist()==[int(max(y))]*3+[0]
save('reset.csv',['reset','idx','single_score','top0_idx','top0_score','cycles'],zip(clear,ids,score(test)[0],ai,bs,ct))
summary['seed']=20261220
summary['numpy']=np.__version__
summary['sha256']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in root.glob('*') if p.is_file()}
(out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary,indent=2))
metrics={}
for p in sorted(root.glob('runs/*/reports/metrics.csv')):
    with p.open() as f: r=next(csv.DictReader(f))
    metrics[r['config']]=r
save('openlane.csv',['field',*metrics],[[k,*[r[k] for r in metrics.values()]] for k in r])
for name,row in metrics.items():
    rep=(root/'runs'/name/'reports/manufacturability.rpt').read_text()
    assert 'Design is LVS clean.' in rep and row['lvs_total_errors']=='0'
    for label,field in [('Pin violations: ','pin_antenna_violations'),('Net violations: ','net_antenna_violations'),('Total Magic DRC violations is ','Magic_violations')]:
        assert re.search(label+r'(\d+)',rep).group(1)==row[field]
    print(name, 'manufacturability.rpt matches metrics.csv')
