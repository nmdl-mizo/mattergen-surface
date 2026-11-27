"""N14-N21, N37: recompute hit in pure Python from eval_samples.csv and compare with g99_gate.json."""
import csv, json, math, statistics
R='${PROJECT_ROOT}/fcc-surface/runs/'
G=json.load(open(R+'20261026_bulkfix-v3-robustness/results/g99_gate.json'))
T={int(k):v for k,v in G['targets'].items()}
Z=1.959963984540054
def wilson(x,n):
    p=x/n; den=1+Z*Z/n; c=(p+Z*Z/(2*n))/den; h=Z*math.sqrt(p*(1-p)/n+Z*Z/(4*n*n))/den
    return p,c-h,c+h
def newcombe(x1,n1,x2,n2):
    p1,l1,u1=wilson(x1,n1); p2,l2,u2=wilson(x2,n2); d=p1-p2
    return d, d-math.sqrt((p1-l1)**2+(u2-p2)**2), d+math.sqrt((u1-p1)**2+(p2-l2)**2)
def load(path):
    return list(csv.DictReader(open(path)))
srcs={'seed42':R+'20261002_bulkfix-v3-eval/results/eval_samples.csv',
      'm43':R+'20261026_bulkfix-v3-robustness/gen_m43/results/eval_samples.csv',
      'm44':R+'20261026_bulkfix-v3-robustness/gen_m44/results/eval_samples.csv'}
for name,p in srcs.items():
    rows=load(p)
    def g(arm): return [float(r['gamma_post']) for r in rows if r['arm']==arm and r['broken_post']!='True']
    gu=g('U')
    print('==',name,len(rows),'arms',{a:sum(1 for r in rows if r['arm']==a) for a in ('L1','L2','L3','L4','U')},'U unbroken',len(gu))
    print(' U median gamma_post',statistics.median(gu), 'min,max',min(gu),max(gu))
    for k in (1,2,3,4):
        gl=g(f'L{k}')
        xl=sum(abs(v-T[k])<=0.10 for v in gl); xu=sum(abs(v-T[k])<=0.10 for v in gu)
        d,lo,hi=newcombe(xl,len(gl),xu,len(gu))
        J=G[name]['A_hit']['levels'][str(k)]
        ok=(xl,len(gl),xu,len(gu))==(J['x'],J['n'],J['xu'],J['nu']) and abs(d-J['diff'])<1e-9 and abs(lo-J['lo'])<1e-9 and abs(hi-J['hi'])<1e-9
        print(f' L{k}: {xl}/{len(gl)} vs {xu}/{len(gu)} diff {d:+.4f} [{lo:+.4f},{hi:+.4f}] matches_json={ok}')
print('targets',T)
