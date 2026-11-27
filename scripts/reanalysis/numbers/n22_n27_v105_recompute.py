"""N22-N27/N26/N38: recompute Delta_k etc. in pure Python from the v105 eval_samples.csv and compare with v105_gate.json. The denominator is the requested number (1280); exclusions count as misses."""
import csv, json, math, collections
D='${PROJECT_ROOT}/fcc-surface/runs/20261031_v3-nontrain-confirm/results/'
rows=list(csv.DictReader(open(D+'eval_samples.csv')))
J=json.load(open(D+'v105_gate.json'))
Z=1.959963984540054
def wilson(x,n):
    p=x/n; den=1+Z*Z/n; c=(p+Z*Z/(2*n))/den; h=Z*math.sqrt(p*(1-p)/n+Z*Z/(4*n*n))/den
    return p,c-h,c+h
def newcombe(x1,n1,x2,n2):
    p1,l1,u1=wilson(x1,n1); p2,l2,u2=wilson(x2,n2); d=p1-p2
    return d, d-math.sqrt((p1-l1)**2+(u2-p2)**2), d+math.sqrt((u1-p1)**2+(p2-l2)**2)
T={3:2.5516762083896127,4:2.798655087213802}
print('rows',len(rows),'seeds',sorted(set(int(r['seed']) for r in rows)),'arms',dict(collections.Counter(r['arm'] for r in rows)))
print('broken_post True',sum(r['broken_post']=='True' for r in rows))
NT={'val','test','enum_other','novel'}
def cnt(arm,k,pred):
    sel=[r for r in rows if r['arm']==arm]
    x=sum(1 for r in sel if abs(float(r['gamma_post'])-T[k])<=0.10 and pred(r))
    return x,len(sel)
preds={'NT':lambda r:r['match_split'] in NT,'all':lambda r:True,'novel':lambda r:r['match_split']=='novel'}
for name,pr in preds.items():
    for k in (3,4):
        xl,nl=cnt(f'L{k}',k,pr); xu,nu=cnt('U',k,pr)
        d,lo,hi=newcombe(xl,nl,xu,nu)
        print(f'{name} k={k}: {xl}/{nl} vs {xu}/{nu}  {d:+.4f} [{lo:+.4f},{hi:+.4f}]')
print('json keys',list(J.keys()))
# match_split overall
ms=collections.Counter(r['match_split'] for r in rows); print('match_split all',dict(ms))
for a in ('L3','L4','U'): print(a,dict(collections.Counter(r['match_split'] for r in rows if r['arm']==a)))
tr=ms['train']; un=ms['unassignable']
print('train share of all 3840',tr,3840,tr/3840,' of resolved',tr,3840-un,tr/(3840-un))
print('L3+L4 only', sum(1 for r in rows if r['arm'] in('L3','L4') and r['match_split']=='train'), 2560)
