import csv, math, random
P='${PROJECT_ROOT}/fcc-surface/runs/20261026_bulkfix-v3-robustness/dft/results/dft_table.csv'
rows=[r for r in csv.DictReader(open(P))]
print('rows',len(rows),'roles',{x:sum(1 for r in rows if r['role']==x) for x in set(r['role'] for r in rows)},'converged',sum(r['converged']=='True' for r in rows))
S=[r for r in rows if r['role']=='sample' and r['converged']=='True']
def rank(v):
    s=sorted(range(len(v)),key=lambda i:v[i]); r=[0.0]*len(v); i=0
    while i<len(s):
        j=i
        while j+1<len(s) and v[s[j+1]]==v[s[i]]: j+=1
        for k in range(i,j+1): r[s[k]]=(i+j)/2+1
        i=j+1
    return r
def pear(a,b):
    n=len(a); ma=sum(a)/n; mb=sum(b)/n
    da=sum((x-ma)**2 for x in a); db=sum((y-mb)**2 for y in b)
    if da==0 or db==0: return float('nan')
    return sum((x-ma)*(y-mb) for x,y in zip(a,b))/math.sqrt(da*db)
def sp(a,b): return pear(rank(a),rank(b))
def boot(a,b,nb=10000,seed=1):
    rg=random.Random(seed); n=len(a); out=[]
    for _ in range(nb):
        idx=[rg.randrange(n) for _ in range(n)]
        x=[a[i] for i in idx]; y=[b[i] for i in idx]
        r=sp(x,y)
        if r==r: out.append(r)
    out.sort(); return out[int(0.025*len(out))],out[int(0.975*len(out))-1],len(out)
g=[float(r['gamma_dft_abs']) for r in S]; m=[float(r['gamma_mace_post']) for r in S]
print('D1 n',len(S),'rho_DM',sp(g,m),'boot(py random seed1)',boot(g,m))
L=[r for r in S if r['arm'].startswith('L')]
k=[float(r['k']) for r in L]; gl=[float(r['gamma_dft_abs']) for r in L]
print('D2 n',len(L),'rho_kD',sp(k,gl),'boot',boot(k,gl))
import collections; print('arms',collections.Counter(r['arm'] for r in S))
# hit count in DFT (description)
