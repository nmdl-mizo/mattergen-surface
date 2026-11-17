import csv, math
rows=list(csv.DictReader(open('${PROJECT_ROOT}/MatterGen_Pt_v3/08_dft_validation/stats/dft_validation.csv')))
def rank(v):
    s=sorted(range(len(v)),key=lambda i:v[i]); r=[0]*len(v); i=0
    while i<len(s):
        j=i
        while j+1<len(s) and v[s[j+1]]==v[s[i]]: j+=1
        for k in range(i,j+1): r[s[k]]=(i+j)/2+1
        i=j+1
    return r
def pear(a,b):
    n=len(a); ma=sum(a)/n; mb=sum(b)/n
    return sum((x-ma)*(y-mb) for x,y in zip(a,b))/math.sqrt(sum((x-ma)**2 for x in a)*sum((y-mb)**2 for y in b))
gm=[float(r['gamma_mace']) for r in rows]; gd=[float(r['gamma_dft']) for r in rows]
print('N',len(rows),'spearman',pear(rank(gm),rank(gd)),'pearson',pear(gm,gd))
mae=[abs(a-b) for a,b in zip(gm,gd)]
print('MAE all',sum(mae)/len(mae))
for f in ('100','110','111'):
    idx=[i for i,r in enumerate(rows) if r['facet']==f]
    print(f,'spearman',pear(rank([gm[i] for i in idx]),rank([gd[i] for i in idx])),'MAE',sum(mae[i] for i in idx)/len(idx))
# delta gamma relative to pristine of same facet
pr={r['facet']:i for i,r in enumerate(rows) if r['is_pristine']=='1'}
dm=[];dd=[]
for i,r in enumerate(rows):
    if r['is_pristine']=='1': continue
    j=pr[r['facet']]; dm.append(gm[i]-gm[j]); dd.append(gd[i]-gd[j])
n=len(dm)
sxy=sum(a*b for a,b in zip(dm,dd)); 
print('n dgamma pts',n)
# regress dm on dd (MACE as function of DFT), with intercept and through origin
mx=sum(dd)/n; my=sum(dm)/n
b=sum((x-mx)*(y-my) for x,y in zip(dd,dm))/sum((x-mx)**2 for x in dd)
print('slope MACE dG vs DFT dG (OLS, intercept)',b,'through origin',sum(x*y for x,y in zip(dd,dm))/sum(x*x for x in dd))
for r,a,b2 in zip([r for r in rows if r['is_pristine']!='1'],dm,dd): print(r['facet'],r['slot'],round(a,4),round(b2,4),round(a/b2,3) if b2 else None)
# 4 candidates
c=[(-0.1168505233363308,-0.059249562434418125),(-0.0717285892369562,-0.03648961617414454),(-0.0692883790806533,-0.0354194000802603),(-0.0164423966688841,0.047133666056656726)]
for m,d in c: print('cand ratio',m/d)
x=[d for m,d in c]; y=[m for m,d in c]
print('4cand OLS slope',pear(x,y)*math.sqrt(sum((v-sum(y)/4)**2 for v in y)/sum((v-sum(x)/4)**2 for v in x)))
print('3 stable ratio mean', sum(m/d for m,d in c[:3])/3)
