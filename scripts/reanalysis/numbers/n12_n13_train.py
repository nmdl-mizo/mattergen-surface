import csv, statistics, sys
csv.field_size_limit(10**9)
D='${PROJECT_ROOT}/fcc-surface/runs/20261001_bulkfix-v3-reflect/data/csv/'
allv=[]
for s in ('train','val','test'):
    v=[float(r['surface_energy_J_m2']) for r in csv.DictReader(open(D+s+'.csv'))]
    print(s,len(v),min(v),max(v),statistics.median(v)); allv+=v
print('all',len(allv),min(allv),max(allv),statistics.median(allv))
