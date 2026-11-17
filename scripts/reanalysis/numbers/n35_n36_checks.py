import csv, ast
csv.field_size_limit(10**9)
P='${PROJECT_ROOT}/pt-surface-model-for-paper/'
rows=list(csv.DictReader(open(P+'10_evaluate/output/gen-epasurf-s42-20260808/post_relax_epa.csv')))
mx=max(abs(float(r['E_SP'])/int(r['N_top'])-float(r['EPA_post'])) for r in rows)
print('EPA_post == E_SP/N_top: max abs diff over',len(rows),'rows =',mx)
import collections
print('N_top dist (110 rows):',sorted(collections.Counter(int(r['N_top']) for r in rows if r['facet']=='110').items()))
D='${PROJECT_ROOT}/fcc-surface/runs/20261001_bulkfix-v3-reflect/data/csv/train.csv'
r0=next(csv.DictReader(open(D)))
role=ast.literal_eval(r0['surface_role']); print('v3 train row0 n_atoms',len(role),'role==0 count (bottom fixed side)',role.count(0))
n_fix=collections.Counter()
for r in csv.DictReader(open(D)):
    ro=ast.literal_eval(r['surface_role']); n_fix[(len(ro)-sum(1 for x in ro if x==1) )]+=1
print('train: count of role==0 atoms distribution (n_atoms-n_role1)',sorted(n_fix.items())[:12])
