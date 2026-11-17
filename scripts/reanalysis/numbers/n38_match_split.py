import csv, collections
R='${PROJECT_ROOT}/fcc-surface/runs/'
rows=list(csv.DictReader(open(R+'20261002_bulkfix-v3-eval/results/eval_samples.csv')))
print(collections.Counter(r['match_split'] for r in rows))
print(collections.Counter(r['attr_match_post'] for r in rows))
print('n_unmatched_post>0',sum(1 for r in rows if int(r['n_unmatched_post'])>0))
for a in ('L1','L2','L3','L4','U'):
    print(a,collections.Counter(r['match_split'] for r in rows if r['arm']==a))
