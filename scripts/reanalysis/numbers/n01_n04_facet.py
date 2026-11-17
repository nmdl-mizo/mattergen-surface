import csv, collections
P='${PROJECT_ROOT}/pt-surface-model-for-paper/'
rows=list(csv.DictReader(open(P+'04_dataset/output/dataset.csv')))
print('dataset rows',len(rows), collections.Counter(r['facet'] for r in rows))
print('split',collections.Counter(r['split'] for r in rows))
print('n_vac',collections.Counter(r['n_vac'] for r in rows),'n_ad',collections.Counter(r['n_ad'] for r in rows))
print('n_atoms',sorted(collections.Counter(r['n_atoms'] for r in rows).items()))
for f in ('111','100','110'):
    e=[float(r['epa_eV']) for r in rows if r['facet']==f]
    print(f,len(e),min(e),max(e),sum(e)/len(e))
rec=list(csv.DictReader(open(P+'09_reconstruct/output/gen-epasurf-s42-20260808/recon_summary.csv')))
print('recon',len(rec),collections.Counter(r['status'] for r in rec))
req=collections.Counter(r['cond'] for r in rec); print(sorted(req.items()))
post=list(csv.DictReader(open(P+'10_evaluate/output/gen-epasurf-s42-20260808/post_relax_epa.csv')))
print('post',len(post))
for cond in ('epa_-5.2','epa_-5.0','epa_-4.9'):
    c=collections.Counter(r['facet'] for r in post if r['cond']==cond)
    print(cond,'req',req[cond],'post-relax facets',dict(c), 'recon status',collections.Counter(r['status'] for r in rec if r['cond']==cond))
