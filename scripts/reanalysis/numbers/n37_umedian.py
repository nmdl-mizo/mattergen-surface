import csv, statistics, glob, collections
R='${PROJECT_ROOT}/fcc-surface/runs/'
paths={'seed42':R+'20261002_bulkfix-v3-eval/results/eval_samples.csv',
 'gen_s43':R+'20261026_bulkfix-v3-robustness/gen_s43/results/eval_samples.csv',
 'gen_s44':R+'20261026_bulkfix-v3-robustness/gen_s44/results/eval_samples.csv',
 'm43':R+'20261026_bulkfix-v3-robustness/gen_m43/results/eval_samples.csv',
 'm44':R+'20261026_bulkfix-v3-robustness/gen_m44/results/eval_samples.csv',
 'v105':R+'20261031_v3-nontrain-confirm/results/eval_samples.csv'}
for n,p in paths.items():
    rows=list(csv.DictReader(open(p)))
    print('==',n,len(rows),list(rows[0].keys())[:6])
    arms=collections.Counter(r['arm'] for r in rows); print(' arms',dict(arms))
    for arm in sorted(arms):
        if not arm.startswith('U'): continue
        post=[float(r['gamma_post']) for r in rows if r['arm']==arm and r['broken_post']!='True']
        pre=[float(r['gamma_pre']) for r in rows if r['arm']==arm and r['broken_pre']!='True']
        allpost=[float(r['gamma_post']) for r in rows if r['arm']==arm]
        print(f' {arm}: n={arms[arm]} post-unbroken n={len(post)} median={statistics.median(post):.4f}; all-post median={statistics.median(allpost):.4f}; pre-unbroken median={statistics.median(pre):.4f}')
