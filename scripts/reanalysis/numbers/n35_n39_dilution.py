import csv
a=11.9322089899999995; b=8.4373458899999996
A=a*b; CONV=16.02176634
dg=0.05  # J/m2
dE=dg/CONV*A
print('A',A,'dE eV',dE)
for N,label in ((18,'EPA 定義の原子数 N_top=18（生成領域＝清浄 (110) の上 2 層）'),(63,'スラブ全体 63 原子')):
    print(label,N,dE/N)
print('N_top=16..20:',[(n,round(dE/n,5)) for n in range(16,21)])
# 参考: 目標 EPA 刻み 0.1 eV/atom、σ_train(EPA)=0.2212 (spec)
# N39
ideal=-0.071376  # au_MR2_2x3 δγ (arm1_summary.md:28)
rows=list(csv.DictReader(open('${PROJECT_ROOT}/fcc-surface/runs/20260723_g3-dft-relaxation/gamma_relaxed_comparison.csv')))
hits=[(r['name'],float(r['delta_gamma_relaxed_vs_pristine_Jm2'])) for r in rows if r['name'].startswith('au_hit')]
d=[(n,round(v-ideal,4)) for n,v in hits]; print('Au: generated minus ideal(1x2)',d, 'range',min(x for _,x in d),max(x for _,x in d))
