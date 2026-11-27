from math import comb
# contingency table: Cu 0/10082 (hit/non-hit 0,10082), Ir 7/3743 (hit 7, non-hit 3736)
cu_h,cu_n,ir_h,ir_n=0,10082,7,3743
K=cu_h+ir_h; N=cu_n+ir_n
# H1: hit rate of Ir > Cu. P(Ir hits >= 7 | margins)
p=sum(comb(ir_n,x)*comb(cu_n,K-x) for x in range(ir_h,min(ir_n,K)+1))/comb(N,K)
print('table [[Ir hit,Ir nonhit],[Cu hit,Cu nonhit]] =',[[ir_h,ir_n-ir_h],[cu_h,cu_n-cu_h]])
print('one-sided Fisher p',p)
# reference: with the requested (generated) number as denominator, Cu 0/10240 vs Ir 7/4096
cu_n2,ir_n2=10240,4096
K=7;N=cu_n2+ir_n2
p2=sum(comb(ir_n2,x)*comb(cu_n2,K-x) for x in range(7,min(ir_n2,K)+1))/comb(N,K)
print('reference: requested-count denominators Cu 0/10240 vs Ir 7/4096 one-sided Fisher p',p2)
