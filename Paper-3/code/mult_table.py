# Multiplicity of the eigenvalue -2 (beyond scaling) vs the two lower bounds of Theorem 3.3, per (r,k).
import json, collections, os
D=os.path.join(os.path.dirname(os.path.abspath(__file__)),'data')
R=[json.loads(l) for l in open(os.path.join(D,'res_fixed.jsonl'))]
nd=[x for x in R if 'n_m2' in x and x['src']=='seq']
C=collections.defaultdict(list)
for x in nd:
    r,k=x['r'],x['k']; C[(r,k)].append((x['n_m2']-k, r-x['dim_inter'], (3*r-1)*k-2*r**3))
rows=[]; tot=collections.Counter()
for (r,k) in sorted(C):
    L=C[(r,k)]; eq=sum(m==max(b1,b2,1) for m,b1,b2 in L); gt=sum(m>max(b1,b2,1) for m,b1,b2 in L); lt=len(L)-eq-gt
    rng=lambda i:(min(x[i] for x in L),max(x[i] for x in L)); f=lambda t:str(t[0]) if t[0]==t[1] else '%d--%d'%t
    rows.append('%d & %d & %d & %s & %s & %d & %d & %d\\\\'%(r,k,len(L),f(rng(0)),f(rng(1)),L[0][2],eq,gt))
    tot['N']+=len(L); tot['eq']+=eq; tot['gt']+=gt; tot['lt']+=lt
print('\n'.join(rows)); print('% totals',dict(tot))
