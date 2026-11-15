import os; HERE=os.path.dirname(os.path.abspath(__file__)); D=os.path.join(HERE,'data')+'/'
import json,collections,numpy as np
L=[json.loads(l) for l in open(D+'res_val.jsonl')]
rob=[json.loads(l) for l in open(D+'res_robust.jsonl')]
raw=[json.loads(l) for l in open(D+'res_raw.jsonl')]
R2=[d for d in L if d['meth']=='r2']; V=[d for d in L if d['meth']!='r2']
c=collections.defaultdict(list)
for d in V: c[(d['meth'],d['r'],d['k']-d['r'])].append(d)
print('cell: n H W G(gram,par-gram only)')
tab={}
for key in sorted(c):
    v=c[key]; H=sum(x['itH'] is not None for x in v); W=sum(x['itW'] is not None for x in v); G=sum(x['itG'] is not None for x in v)
    tab[key]=(H,W,G); print(key,len(v),H,W,G)
def orig(r,k,alg):
    v=[x for x in rob if x['fam']=='G' and x['d']==3 and x['n']==24 and x['r']==r and x['k']==k and x['sigma']==0 and x['alg']==alg and x['seed']<20]; return sum(x['succ'] for x in v),len(v)
print('V1 par-gram H vs res_robust (same 20 seeds):')
ok=True
for r in (4,6,8):
    for dk in (0,1,2,4,r):
        o,nn=orig(r,r+dk,'par'); H=tab[('par-gram',r,dk)][0]
        if nn: print(' ',r,r+dk,'orig',o,'/',nn,'explicit H',H, 'PASS' if abs(o-H)<=2 else 'FAIL'); ok&=abs(o-H)<=2
print('V1',ok)
gH=[(d['itG'] is not None, d['itH'] is not None) for d in V if d['meth']=='par-gram' and d['k']==d['r']+1]
ng=sum(a for a,b in gH); both=sum(a and b for a,b in gH); print('V2 k=r+1 gram succ',ng,'also explicit H',both, 'PASS' if both>=0.8*ng else 'FAIL')
print('V3', [(r,tab[('par-svd',r,1)][0],tab[('par-gram',r,1)][0]) for r in (4,6,8)], all(abs(tab[('par-svd',r,1)][0]-tab[('par-gram',r,1)][0])<=4 for r in (4,6,8)))
Hk=sum(tab[('par-gram',r,0)][0] for r in (4,6,8)); Wk=sum(tab[('par-gram',r,0)][1] for r in (4,6,8))
v4b=all(tab[('par-gram',r,dk)][1]<=tab[('par-gram',r,dk)][0] for r in (4,6,8) for dk in (2,4,r))
print('V4 k=r W',Wk,'H',Hk, Wk>=0.9*Hk, 'k>=r+2 W<=H', v4b)
print('V5', all(abs(tab[('hat',r,dk)][0]-tab[('hat',r,dk)][1])<=2 for r in (4,6,8) for dk in (0,1,2)))
ex=[max(x['explicit'] for x in d['rounds'] if x['round']==2) for d in R2]
print('V6 round-2 explicit max %.2e'%max(ex), 'n',len(ex), 'PASS' if max(ex)<=1e-8 else 'FAIL', 'round1 min %.2e'%min(x['explicit'] for d in R2 for x in d['rounds'] if x['round']==1))
def rawc(r,k): v=[x for x in raw if x['r']==r and x['k']==k and x['w']==0.5 and x['seed']<20 and x['n']==24]; return sum(x['succ_full'] for x in v),len(v)
print('V7', [(r,dk,rawc(r,r+dk),tab[('raw',r,dk)][1]) for r in (4,6,8) for dk in (0,1,2,4,r)])
print('V7', all(tab[('raw',r,dk)][1]>=rawc(r,r+dk)[0]-2 for r in (4,6,8) for dk in (0,1,2,4,r)))
# failures of par-gram at k>=r+2: final best half-update
f=[d['eH'] for d in V if d['meth']=='par-gram' and d['k']>=d['r']+2 and d['itH'] is None]
print('par-gram failures k>=r+2: n',len(f),'eH min %.2e median %.2e max %.2e'%(min(f),np.median(f),max(f)))
kk=[d['krmin'] for d in V if d['meth']=='par-gram' and d['k']>=d['r']+2 and d['itH'] is None and d['krmin'] is not None]; print('  krmin median %.1e min %.1e'%(np.median(kk),min(kk)))
