"""Recompute every number in the paper from data/*.jsonl.
   python3 reproduce.py          -> summaries (seconds)
   python3 reproduce.py --rerun  -> rerun all experiments first (several CPU-hours), then summaries"""
import json,collections,os,sys,subprocess,numpy as np
H=os.path.dirname(os.path.abspath(__file__)); D=os.path.join(H,'data')
if '--rerun' in sys.argv:
    for c in ["p3_als.py res_robust.jsonl 6","fixedpoints.py res_fixed.jsonl 4","relax.py res_relax.jsonl","tly.py res_tly.jsonl",
              "rawrelax.py res_raw.jsonl","rate_mb.py res_rate.jsonl","n125.py res_n125.jsonl 4","n34.py","ghost.py res_ghost.jsonl","validate.py res_val.jsonl 5","ghost_explicit.py res_ghostx.jsonl 3","ghost_after.py res_ghost_after.jsonl","asv_setting.py","kr_spectrum.py","kr_n12.py","kr_n12_relax.py","budget.py res_budget.jsonl 8","budget_r2.py res_budget_r2.jsonl 6","tly2.py res_tly2.jsonl","prover2/fd_check.py fd_check.jsonl","prover2/targetB.py tB.jsonl"]:
        print('running',c,flush=True); subprocess.run('python3 '+os.path.join(H,c.split()[0])+' '+' '.join(c.split()[1:]),shell=True,cwd=D,check=True)
    subprocess.run('python3 '+os.path.join(H,'ghost_local.py')+' > ghost_local.txt',shell=True,cwd=D,check=True)
    subprocess.run('python3 '+os.path.join(H,'witness_r2.py')+' > witness_r2.txt',shell=True,cwd=D,check=True)
    subprocess.run('python3 '+os.path.join(H,'witness_dump.py'),shell=True,cwd=H,check=True)
    subprocess.run('python3 certificates.py 10 > data/certificates.txt',shell=True,cwd=H,check=True)
L=lambda f:[json.loads(l) for l in open(os.path.join(D,f))]
def frac(v): return "%d/%d"%(sum(v),len(v))
rob=L('res_robust.jsonl')
print("== Table 2 / Fig 1: parallel (normalized) and sequential, order 3, family G ==")
g=collections.defaultdict(list); its=collections.defaultdict(list); two=collections.defaultdict(list)
for x in rob:
    if x['fam']=='G' and x['d']==3 and x['sigma']==0:
        key=(x['n'],x['r'],x['alg'],x['k']); g[key].append(x['succ'])
        if x['succ']: its[key].append(x['it'])
        if x['k']==x['r']**2: two[key].append(x['r2'] is not None and x['r2']<=1e-8)
for key in sorted(g): print(key,frac(g[key]),'median it',int(np.median(its[key])) if its[key] else None, ('2-round(1e-8) '+frac(two[key])) if key in two else '')
print("\n== Order 4 / noise / weights ==")
g=collections.defaultdict(list)
for x in rob:
    if x['d']==4 or x['sigma']>0 or x['fam']=='W100': g[(x['fam'],x['d'],x['n'],x['r'],x['sigma'],x['k'])].append(x['succ'])
for key in sorted(g): print(key,frac(g[key]))
print("\n== TensorLy (n=200, r=8) ==")
g=collections.defaultdict(list)
for x in L('res_tly.jsonl'): g[(x['mode'],x['k'])].append(x['err'])
for key in sorted(g): e=g[key]; print(key,'success',sum(v<=1e-6 for v in e),'/',len(e),'mean err %.2e'%np.mean(e),'errs',['%.1e'%v for v in sorted(e)])
print("\n== Fixed-point spectra ==")
R=L('res_fixed.jsonl')
nd=[x for x in R if 'n_m2' in x and x['src']=='seq']; tr=[x for x in R if 'n_m2' in x and x['src']=='true']; pa=[x for x in R if 'krmin' in x and x['src']=='par']
print('nondegenerate exact points (refined, KR full rank), k range %d..%d relative to r: %d; extra -2: %d'%(min(x['k']-x['r'] for x in nd),max(x['k']-x['r'] for x in nd),len(nd),sum(x['n_m2']>x['k'] for x in nd)))
print('spectrum in [-2,1]+-1e-6:',sum(x['evmin']>=-2-1e-6 and x['evmax']<=1+1e-6 for x in nd+tr),'/',len(nd+tr),'| sequential |eig|>1+1e-8:',sum(x['seq_gt1'] for x in nd+tr))
print('true k=r:',len(tr),'extra -2:',sum(x['n_m2']>x['k'] for x in tr),'max remaining rho %.3f'%max(x['rest_rho'] for x in tr))
print('successful parallel k=r+1 limits:',len(pa),'max KR ratio %.1e'%max(x['krmin'] for x in pa))
print('k<r^2 for all nd:',all(x['k']<x['r']**2 for x in nd))
mult=collections.Counter()
for x in nd:
    m=x['n_m2']-x['k']; b=max(x['r']-x['dim_inter'],(3*x['r']-1)*x['k']-2*x['r']**3,1); mult['eq' if m==b else 'gt' if m>b else 'LT']+=1
print('multiplicity of -2 vs bound (eq/gt/LT):',dict(mult),'| min KR ratio among nd %.1e'%min(x['krmin'] for x in nd))
print('max modulus of linearized sequential map - 1: %.1e'%(max(x['seqmax'] for x in R if 'seqmax' in x)-1))
print('true k=r: lambda_max = 1 + max remaining rho = %.3f'%(1+max(x['rest_rho'] for x in tr)))
print("\n== Raw relaxed map ==")
raw=L('res_raw.jsonl'); g=collections.defaultdict(list)
for x in raw: g[(x['w'],x['r'],x['k'])].append(x)
for key in sorted(g):
    v=g[key]; s=[x for x in v if x['succ_full']]
    print(key,'full',frac([x['succ_full'] for x in v]),'half',frac([x['succ_half'] for x in v]),'nondeg among succ',sum((x['krmin'] or 0)>=1e-4 for x in s),'/',len(s))
f=[x for x in raw if x['w']==0.5 and not x['succ_full']]
print('w=1/2 failures k>r: resid range %.1e..%.1e'%(min(x['ef'] for x in f if x['k']>x['r']),max(x['ef'] for x in f if x['k']>x['r'])),'| k=r failures',sorted(round(x['ef'],2) for x in f if x['k']==x['r']))
S=L('res_n34.jsonl'); n3=[x for x in S if x['k']!=x['r']]; n4=[x for x in S if x['k']==x['r']]
print('long budget (1e5):',frac([x['succ_full'] for x in n3]),'| k=r, w in {0.75,0.9}: full',frac([x['succ_full'] for x in n4]),'half',frac([x['succ_half'] for x in n4]))
rate=[x for x in L('res_rate.jsonl') if x.get('conv')]; e=[abs(x['emp_rate']-x['theory_rate'])/x['theory_rate'] for x in rate]
print('rates: n=%d max rel err %.4f median %.1e max rho %.4f'%(len(e),max(e),np.median(e),max(x['theory_rate'] for x in rate)))
e2=[abs(x['emp_rate']-x['theory_rate'])/(1-x['theory_rate']) for x in rate]; print('rates: err/(1-rho) max %.3f median %.1e'%(max(e2),np.median(e2)))
print("\n== Normalized relaxed map, windows, obstruction ==")
sys.stdout.flush(); subprocess.run('python3 '+os.path.join(H,'score_r2.py'),shell=True)
sys.stdout.flush(); print("\n== Degenerate limits at k=r+1 (unrelaxed parallel) ==")
G=L('res_ghost.jsonl')
for (r,k) in [(4,5),(6,7)]:
    s=[x for x in G if x['r']==r and x['k']==k and x['succ']]; gh=dup=0
    for x in s:
        if min(x['norms'][0])<=1e-5: gh+=1
        else: dup+=1
    print((r,k),'success',len(s),'/20; ghost (half-update column norm<=1e-5):',gh,'duplicate:',dup,'max ghost norm %.1e'%max([min(x['norms'][0]) for x in s if min(x['norms'][0])<=1e-5]))
for fn in ('ghost_local.txt','witness_r2.txt','certificates.txt'):
    p=os.path.join(D,fn)
    if os.path.exists(p): print('\n==',fn,'=='); print(open(p).read())

print("\n== k=r threshold lambda_max vs n (kr_spectrum.py, kr_n12.py, kr_n12_relax.py) ==")
for d in json.load(open(os.path.join(D,'kr_spectrum.json'))): print('n',d['n'],'r',d['r'],'lmax min %.3f max %.3f #>2 %d/10'%(min(d['lmax']),max(d['lmax']),sum(v>2 for v in d['lmax'])))
K=json.load(open(os.path.join(D,'kr_n12.json')))
print('n=12: instances lmax<2:',sum(d['lmax']<2 for d in K),'all 5/5 succ:',all(d['succ']==5 for d in K if d['lmax']<2),'| lmax>2:',sum(d['lmax']>2 for d in K),'all 0/5:',all(d['succ']==0 for d in K if d['lmax']>2),
      '| largest below 2 %.4f smallest above 2 %.4f'%(max(d['lmax'] for d in K if d['lmax']<2),min(d['lmax'] for d in K if d['lmax']>2)))
KR=json.load(open(os.path.join(D,'kr_n12_relax.json'))); print('hat f_1/2 on the lmax>2 instances:',sum(d['succ_hat'] for d in KR),'/',5*len(KR))
print("\n== Earlier setting n=200, r=8 (asv_setting.py) ==")
A2=L('res_asv200.jsonl')
for k in (8,10):
    v=[d for d in A2 if d['k']==k]; ok=[d for d in v if d['it'] and d['explicit']<=1e-6]
    print('k',k,'flagged',sum(d['it'] is not None for d in v),'explicit-confirmed',len(ok),'its',sorted(d['it'] for d in ok),'within 20:',sum(d['it']<=20 for d in ok),
          '| false (explicit):',['%.1e'%d['explicit'] for d in v if d['it'] and d['explicit']>1e-6],'| failures best',['%.1e'%d['best'] for d in v if d['it'] is None])
print("\n== Validation with explicit residuals (score_v.py, score_v3.py) ==")
sys.stdout.flush(); subprocess.run('python3 '+os.path.join(H,'score_v.py'),shell=True); subprocess.run('python3 '+os.path.join(H,'score_v3.py'),shell=True)

print("\n== Budget dependence and k=r^2 full iterate (budget.py; score_v8.py) ==")
sys.stdout.flush(); subprocess.run('python3 '+os.path.join(H,'score_v8.py'),shell=True)
print("\n== Multiplicity of -2 vs both bounds (mult_table.py; Table tab:mult) ==")
sys.stdout.flush(); subprocess.run('python3 '+os.path.join(H,'mult_table.py')+' | tail -1',shell=True)
print("\n== TensorLy crossed arms (tly2.py) ==")
g=collections.defaultdict(list)
for x in L('res_tly2.jsonl'): g[(x['mode'],x['k'])].append(x['err'])
for key in sorted(g): e=g[key]; print(key,'success',sum(v<=1e-6 for v in e),'/',len(e),'mean err %.2e'%np.mean(e))

# Section 5.8: continuation of the k=r+1 runs to 3000 rounds
GA=L('res_ghost_after.jsonl'); r6=[d for d in GA if d['it6']]
stay=[d for d in r6 if d['efinal']<1e-10]; grow=[d for d in r6 if d['efinal']>=1e-10]; nv=[d for d in GA if not d['it6']]
print('k=r+1 continuation: reach 1e-6:',len(r6),' reach 1e-10:',sum(1 for d in GA if d['it10']),' stay <1e-10 at 3000:',len(stay),
      ' max KR ratio of those: %.1e'%max(d['krmin'] for d in stay),' regrow:',len(grow),' final range %.2g..%.2g'%(min(d['efinal'] for d in grow),max(d['efinal'] for d in grow)),
      ' never reach 1e-6:',len(nv),' final range %.2g..%.2g'%(min(d['efinal'] for d in nv),max(d['efinal'] for d in nv)))
# Section 5.2: final best half-update of failing parallel runs at k>=r+2 (validation runs; (4,8) counted once)
VV={(d['r'],d['k'],d['seed']):d for d in L('res_val.jsonl') if d.get('meth')=='par-gram' and d['k']>=d['r']+2 and d['itH'] is None}
ev=[d['eH'] for d in VV.values()]; print('failing parallel k>=r+2: n=%d range %.3f..%.2f median %.2f'%(len(ev),min(ev),max(ev),np.median(ev)))
print("\n== Exploratory explicit-residual checks of normal-equation successes (explicit_check.py, explicit_check2.py, explicit_check3.py) ==")
import collections
for fn,tolkey in (('res_explicit_check.jsonl',None),('res_explicit_check2.jsonl','tol'),('res_explicit_check3.jsonl',None)):
    p=os.path.join(D,fn)
    if not os.path.exists(p): continue
    L=[json.loads(l) for l in open(p)]; g=collections.defaultdict(lambda:[0,0])
    for x in L:
        if not x.get('succ'): continue
        tol=x.get(tolkey,1e-6) if tolkey else 1e-6
        key=(x.get('part','raw'),x.get('alg',x.get('fam','')),x.get('d',3),x.get('n',24),x['r'],x['k'],x.get('sigma',0))
        g[key][0]+=1; g[key][1]+=(x['explicit'] is not None and x['explicit']<=tol*(1+1e-9))
    for key in sorted(g,key=str): print(fn,key,'flagged',g[key][0],'confirmed',g[key][1])
p=os.path.join(D,'unnorm_drift.json')
if os.path.exists(p):
    U=json.load(open(p)); print('unnormalized drift: runs',len(U),'first round with column norms outside [1e-8,1e8]: max',max(u['first'] for u in U if u['first']),'| none:',sum(u['first'] is None for u in U))
