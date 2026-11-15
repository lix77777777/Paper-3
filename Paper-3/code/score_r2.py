import json,collections,os,numpy as np
H=os.path.join(os.path.dirname(os.path.abspath(__file__)),'data')
R=[json.loads(l) for l in open(os.path.join(H,'res_n125.jsonl'))]
N1=[x for x in R if x['task']=='N1']; N2=[x for x in R if x['task']=='N2']; N5=[x for x in R if x['task']=='N5']
print("N1 not converged:",[(x['r'],x['k'],x['seed']) for x in N1 if not x['conv']])
a=[x for x in N1 if x['conv'] and x['k']==x['r']]
print("N1a k=r: n=%d lmax<3-1e-6: %d; mid stable: %d; hi unstable: %d (frozen-countable hi: %d of which unstable %d)"%(len(a),sum(x['lmax']<=3-1e-6 for x in a),sum(x['mid'][0]=='stable' for x in a),sum(x['hi'][0]=='unstable' for x in a),sum(not x['hi_frozen_skip'] for x in a),sum((not x['hi_frozen_skip']) and x['hi'][0]=='unstable' for x in a)))
print("   w* range %.3f..%.3f, lmax range %.3f..%.3f"%(min(x['wstar'] for x in a),max(x['wstar'] for x in a),min(x['lmax'] for x in a),max(x['lmax'] for x in a)))
for x in a:
    if x['mid'][0]!='stable' or x['hi'][0]!='unstable': print('   N1a exception',x['r'],x['seed'],x['wstar'],x['mid'],x['hi'])
b=[x for x in N1 if x['conv'] and x['k']>x['r']]
print("N1b k>r: n=%d lmax>=3-1e-8: %d; w=0.7 unstable: %d; w=0.5 stable: %d"%(len(b),sum(x['lmax']>=3-1e-8 for x in b),sum(x['w07'][0]=='unstable' for x in b),sum(x['w05'][0]=='stable' for x in b)))
for x in b:
    if x['w07'][0]!='unstable' or x['w05'][0]!='stable': print('   N1b exception',x['r'],x['k'],x['seed'],x['w07'],x['w05'])
print("N2 not converged:",[(x['r'],x['k'],x['seed']) for x in N2 if not x['conv']])
c=[x for x in N2 if x['conv']]
print("N2: n=%d obstruction<1e-8: %d (max %.1e)"%(len(c),sum(x['obstruction']<1e-8 for x in c),max(x['obstruction'] for x in c)))
ok=0
for x in c:
    good=[t for t in x['near'] if t[1]<1e-12 and t[2]<1e-3]
    if good and all(t[0]==x['rankJ'] for t in good): ok+=1
print("   nearby exact points converged (res<1e-12, dist<1e-3): %d of %d points; rank equal at all converged in %d limits"%(sum(sum(1 for t in x['near'] if t[1]<1e-12 and t[2]<1e-3) for x in c),5*len(c),ok))
g=collections.defaultdict(list)
for x in N5: g[(x['r'],x['k'])].append(x['succ'])
print("N5 hf_0.5 success:",{k:"%d/%d"%(sum(v),len(v)) for k,v in sorted(g.items())})
S=[json.loads(l) for l in open(os.path.join(H,'res_n34.jsonl'))]
n3=[x for x in S if x['k']!=x['r']]; n4=[x for x in S if x['k']==x['r']]
print("N3 long budget: %d/%d reach 1e-6; its:"%(sum(x['succ_full'] for x in n3),len(n3)),sorted(x['it_full'] for x in n3 if x['succ_full'])[::5], 'fails ef',[ '%.1e'%x['ef'] for x in n3 if not x['succ_full']])
g=collections.defaultdict(list)
for x in n4: g[(x['w'],x['r'])].append(x['succ_full'])
print("N4 k=r raw w>2/3 full success:",{k:"%d/%d"%(sum(v),len(v)) for k,v in sorted(g.items())}, 'half success', sum(x['succ_half'] for x in n4),'/',len(n4))
