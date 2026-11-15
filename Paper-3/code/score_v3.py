import os; HERE=os.path.dirname(os.path.abspath(__file__)); D=os.path.join(HERE,'data')+'/'
import json,numpy as np,collections
L=[json.loads(l) for l in open(D+'res_ghostx.jsonl')]
A=[d for d in L if d['task']=='A']; B=[d for d in L if d['task']=='B']; C=[d for d in L if d['task']=='C']
for r in (4,6):
    a=[d for d in A if d['r']==r]; s=[d for d in a if d['succ']]
    h6=[d for d in a if d['it6'] is not None]
    print('A r',r,'succ<=1e-10',len(s),'/20; reached 1e-6:',len(h6),'; emin of non-succ:',sorted('%.1e'%d['emin'] for d in a if not d['succ']))
    for d in s: print('   succ',d['seed'],'it',d['it'],'krmin %.1e'%d['krmin'],'ghost',d['ghost'],'dup',d['dup'],'mincos %.4f'%d['min_true_cos'],'ratio %.1e'%d['ghostnorm_ratio'])
    for d in h6:
        c=d['c6']; print('   at1e-6',d['seed'],'it6',d['it6'],'krmin %.1e'%c['krmin'],'ghost',c['ghost'],'dup',c['dup'],'mincos %.4f'%c['min_true_cos'],'ratio %.1e'%c['ghostnorm_ratio'],'maxcoef %.1e'%c['maxcoef'])
S=[d for d in A if d['succ']]
print('G1 succ total',len(S),'vs 17 ->','PASS' if abs(len(S)-17)<=2 else 'FAIL')
print('G2', all(d['krmin']<=1e-6 and (d['ghost'] or d['dup']) for d in S) if S else 'vacuous')
print('G3', all(d['min_true_cos']>=0.999 for d in S) if S else 'vacuous')
for g in (1,2,3):
    b=[d for d in B if d['g']==g]; print('B g',g,'succ',sum(d['succ'] for d in b),'/10; emin of fails',sorted('%.1e'%d['emin'] for d in b if not d['succ']),'e0 median %.1e'%np.median([d['e0'] for d in b]))
print('B PASS?', [abs(sum(d['succ'] for d in B if d['g']==g)-t)<=1 for g,t in ((1,9),(2,4),(3,2))])
for r in (4,6):
    c=[d for d in C if d['r']==r]; print('C r',r,'noise-free tol1.5e-3 succ',sum(d['succ'] for d in c),'/',len(c), 'PASS' if sum(d['succ'] for d in c)<=10 else 'FAIL')
