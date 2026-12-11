# Scores batch V8 (prereg/FROZEN_V8.md) from data/res_budget*.jsonl
import json, os
D=os.path.join(os.path.dirname(os.path.abspath(__file__)),'data')
R=[json.loads(l) for l in open(os.path.join(D,'res_budget.jsonl'))]
B=(100,300,1000,3000,6000,12000); cnt={}
for r in (4,6):
  for k in (r+1,r+2):
    x={d['seed']:d for d in R if d['r']==r and d['k']==k}; assert len(x)==40
    cnt[(r,k)]=[sum(1 for d in x.values() if d['itH'] and d['itH']<=b) for b in B]
    print('r=%d k=%d successes at budgets %s: %s'%(r,k,B,cnt[(r,k)]))
print('B1',cnt[(4,5)][-1]>=16,'B2',cnt[(6,7)][-1]>=26,'B3',max(cnt[(4,6)][-1],cnt[(6,8)][-1])<=8)
ref={(4,5):8,(6,7):21,(4,6):0,(6,8):1}; print('B4',all(abs(cnt[c][3]-ref[c])<=3 for c in ref),{c:(cnt[c][3],ref[c]) for c in ref})
R2=[json.loads(l) for l in open(os.path.join(D,'res_budget_r2.jsonl'))]
for r in (3,4):
  x=[d for d in R2 if d['r']==r]; assert len(x)==20
  print('r=%d k=%d: H<=1e-8 at round 2: %d/20; W<=1e-6 ever: %d/20; H(3000)>1e-3: %d/20; W(3000) %.2f..%.2f; KR ratio max %.1e'%(r,r*r,
   sum(d['H2']<=1e-8 for d in x),sum(d['itW'] is not None for d in x),sum(d['lastH']>1e-3 for d in x),
   min(d['hist'][-1][2] for d in x),max(d['hist'][-1][2] for d in x),max(d['krmin'] for d in x)))
F=[json.loads(l) for l in open(os.path.join(D,'fd_check.jsonl'))]; c=[x for x in F if x['conv']]
print('finite-difference check: %d points, max |eig diff| %.1e, multiplicity of -2 matches %d/%d'%(len(c),max(x['maxdiff'] for x in c),sum(x['m_fd']==x['m_theory'] for x in c),len(c)))
