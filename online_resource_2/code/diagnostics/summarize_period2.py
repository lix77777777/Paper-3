# Compare the rerun with the archived Fig. 1 traces and summarize the one- and two-update motion.
# Usage: python3 summarize_period2.py fig1_period2.jsonl PATH/res_budget_r2.jsonl
import json, sys, numpy as np
new = {(x['r'], x['seed']): x for x in map(json.loads, open(sys.argv[1]))}
old = {(x['r'], x['seed']): x for x in map(json.loads, open(sys.argv[2]))}
dev = max(abs(a[i] - b[i]) / max(abs(b[i]), 1e-300) for key in old for a, b in zip(new[key]['hist'], old[key]['hist']) for i in (1, 2))
print('runs', len(new), 'max relative deviation of H,W from archived traces', dev)
for r in (3, 4):
    xs = [new[(r, s)] for s in range(20)]
    for f in ('med_d1', 'med_d2', 'med_ratio', 'med_d2_first', 'med_d2_second', 'W_min', 'W_max'):
        v = np.array([x[f] for x in xs]); print(r, f, 'min %.3g median %.3g max %.3g' % (v.min(), np.median(v), v.max()))
lo = np.array([min(x['med_W_even'], x['med_W_odd']) for x in new.values()]); hi = np.array([max(x['med_W_even'], x['med_W_odd']) for x in new.values()])
print('phase medians of W: lower phase %.3f-%.3f, upper phase %.3f-%.3f' % (lo.min(), lo.max(), hi.min(), hi.max()))
v = np.array([x['med_ratio'] for x in new.values()]); print('all', 'med_ratio min %.3g median %.3g max %.3g' % (v.min(), np.median(v), v.max()))
print('W at last check: min %.3f max %.3f' % (min(x['hist'][-1][2] for x in new.values()), max(x['hist'][-1][2] for x in new.values())))
