"""Summaries for the displays of the BIT article and Online Resource 1, from the saved results in data/.

    python3 summarize_article.py

Display numbers refer to the submitted article and Online Resource 1. Every count is taken over
distinct (method, rank, width, seed) records: in the validation batch the r=4 job with k=r+4=2r=8
was run twice and is counted once here. reproduce.py and the score_*.py scripts are the historical
summaries written for earlier drafts; their headings use earlier display numbers and score_v.py
counts the repeated r=4, k=8 job twice.
"""
import collections
import json
import os

import numpy as np

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')


def load(name):
    with open(os.path.join(D, name)) as f:
        return [json.loads(line) for line in f]


def distinct(records, *fields):
    runs = {}
    for row in records:
        key = tuple(row[field] for field in fields)
        if key in runs:
            # Duplicates in the historical validation file differ only in runtime.
            previous = runs[key]
            if any(previous.get(f) != row.get(f) for f in (previous.keys() | row.keys()) - {"sec"}):
                raise ValueError(f"Conflicting records for {fields} = {key}")
        else:
            runs[key] = row
    return list(runs.values())


print('== Table 2: validation runs, n=24, seeds 0-19, first hits H/W (distinct seeds) ==')
val = distinct(load('res_val.jsonl'), 'meth', 'r', 'k', 'seed')
runs = [d for d in val if d['meth'] != 'r2']
cell = collections.defaultdict(list)
for d in runs:
    cell[(d['meth'], d['r'], d['k'])].append(d)
names = [('par-gram', 'parallel, Gram solves'), ('par-svd', 'parallel, SVD solves'), ('seq', 'sequential'),
         ('raw', 'damped, raw'), ('hat', 'damped, normalized')]
print('widths: r, r+1, r+2, r+4, 2r')
for r in (4, 6, 8):
    widths = {'r': r, 'r+1': r + 1, 'r+2': r + 2, 'r+4': r + 4, '2r': 2 * r}
    for meth, label in names:
        row = []
        for width, k in widths.items():
            if r == 4 and width == '2r':
                row.append('=r+4')
                continue
            v = cell[(meth, r, k)]
            proposal_hits = sum(x['itH'] is not None for x in v)
            iterate_hits = sum(x['itW'] is not None for x in v)
            stopped = sum(x['itH'] is not None and x['itW'] is None and x['T'] == x['itH'] + 201
                          for x in v if meth in ('par-gram', 'par-svd'))
            entry = f'{proposal_hits}/{iterate_hits}'
            if stopped:
                entry += f' ({stopped})'
            row.append(f'{entry} [n={len(v)}]')
        print('r=%d %-22s %s' % (r, label, '  '.join(row)))
fail = [d for d in runs if d['meth'] == 'par-gram' and d['k'] >= d['r'] + 2]
eh = [d['eH'] for d in fail]
print('parallel (Gram) runs with r+2<=k<=2r: %d, H hits %d, final H %.4g..%.4g, median %.4g'
      % (len(fail), sum(d['itH'] is not None for d in fail), min(eh), max(eh), np.median(eh)))

print('\n== Section 6.1, Table S1, V6: square width, round-two H over the 60 validation runs ==')
r2 = [d for d in val if d['meth'] == 'r2']
h2 = [next(s['explicit'] for s in d['rounds'] if s['round'] == 2) for d in r2]
print('runs %d, max round-two H %.6g (check_round_two.py replays mode 1 separately)' % (len(r2), max(h2)))

print('\n== Table S3: every-round budget study, cumulative first H hits ==')
bud = distinct(load('res_budget.jsonl'), 'r', 'k', 'seed')
for r, k in ((4, 5), (6, 7), (4, 6), (6, 8)):
    x = [d for d in bud if d['r'] == r and d['k'] == k]
    print((r, k), len(x), [sum(1 for d in x if d['itH'] and d['itH'] <= b) for b in (100, 300, 1000, 3000, 6000, 12000)])

print('\n== Section 6.3, Table 3, Table S4: spectra at refined numerical fits ==')
fx = distinct(load('res_fixed.jsonl'), 'src', 'r', 'k', 'seed')
seq = [d for d in fx if d['src'] == 'seq']
nd = [d for d in seq if 'n_m2' in d]
tr = [d for d in fx if d['src'] == 'true' and 'n_m2' in d]
print('sequential runs %d, refined fits %d, not reached at checked rounds %d; k=r true decompositions %d'
      % (len(seq), len(nd), sum(d.get('res') is None for d in seq), len(tr)))
mult = collections.Counter()
for d in nd:
    m = d['n_m2'] - d['k']
    b = max(d['r'] - d['dim_inter'], (3 * d['r'] - 1) * d['k'] - 2 * d['r'] ** 3, 1)
    mult['eq' if m == b else 'gt' if m > b else 'LT'] += 1
print('multiplicity of -2 in L_Q versus bound:', dict(mult))
print('fits with an eigenvalue in (-2+1e-6, -1-1e-6): %d of %d' % (sum(d['n_open'] > 0 for d in nd), len(nd)))
print('largest modulus of the linearized sequential map over %d points: %.16g' % (len(nd + tr), max(d['seqmax'] for d in nd + tr)))

print('\n== Section S4.4: raw damped runs, long budget and rates ==')
n34 = [d for d in distinct(load('res_n34.jsonl'), 'w', 'r', 'k', 'seed') if d['k'] != d['r']]
hit = sorted(d['it_full'] for d in n34 if d['succ_full'])
rest = [d['ef'] for d in n34 if not d['succ_full']]
print('long budget (normal-equation flag): %d/%d flagged, rounds %d..%d; others end at %.4g..%.4g'
      % (len(hit), len(n34), min(hit), max(hit), min(rest), max(rest)))
rate = [d for d in distinct(load('res_rate.jsonl'), 'r', 'k', 'seed') if d.get('conv') and d.get('emp_rate') is not None]
rel = [abs(d['emp_rate'] - d['theory_rate']) / d['theory_rate'] for d in rate]
gap = [abs(d['emp_rate'] - d['theory_rate']) / (1 - d['theory_rate']) for d in rate]
print('rates: %d runs, max relative error %.6f, max error/(1-rho) %.6f, median %.3g'
      % (len(rate), max(rel), max(gap), np.median(gap)))

print('\n== Section S4.4: obstruction and nearby exact points (batch 4, N2) ==')
n2 = distinct((d for d in load('res_n125.jsonl') if d['task'] == 'N2'), 'r', 'k', 'seed')
c = [d for d in n2 if d['conv']]
good = [[t for t in d['near'] if t[1] < 1e-12 and t[2] < 1e-3] for d in c]
print('limits %d of %d attempted, max obstruction %.3g; accepted projections %d of %d; limits with one %d, all ranks equal %d'
      % (len(c), len(n2), max(d['obstruction'] for d in c), sum(map(len, good)), 5 * len(c),
         sum(1 for g in good if g), sum(1 for d, g in zip(c, good) if g and all(t[0] == d['rankJ'] for t in g))))
print('limits with five accepted projections:', sum(len(g) == 5 for g in good))

print('\n== Section S4.1: undamped unnormalized iteration at k=r+1 ==')
with open(os.path.join(D, 'unnorm_drift.json')) as f:
    drift = distinct(json.load(f), 'r', 'seed')
print('runs %d, first round with a column norm outside [1e-8,1e8]:' % len(drift), dict(collections.Counter(d['first'] for d in drift)))
continuous = (d for d in load('res_explicit_check.jsonl') if d.get('part') == 'C' and not d['norm'])
cont = distinct(continuous, 'r', 'k', 'seed')
print('continuation with a 3000-round cap: stopped (solve failure or nonfinite) at rounds', dict(collections.Counter(d['stop'] for d in cont if d['stop'])),
      '| all factors zero at budget:', sum(d['stop'] is None and d['maxabs'] == 0.0 for d in cont), 'of', len(cont))
