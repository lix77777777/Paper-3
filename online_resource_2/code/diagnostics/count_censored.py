# Count, for each Table 2 cell, the undamped parallel runs that stopped 201 rounds
# after their first H hit without a W hit (rule in validate.py: break if t > itH+200).
# Reads the saved records only; no new simulation. Usage: python3 count_censored.py PATH/res_val.jsonl
import json, sys, collections
seen = {}
for line in open(sys.argv[1]):
    x = json.loads(line)
    if x['meth'] not in ('par-gram', 'par-svd'):
        continue
    seen[(x['meth'], x['r'], x['k'], x['seed'])] = x   # deduplicate repeated jobs
cells = collections.defaultdict(lambda: [0, 0, 0])      # H hits, W hits, stopped after H hit without W
for (m, r, k, s), x in sorted(seen.items()):
    c = cells[(m, r, k)]
    c[0] += x['itH'] is not None
    c[1] += x['itW'] is not None
    c[2] += (x['itH'] is not None and x['itW'] is None and x['T'] > x['itH'] + 200)
print('method r k H W stopped_after_H_without_W n_seeds')
for key in sorted(cells):
    n = sum(1 for kk in seen if kk[:3] == key)
    h, w, c = cells[key]
    if h or w:
        print(*key, h, w, c, n)
