import json,sys,os
from multiprocessing import Pool
import numpy as np
from rawrelax import run
R=[json.loads(l) for l in open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'data','res_raw.jsonl'))]
jobs=[(24,x['r'],x['k'],x['seed'],0.5,100000) for x in R if x['w']==0.5 and (x['r'],x['k']) in [(6,12),(8,16)] and not x['succ_full']]
jobs+=[(24,r,r,s,w,5000) for w in (0.75,0.9) for r in (4,6) for s in range(40)]
jobs=jobs[::-1]
with Pool(6) as p, open('res_n34.jsonl','w') as f:
    for x in p.imap_unordered(run,jobs): f.write(json.dumps(x)+"\n"); f.flush()
