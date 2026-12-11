# Remaining part B of batch V8 (k=r^2), split from budget.py after the first process was interrupted.
import sys; from budget import *
if __name__=="__main__":
    jobs=[(r,r*r,s,3000) for r in (3,4) for s in range(20)]
    with Pool(int(sys.argv[2])) as p, open(sys.argv[1],'w') as f:
        for x in p.imap_unordered(run,jobs,chunksize=1): f.write(json.dumps(x)+"\n"); f.flush()
