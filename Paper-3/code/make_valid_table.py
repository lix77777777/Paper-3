import os; HERE=os.path.dirname(os.path.abspath(__file__)); D=os.path.join(HERE,'data')+'/'
import json,collections
L=[json.loads(l) for l in open(D+'res_val.jsonl')]; V=[d for d in L if d['meth']!='r2']
c=collections.defaultdict(dict)
for d in V: c[(d['meth'],d['r'],d['k'])][d['seed']]=d   # dedupe r=4,k=8
names=[('par-gram','parallel'),('par-svd','parallel (SVD solves)'),('seq','sequential'),('raw','raw relaxed $w=\\tfrac12$'),('hat','normalized relaxed $w=\\tfrac12$')]
rows=[]
for r in (4,6,8):
    for i,(m,nm) in enumerate(names):
        cells=[]
        for j,k in enumerate((r,r+1,r+2,r+4,2*r)):
            if r==4 and j==4: cells.append('$=r{+}4$'); continue
            v=c[(m,r,k)].values(); H=sum(x['itH'] is not None for x in v); W=sum(x['itW'] is not None for x in v)
            cells.append(f'{H}/{W}')
        rows.append(('\\multirow{5}{*}{%d}'%r if i==0 else '')+' & '+nm+' & '+' & '.join(cells)+'\\\\')
    if r!=8: rows.append('\\midrule')
open(os.path.join(HERE,'..','paper','valid_table.tex'),'w').write('\n'.join(rows)+'\n'); print('\n'.join(rows))
