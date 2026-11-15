import json,collections
R=[json.loads(l) for l in open('res_robust.jsonl')]
C=collections.defaultdict(list)
for x in R: C[(x['fam'],x['d'],x['n'],x['r'],x['sigma'],x['alg'],x['k'])].append(x)
def rate(key): v=C[key]; return (sum(x['succ'] for x in v),len(v))
def r2(key): v=C[key]; return (sum((x['r2'] is not None and x['r2']<=1e-8) for x in v),len(v))
print("cell: fam d n r sigma alg | k: succ/N (median it)")
for key in sorted(C):
    v=C[key]; its=sorted(x['it'] for x in v if x['succ'])
    print(key, f"{sum(x['succ'] for x in v)}/{len(v)}", "med_it" , its[len(its)//2] if its else None, "maxT",max(x['T'] for x in v))
out=[]
def chk(name,cond,detail): out.append((name,"PASS" if cond else "FAIL",detail)); 
# E1
cells=[(n,r) for n in (24,48) for r in (4,6,8)]
e1=[(n,r,rate(("G",3,n,r,0.0,"par",r))) for n,r in cells]
chk("E1 k=r >=0.90",all(s/N>=0.9 for _,_,(s,N) in e1),e1)
e2=[(n,r,k,rate(("G",3,n,r,0.0,"par",k))) for n,r in cells for k in sorted({r+2,r+4,2*r,r*r-1})]
chk("E2 window <=0.05",all(s/N<=0.05 for *_,(s,N) in e2),[x for x in e2 if x[3][0]/x[3][1]>0.05])
e3=[(n,r,r2(("G",3,n,r,0.0,"par",r*r))) for n,r in cells]
chk("E3 k=r^2 2-round >=0.95",all(s/N>=0.95 for *_,(s,N) in e3),e3)
e4a=[(r,rate(("G",4,10,r,0.0,"par",r))) for r in (2,3)]
e4b=[(r,k,rate(("G",4,10,r,0.0,"par",k))) for r in (2,3) for k in sorted({r+2,2*r})]
e4c=[(r,r2(("G",4,10,r,0.0,"par",r**3)),r2(("G",4,10,r,0.0,"par",r**3-1))) for r in (2,3)]
chk("E4a order4 k=r >=0.8",all(s/N>=0.8 for _,(s,N) in e4a),e4a)
chk("E4b order4 window <=0.10",all(s/N<=0.10 for *_,(s,N) in e4b),e4b)
chk("E4c order4 2-round at r^3 >=0.9, at r^3-1 <=0.1",all(a[0]/a[1]>=0.9 and b[0]/b[1]<=0.1 for _,a,b in e4c),e4c)
e5a=[(r,rate(("G",3,24,r,1e-3,"par",r))) for r in (4,6)]; e5b=[(r,k,rate(("G",3,24,r,1e-3,"par",k))) for r in (4,6) for k in (r+2,2*r)]
chk("E5 noise k=r>=0.8",all(s/N>=0.8 for _,(s,N) in e5a),e5a); chk("E5 noise window<=0.10",all(s/N<=0.10 for *_,(s,N) in e5b),e5b)
e6a=[(r,rate(("W100",3,24,r,0.0,"par",r))) for r in (4,6)]; e6b=[(r,k,rate(("W100",3,24,r,0.0,"par",k))) for r in (4,6) for k in (r+2,2*r)]
chk("E6 W100 k=r>=0.7",all(s/N>=0.7 for _,(s,N) in e6a),e6a); chk("E6 W100 window<=0.10",all(s/N<=0.10 for *_,(s,N) in e6b),e6b)
e7=[(n,r,k,rate(("G",3,n,r,0.0,"seq",k))) for n,r in cells for k in (r+1,r+2)]
chk("E7 seq k=r+1,r+2 >=0.9",all(s/N>=0.9 for *_,(s,N) in e7),e7)
print("\n=== FROZEN SCORE ===")
for o in out: print(*o)
