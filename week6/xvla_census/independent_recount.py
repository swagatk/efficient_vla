"""Independent recount of the X-VLA census (README "Diagnostic: X-VLA's base run and census"): imports nothing from the repo.

    python -I week6/xvla_census/independent_recount.py week6/xvla_census      # the folder that holds run1 and run1_replays

The committed copy has no logs, so the log line reads 0 there; independent_recount.txt was made from the full zip."""
import csv,json,re,sys,math
from pathlib import Path
from collections import Counter,defaultdict
D=Path(sys.argv[1]);R=D/"run1";Q=D/"run1_replays"
rd=lambda p:[{k:int(v) for k,v in r.items()} for r in csv.DictReader(open(p))]
p1={}
for t in range(10):
    rows=rd(R/f"p1/task_{t}/per_episode_base.csv")
    assert len(rows)==30 and {(r["task_id"],r["seed"]) for r in rows}=={(t,71000+t)}
    for r in rows: p1[t,r["init_state"]]=(r["success"],r["steps"])
F=[k for k,v in p1.items() if not v[0]]
order=sorted(F,key=lambda k:([q for q in sorted(F) if q[0]==k[0]].index(k),k[0]))
print("P1",sum(v[0] for v in p1.values()),"failed",len(F),"of which at 520 steps",sum(p1[k][1]==520 for k in F))
draws={};ids=set()
for i,(t,s) in enumerate(order):
    a=[]
    for part,js in ((1,range(8)),(2,range(8,32))):
        f=R/f"p2/task_{t}/screen{part}/state{s}/per_episode_sampled_state{s}.csv"
        if not f.exists(): assert part==2 and any(y for _,y,_ in a); continue
        assert part==1 or not any(y for _,y,_ in a)
        rows=rd(f); want={81000+40*i+j for j in js}
        assert {r["seed"] for r in rows}==want and len(rows)==len(want) and all((r["task_id"],r["init_state"])==(t,s) and 1<=r["steps"]<=520 for r in rows)
        assert all(r["success"] or r["steps"]==520 for r in rows) or print("early failure",t,s)
        a+=[(r["seed"]-1000,r["success"],r["steps"]) for r in rows]
    draws[t,s]=a; assert not ids&{q[0] for q in a}; ids|={q[0] for q in a}
assert len(list((R/"p2").rglob("*.csv")))==sum(1+(len(a)>8) for a in draws.values())
z=[k for k,a in draws.items() if not any(q[1] for q in a)]
n=len(F);k=len(z)
print("resistant",k,"of",n,sorted(z),"p rescued",sum(math.comb(n,i) for i in range(k+1))/2**n)
first=[sum(q[1] for q in a[:8]) for a in draws.values()]
print("draws",len(ids),"first-8 successes",sum(first),"of",8*n,"; hist",sorted(Counter(first).items()))
fx={0,1,4,6,7}
for nm,g in (("fixed",fx),("moving",set(range(10))-fx)):
    ks=[q for q in F if q[0] in g]; print(nm,len(ks),"resistant",sum(q in z for q in ks),"first-8",sum(sum(x[1] for x in draws[q][:8]) for q in ks),"/",8*len(ks))
conf=0
for (t,s) in order:
    if t in fx and (t,s) not in z:
        did,_,st=min(q for q in draws[t,s] if q[1])
        dr=[rd(Q/f"task_{t}/state{s}/draw/rep{i}/per_episode_sampled_state{s}.csv") for i in (1,2,3)]
        ps=[rd(Q/f"task_{t}/state{s}/p1seed/rep{i}/per_episode_base.csv") for i in (1,2,3)]
        assert all(len(x)==1 and x[0]["seed"]==1000+did for x in dr) and all(len(x)==1 and x[0]["seed"]==71000+t for x in ps)
        ok=all(x[0]["success"] for x in dr) and not any(x[0]["success"] for x in ps); conf+=ok
        print(t,s,"draw",did,"steps",st,[x[0]["steps"] for x in dr],"P1",p1[t,s],[(x[0]["success"],x[0]["steps"]) for x in ps],ok)
print("confirmed",conf,"replay files",len(list(Q.rglob("*.csv"))))
# logs against csv
bad=[f.name for f in (R/"logs").glob("*") if re.search(r"Traceback|Missing key|Unexpected key|size mismatch|Could not load|out of memory",f.read_text(errors="replace"))]
print("logs",len(list((R/"logs").glob("*"))),"bad",bad)
recs=[(f.relative_to(D).parts[1],json.loads(q)) for g in (R,Q) for f in g.rglob("provenance.jsonl") for q in open(f)]
print(Counter((a if a in("p1","slow","p2","harness") else "replay",r["git_commit"][:7],str(r["gpus"]),r["control_mode"],r["git_dirty"],r["settings"]["max_steps"]) for a,r in recs), "pkgs",len({json.dumps(r["packages"],sort_keys=True) for _,r in recs}))
for g in ("p2",): print("steps of successful draws",sorted(q[2] for a in draws.values() for q in a if q[1])[::15])
