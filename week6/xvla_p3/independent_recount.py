"""Independent recount of the X-VLA constant-noise test (README "Third VLA: X-VLA, does constant noise solve its resistant
states?"): imports nothing from the repo.

    python -I week6/xvla_p3/independent_recount.py week6/xvla_p3 [week6/xvla_census/run1]

The committed copy has no logs, so the log line reads 0 there; independent_recount.txt was made from the full zip."""
import csv,json,re,sys,math
from pathlib import Path
from collections import Counter
R=Path(sys.argv[1])/"run1"
def rd(p): return [{k:int(v) for k,v in r.items()} for r in csv.DictReader(open(p))]
def cp(k,n):
    def root(f):
        a,b=0.,1.
        for _ in range(80):
            m=(a+b)/2
            if f(m): a=m
            else: b=m
        return a
    pm=lambda i,p: math.comb(n,i)*p**i*(1-p)**(n-i)
    lo=0. if k==0 else root(lambda p: sum(pm(i,p) for i in range(k,n+1))<.025)
    hi=1. if k==n else root(lambda p: sum(pm(i,p) for i in range(k+1))>.025)
    return f"{k}/{n} ({100*k/n:.1f}%, {100*lo:.1f}-{100*hi:.1f}%)"
# P1
p1={}
for t in range(10):
    rows=rd(R/f"p1/task_{t}/per_episode_base.csv")
    assert sorted((r["task_id"],r["seed"],r["init_state"]) for r in rows)==[(t,71000+t,s) for s in range(30,50)]
    for r in rows: p1[t,r["init_state"]]=(r["success"],r["steps"])
F=sorted(k for k,v in p1.items() if not v[0])
print("P1",cp(sum(v[0] for v in p1.values()),200),"failed",F,"at 520 steps",sum(p1[k][1]==520 for k in F))
rank=lambda ks:sorted(ks,key=lambda k:(sorted(q for q in ks if q[0]==k[0]).index(k),k[0]))
order=rank(F); seen=set(); z=[]; hist=[]
for i,(t,s) in enumerate(order):
    got=[]
    for part,js in ((1,range(8)),(2,range(8,32))):
        f=R/f"p2/task_{t}/screen{part}/state{s}/per_episode_sampled_state{s}.csv"
        if part==2 and any(got): assert not f.exists(); continue
        rows=rd(f); assert sorted(r["seed"] for r in rows)==[82200+40*i+j for j in js]
        assert all((r["task_id"],r["init_state"])==(t,s) for r in rows) and not seen&{r["seed"] for r in rows}
        seen|={r["seed"] for r in rows}; got+=[r["success"] for r in rows]
    hist.append(((t,s),sum(got),len(got))); z+=[(t,s)]*(not any(got))
print("screen",hist); print("resistant",z,cp(len(z),len(F)))
# selection
OLD=[(1,18),(6,14),(6,20),(9,13)]; sel=rank(OLD+z); scenes={}
for t,s in sel:
    r=json.load(open(R/f"p2/task_{t}/scene/scene_state{s}.json")); assert (r["task_id"],r["init_state"],r["noise_id"],r["seeds"])==(t,s,3000,[7000,7001])
    scenes[t,s]=(r["same"],r["moved"],r["actions"]["max"],r["outcomes"])
print("scenes",scenes)
# test
per={}; steps=[]; same_rows=0
for e,(t,s) in enumerate(sel):
    arms={}
    for arm in ("repeat","sampled"):
        rows=[r for b in range(4) for r in rd(R/f"p3/task_{t}/{arm}/state{s}_block{b}/per_episode_{arm}_state{s}.csv")]
        assert sorted(r["seed"] for r in rows)==[91000+100*e+j for j in range(40)] and all((r["task_id"],r["init_state"])==(t,s) for r in rows)
        assert all(1<=r["steps"]<=520 and (r["success"] or r["steps"]==520) for r in rows)
        arms[arm]={r["seed"]:(r["success"],r["steps"]) for r in rows}
        steps+=[(f"{t}/{s}",arm,k-1000,v[1]) for k,v in arms[arm].items() if v[0]]
    per[t,s]=[sum(v[0] for v in arms[a].values()) for a in ("repeat","sampled")]
assert len(list((R/"p3").rglob("*.csv")))==40
print("test [repeat, sampled] of 40",per); print("successes (state, arm, id, steps)",steps)
def p(strata):                       # P(sum of repeat >= seen) given each state's total: convolution of hypergeometrics
    d={0:1.0}
    for a,b in strata:
        m=a+b; h={k:math.comb(40,k)*math.comb(40,m-k)/math.comb(80,m) for k in range(max(0,m-40),min(40,m)+1)}
        n={}
        for x,px in d.items():
            for k,pk in h.items(): n[x+k]=n.get(x+k,0)+px*pk
        d=n
    return sum(v for k,v in d.items() if k>=sum(a for a,_ in strata))
v=list(per.values())
print("pooled repeat",cp(sum(a for a,_ in v),40*len(v)),"sampled",cp(sum(b for _,b in v),40*len(v)))
print(f"p {p(v):.4f} opposite {p([(b,a) for a,b in v]):.4f}")
for k in per: print("without",k,f"{p([per[q] for q in per if q!=k]):.4f}")
print("only noise changes",f"{p([per[q] for q in per if q[0] in (0,1,4,6,7)]):.4f}","census states",f"{p([per[q] for q in OLD]):.4f}")
print("reruns",[(str(f.relative_to(R).parent),[(r["success"],r["steps"]) for r in rd(f)]) for f in (R/"slow").rglob("*.csv")])
if len(sys.argv)>2:
    C=Path(sys.argv[2]); g=lambda q:[(r["seed"],r["success"],r["steps"]) for r in rd(q)]
    print("harness base equal to census",g(R/"harness/session0/base_a/per_episode_base.csv")==g(C/"harness/session0/a/per_episode_base.csv"),
          "repeat a==b",g(R/"harness/session0/repeat_a/per_episode_repeat_state0.csv")==g(R/"harness/session0/repeat_b/per_episode_repeat_state0.csv"),g(R/"harness/session0/repeat_a/per_episode_repeat_state0.csv"))
    pk=lambda d:{json.dumps(json.loads(q)["packages"],sort_keys=True) for f in d.rglob("provenance.jsonl") for q in open(f)}
    print("packages equal to census",pk(R)==pk(C),len(pk(R)))
logs=list((R/"logs").glob("*.log"))
bad=[f.name for f in logs if re.search(r"Traceback|Missing key|Unexpected key|size mismatch|Could not load|out of memory|Segmentation",f.read_text(errors="replace"))]
print("logs",len(logs),"bad",bad)
recs=[(f.relative_to(R).parts[0],json.loads(q)) for f in R.rglob("provenance.jsonl") for q in open(f)]
for k,n in sorted(Counter((a,r["git_commit"][:7],str(r["gpus"]),r["control_mode"],r["git_dirty"],r["settings"]["max_steps"],r["settings"]["n_action_steps"],r["settings"].get("family")) for a,r in recs).items(),key=str): print(n,k)
