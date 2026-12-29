"""summarize.py [RESULTS_DIR] : print the numbers in the paper's synthetic-experiment tables."""
import glob,json,os,random,statistics as st,sys
D=sys.argv[1] if len(sys.argv)>1 else os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),"results")
load=lambda d:[json.load(open(f)) for f in sorted(glob.glob(os.path.join(D,d,"*.json")))]
def cell(V,cap):
    """Pooled median, 95% bootstrap interval resampling models, and mean; a miss counts as the cap."""
    V=[[n if hit else cap for n,hit in v] for v in V]; random.seed(0)
    b=sorted(st.median([x for _ in V for x in random.choice(V)]) for _ in range(1000)); a=[x for v in V for x in v]
    return f"{st.median(a):g} [{b[25]:g}, {b[974]:g}] mean {st.mean(a):.1f}"
print("FIVE VARIABLES"); A,B=load("five_node"),{(r["setting"],r["inst"]):r for r in load("five_node_untrained")}
for s in ("code","strong"):
    for g in ("Empty","PC","GES","GraN-DAG"):
        Q=[(r,r["starts"][g]) for r in A if r["setting"]==s and r["starts"][g]]
        if not Q: continue
        q=[x for _,x in Q]; U=[B[s,r["inst"]]["starts"][g] for r,_ in Q if (s,r["inst"]) in B]
        print(f"{s:6s} {g:8s} models {len(q)} depth {st.mean(x['depth'] for x in q):.1f} optimal {sum(x['depth']==0 for x in q)} reachable {sum(x['reachable'] for x in q)}"
              f" | uniform {cell([x['hits']['rp'] for x in q],100000)} | DDQN {cell([x['hits']['ddqn'] for x in q],100000)}"+(f" | untrained {cell([x['hits']['frozen'] for x in U],100000)}" if U else ""))
for title,d,groups in (("LARGER GRAPHS","larger_graphs",[(10,0,10),(20,0,10),(30,0,10)]),("NO-REPEAT RULE","no_repeat",[(10,0,10),(20,0,10),(20,10,30),(30,0,10)])):
    print(title); R={(r["p"],r["inst"],r["start"],r["pol"]):[(x["n"],x["hit"]) for x in r["runs"]] for r in load(d)}
    for p,lo,hi in groups:
        for g in ("Empty","GraN-DAG"):
            I=[i for i in range(lo,hi) if all((p,i,g,q) in R for q in ("uniform","untrained","ddqn"))]
            if not I: continue
            line=f"p={p} models {lo}-{hi-1} {g:8s}"
            for q in ("uniform","untrained","ddqn"): line+=f" | {q} {cell([R[p,i,g,q] for i in I],20000)} hits {sum(h for i in I for _,h in R[p,i,g,q])}/{sum(len(R[p,i,g,q]) for i in I)}"
            med=lambda q,J:st.median([n if h else 20000 for i in J for n,h in R[p,i,g,q]]); random.seed(0)
            b=sorted((lambda J:med("ddqn",J)/med("uniform",J))([random.choice(I) for _ in I]) for _ in range(2000))
            print(line+f" | DDQN/uniform {med('ddqn',I)/med('uniform',I):.2f} [{b[50]:.2f}, {b[1949]:.2f}] wins {sum(med('ddqn',[i])<med('uniform',[i]) for i in I)}/{len(I)}")
