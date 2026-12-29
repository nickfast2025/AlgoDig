"""Verify the reported MSWC contrasts with the standard library (Python 3.9+)."""
from pathlib import Path
import csv, math, statistics
from collections import defaultdict
folder=Path(__file__).resolve().parent
def rows(name):
    with (folder/name).open(encoding="utf-8-sig",newline="") as file:
        return list(csv.DictReader(file))
r=rows("languages.csv")
people=defaultdict(list)
for v in rows("speaker_counts.csv"):
    people[v["language"]].append([int(v[k]) for k in ("group","n","whole3","regional3","gru3","window_gru3")])
assert len(r)==len(people)==15
assert len({v[0] for a in people.values() for v in a})==1076
sums=lambda key:sum(int(x[key]) for x in r)
assert (sums("train_n"),sums("n"),sums("wrong_before"),sums("wrong_after"))==(51312,25554,4919,4376)
assert sums("fixed")==1107 and sums("broken")==564
assert sums("net")==sums("fixed")-sums("broken")==543
mean=statistics.mean
ps=[]
for a in r:
    lang=a["language"]
    group=people[lang]
    n=int(a["n"])
    assert sum(v[1] for v in group)==n and len(group)==int(a['people'])
    t=[sum(v[j] for v in group) for j in range(2,6)]
    w,h,g,p=t
    assert 3*(n-int(a["wrong_before"]))==w and 3*(n-int(a["wrong_after"]))==h
    assert h-w==3*int(a["net"])>0
    assert all(h-v[3]>w-v[2] for v in group)
    for j,key in enumerate(("fisher_global","fisher_time","delta","pool")):
        assert abs(t[j]/(3*n)-float(a[key+"_accuracy"]))<1e-10
        assert abs(mean(v[j+2]/(v[1]*3) for v in group)-float(a[key+"_speaker"]))<1e-10
    for key,b in (("delta",g),("pool",p)):
        seeds=[int(a[key+"_correct_"+str(k)]) for k in (17,29,43)]
        assert sum(seeds)==b
        assert int(w<b<h)==int(a[key+"_mean_cross"])
        assert sum(w<3*c<h for c in seeds)==int(a[key+"_cross_count"])
        assert int(all(w<3*c<h for c in seeds))==int(a[key+"_all_cross"])
    for key,i,j in (("added",3,2),("before",4,2),("after",3,4)):
        m=sum(v[i]>v[j] for v in group)
        l=sum(v[i]<v[j] for v in group)
        assert (m,l)==(int(a[key+"_win"]),int(a[key+"_loss"]))
        val=min(1.,2*sum(math.comb(m+l,z) for z in range(min(m,l)+1))/2**(m+l))
        ps.append((val,key,lang,float(a[key+"_holm_p"])))
last=0.
for j,(raw,key,lang,saved) in enumerate(sorted(ps)):
    last=max(last,min(1.,(len(ps)-j)*raw))
    assert abs(saved-last)<1e-10
    if last<.05:print("Holm",key,lang,round(last,7))
for kind in ("accuracy","speaker","word"):
    print(kind,[(key,round(100*mean(float(a[key+"_"+kind]) for a in r),2))
                for key in ("fisher_global","delta","fisher_time","pool")])
print("Mean / all-seed crossovers",[(k,sums(k+"_mean_cross"),sums(k+"_all_cross")) for k in ("delta","pool")])
print("Gain in percentage points",100*mean(float(a["added_difference"]) for a in r))
print("Net fewer errors",sums("net"))
