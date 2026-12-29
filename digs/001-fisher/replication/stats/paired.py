"""Reproduce exploratory paired, pooled-ID bootstrap intervals. Requires only Python 3 and NumPy."""
import numpy as np, csv
from pathlib import Path
with (Path(__file__).resolve().parent/'speaker_counts.csv').open(newline='',encoding='ascii') as f:
    table=list(csv.DictReader(f))
lang=sorted({r['language'] for r in table})
people=sorted({int(r['group']) for r in table})
P,L=len(people),len(lang)
assert P==1076 and L==15
A=np.zeros((P,L,5),'d')
for r in table:
    a=A[int(r['group']),lang.index(r['language'])]
    assert not a[0]
    a[:]=[int(r[i]) for i in ('n','whole3','regional3','gru3','window_gru3')]
assert A[:,:,0].sum()==25554
print('Clips per language',list(zip(lang,A[:,:,0].sum(0).astype(int))))
def paired(a):
    n=a[:,:,0];assert (n>0).all()
    scores=(a[:,:,1:]/(3.*n[:,:,None])).mean(1)*100.
    w,t,g,p=scores.T
    return np.stack((t-w,t-g,t-p,p-g,(t-w)-(p-g)),axis=1)
rng=np.random.default_rng(38017)
point=paired(A.sum(0)[None])[0]
draws=[]
for step in range(100):
    ids=rng.integers(0,P,size=(200,P))
    count=np.stack([np.bincount(x,minlength=P) for x in ids])
    a=(count@A.reshape(P,-1)).reshape(len(ids),L,5)
    draws.append(paired(a))
lo,hi=np.quantile(np.concatenate(draws),[.025,.975],axis=0)
for label,row in zip(['Freg-Fwhole','Freg-G','Freg-Greg','Greg-G','interaction'],np.stack([point,lo,hi],axis=1)):
    print(label,*['%.6f'%v for v in row])
