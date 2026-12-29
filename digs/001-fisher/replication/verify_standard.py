"""Recompute both original Google Speech Commands test sets with the same scores and denominators."""
from pathlib import Path
import sys,math,random,statistics,shutil
from collections import Counter,defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent/'standard'))
from registry import *
PAIRS={'added':('fisher_time','fisher_global'),'before':('delta','fisher_global'),
       'after':('fisher_time','delta'),'vs_pool':('fisher_time','pool'),'vs_cnn':('fisher_time','dscnn')}
def pvalue(w,l):
    n=w+l
    return min(1.,2*sum(math.comb(n,k) for k in range(min(w,l)+1))/2**n)
def ci(seq):
    v=sorted(seq)
    def q(t):
        u=(len(v)-1)*t;j=int(u)
        return v[j]+(v[j+1]-v[j])*(u-j)
    return [q(.025),q(.975)]
def predictions(out,tag):
    files,ids=validate(out,tag)
    assert files==get(out/(tag+'_seal.json'))['files']
    inv=get(out/(tag+'_inventory.json'))
    train,test=[],[]
    for name,arr in [('train',train),('test',test)]:
        key=out/(tag+'_'+name+'_key.csv')
        assert sha(key)==inv[name]['key']
        arr.extend(csv_rows(key))
        assert len(arr)==inv[name]['n']==len({r['id'] for r in arr})
        assert len({r['cluster'] for r in arr})==inv[name]['unique']
        assert len({r['speaker'] for r in arr}-{'synth','background'})==inv[name]['people']
    for k in ('id','raw','pcm','full','feat','mel','speaker'):
        assert not {t[k] for t in train}&{t[k] for t in test},k
    assert [r['id'] for r in test]==ids
    if tag=='kws12':
        assert sum(t['speaker']=='background' for t in test)==408
        assert all((r['speaker'] in ('synth','background'))==(r['label']=='10') for r in train+test)
    # Pilot-key metadata is not included in the portable release.
    for name in ALGORITHMS:
        q=csv_rows(model_files(out,tag,name)[0])
        for t,r in zip(test,q):t.update(r)
    cols=[c for k in MODELS for c in fields(k)]
    seen={}
    for r in test:
        f=r['cluster'];values=[r[k] for k in ['label','speaker',*cols]]
        if f in seen:assert seen[f]==values,'Duplicate cluster predictions differ'
        seen[f]=values
    return test
def evaluate(rows,bootstrap):
    n=len(rows)
    y=[int(r['label']) for r in rows]
    labels=sorted(set(y));cat=[y.count(k) for k in labels]
    speaker=[r['speaker'] for r in rows];groups=sorted(set(speaker));m=len(groups)
    idx={k:j for j,k in enumerate(groups)};p=[idx[g] for g in speaker]
    sizes=[p.count(i) for i in range(m)]
    result=dict(n=n,groups=m,labels=labels,counts=cat,models={},paired={})
    hs={};raw={}
    for name in MODELS:
        f=fields(name);factor=3//len(f)
        hit=[factor*sum(int(r[k])==z for k in f) for r,z in zip(rows,y)]
        correct=[sum(int(r[k])==z for r,z in zip(rows,y)) for k in f]
        people=[0]*m;word=Counter()
        for g,d,t in zip(p,y,hit):people[g]+=t;word[d]+=t
        assert sum(people)==sum(hit)==sum(correct)*factor==sum(word.values())
        hs[name]=people;raw[name]=hit
        result['models'][name]=dict(accuracy=sum(hit)/(3*n),wrong=n-sum(hit)/3,runs=correct,
            macro_speaker=statistics.fmean(v/(3*size) for v,size in zip(people,sizes)),
            macro_word=statistics.fmean(word[k]/(3*y.count(k)) for k in labels),
            word_hits_times_three=[word[k] for k in labels])
    a=raw['fisher_global'];b=raw['fisher_time']
    result.update(fixed=sum(x<z for x,z in zip(a,b)),broken=sum(x>z for x,z in zip(a,b)),net=(sum(b)-sum(a))//3,
        word_fixed=[sum(x<z and t==w for x,z,t in zip(a,b,y)) for w in labels],
        word_broken=[sum(x>z and t==w for x,z,t in zip(a,b,y)) for w in labels])
    assert result['fixed']-result['broken']==result['net']
    for model in MODELS[2:]:
        v=result['models'][model]['runs']
        result[model+'_cross']=dict(mean_cross=sum(a)<sum(v)<sum(b),n_cross=sum(sum(a)<3*s<sum(b) for s in v),
                already=sum(a)>sum(v),after=sum(b)>sum(v),below=sum(b)<sum(v))
    diffs={k:[v-w for v,w in zip(hs[left],hs[right])] for k,(left,right) in PAIRS.items()}
    samples=defaultdict(list)
    if bootstrap:
        rng=random.Random(7741)
        for _ in range(10000):
            ix=rng.choices(range(m),k=m)
            count=3*sum(sizes[j] for j in ix)
            for k,v in diffs.items():samples[k].append(sum(v[j] for j in ix)/count)
    for k,v in diffs.items():
        w=sum(x>0 for x in v);l=sum(x<0 for x in v)
        q=dict(difference=sum(v)/(3*n),win=w,loss=l,tie=m-w-l,sign_p=pvalue(w,l))
        if bootstrap:q['ci']=ci(samples[k])
        result['paired'][k]=q
    return result
def make(out,tag):
    q=predictions(out,tag)
    dedup=[r for r in q if r['cluster']==r['id']]
    assert len(dedup)==get(out/(tag+'_inventory.json'))['test']['unique']
    scores=dict(all=evaluate(q,True),unique=evaluate(dedup,False))
    if tag=='kws12':
        speech=[r for r in q if r['speaker']!='background'];assert len(speech)==4482
        scores['voice']=evaluate(speech,True)
    return scores
def records(out,tag):
    return {k:sha(out/k) for k in [tag+s for s in ('_seal.json','_train_key.csv','_test_key.csv','_metrics.json')]}
def score(base,out,tag):
    assert tag in tasks and not (out/(tag+'_scored.json')).exists()
    files,_=validate(out,tag)
    assert get(out/(tag+'_seal.json'))['files']==files
    start=utc()
    for split in ('train','test'):shutil.copyfile(base/tag/'keys'/(split+'.csv'),out/(tag+'_'+split+'_key.csv'))
    d=make(out,tag)
    put(out/(tag+'_metrics.json'),d)
    put(out/(tag+'_scored.json'),dict(utc=start,completed=utc(),files=records(out,tag)))
    for name,q in d.items():
        print(tag,name,q['n'],{k:round(v['accuracy']*100,3) for k,v in q['models'].items()},q['net'],q['delta_cross'],flush=True)
def summarize(out):
    Q={}
    for tag in tasks:
        assert get(out/(tag+'_scored.json'))['files']==records(out,tag)
        a=get(out/(tag+'_metrics.json'))
        Q[tag]=a['voice' if tag=='kws12' else 'all']
    pairs=[dict(task=tag,pair=k,**r['paired'][k]) for tag,r in Q.items() for k in ('added','before','after')]
    last=0.
    for i,p in enumerate(sorted(pairs,key=lambda t:t['sign_p'])):
        p['holm_p']=last=min(1.,max(last,(len(pairs)-i)*p['sign_p']))
    ids={tag:csv_rows(out/(tag+'_test_key.csv')) for tag in tasks}
    old={r['raw']:r['speaker'] for r in ids['words35']}
    sel=[r for r in ids['kws12'] if r['speaker']!='background']
    assert len(sel)==4482 and all(old[r['source35']]==r['speaker'] for r in sel)
    assert sum(r['source35']!=r['raw'] for r in sel)==325
    return dict(test_speech_overlap=4482,right_padded=325,voice_only_holm=pairs)
def verify(out):
    for tag in tasks:
        assert get(out/(tag+'_scored.json'))['files']==records(out,tag)
        assert get(out/(tag+'_metrics.json'))==make(out,tag)
    assert get(out/'summary.json')==summarize(out)
    print('Both Google Speech Commands v2 tasks verified, 4,890 and 11,005 test files. Shared speech audited.')
if __name__=='__main__':
    if len(sys.argv)==1:verify(ROOT/'standard_results')
    elif sys.argv[1]=='score':score(Path(sys.argv[2]),Path(sys.argv[3]),sys.argv[4])
    elif sys.argv[1]=='summarize':
        out=Path(sys.argv[2]);put(out/'summary.json',summarize(out))
    elif sys.argv[1]=='verify':verify(Path(sys.argv[2]))
    else:raise ValueError(sys.argv[1])
