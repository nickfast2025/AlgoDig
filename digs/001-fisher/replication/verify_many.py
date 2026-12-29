"""Audit the fixed multi-language experiment, including every excluded language.
Default mode verifies the released archive without NumPy, PyTorch, audio or network access.
"""
from pathlib import Path
from collections import Counter,defaultdict
from statistics import fmean,median
import sys,datetime,math,csv,io,random,shutil
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'many'))
from inventory import get,put,sha,partition,countset,reason,LANGS
SEEDS=[17,29,43]
OLD=['static_global','static_time','fisher_global','fisher_time']
NETWORKS=['delta','pool']
MODELS=OLD+NETWORKS
PAIRS={'added':('fisher_time','fisher_global'),'before':('delta','fisher_global'),'after':('fisher_time','delta')}
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def cols(name):return [name] if name in OLD else [name+'_'+str(s) for s in SEEDS]
def rows(path):
    with path.open('r',encoding='ascii',newline='') as f:return list(csv.DictReader(f))
def sign(w,l):
    n=w+l
    return min(1.,2*sum(math.comb(n,k) for k in range(min(w,l)+1))/(2**n))
def interval(v):
    v=sorted(v)
    def q(t):
        e=(len(v)-1)*t;a=int(e)
        return v[a]+(e-a)*(v[a+1]-v[a])
    return [q(.025),q(.975)]
def holm(items):
    ss=sorted(items,key=lambda o:o['sign_p'])
    last=0.
    for i,o in enumerate(ss):
        last=o['holm_p']=min(1.,max(last,o['sign_p']*(len(ss)-i)))
def validate(out):
    files=['preprocessing.json','protocol.json']
    p=get(out/'protocol.json');a=get(out/'preprocessing.json')
    assert p['preprocessing']==sha(out/'preprocessing.json')
    assert p['languages']==LANGS and p['seeds']==SEEDS
    for manifest in (a,p):
        for k,v in manifest['sources'].items():assert sha(ROOT/k)==v,k
    assert get(ROOT/'many/record.json')['plan']==sha(ROOT/'many/plan.md')
    assert set(i.stem for i in (out/'inventory').glob('*.json'))==set(LANGS)
    accepted=[]
    for tag in LANGS:
        inv='inventory/'+tag+'.json';files.append(inv)
        info=get(out/inv)
        assert info['language']==tag and info['eligible']==(not info['unavailable'])
        assert info['unavailable']==reason(info.get('final',info['metadata'])) or info['unavailable']==['capped_train_n<1000']
        if 'final' in info:
            pre=info['metadata'];post=info['final']
            assert pre['train_n']+pre['test_n']==post['train_n']+post['test_n']+sum(info['removed'].values())+sum(info['unreadable'].values())
        if not info['eligible']:continue
        accepted.append(tag)
        path='pred/'+tag;files.extend([path+'.csv',path+'.json'])
        meta=get(out/(path+'.json'));pred=rows(out/(path+'.csv'))
        assert len(pred)==info['final']['test_n'] and sha(out/(path+'.csv'))==meta['predictions']
        assert meta['inputs']==dict(inventory=sha(out/inv),protocol=sha(out/'protocol.json'))
        names=[k for key in MODELS for k in cols(key)]
        assert list(pred[0])==['id']+names
        assert [t['id'] for t in pred]==sorted(set(t['id'] for t in pred))
        assert all(0<=int(r[k])<10 for r in pred for k in names)
        assert set(meta['classic'])=={'fisher','static'} and set(meta['neural'])==set(names[4:])
        assert all(m['n_iter']<=100 and len(m['weights'])==64 for m in meta['classic'].values())
        for k,m in meta['neural'].items():
            assert m['epochs']==22==len(m['training_loss']) and m['inputs']==meta['inputs'] and m['task']==tag
            assert m['parameters']==(22474 if k.startswith('delta') else 29386)
            assert k==m['model']+'_'+str(m['seed']) and m['training_n']==info['final']['train_n'] and len(m['weights'])==64
    for ext in ('csv','json'):assert set(i.stem for i in (out/'pred').glob('*.'+ext))==set(accepted)
    return dict(files={k:sha(out/k) for k in files},accepted=accepted)
def seal(out):
    q=validate(out)
    if not (out/'seal.json').exists():put(out/'seal.json',dict(utc=utc(),**q))
    assert check(out)==q['accepted']
    print('Sealed predictions before opening keys',q['accepted'],sha(out/'seal.json'),flush=True)
def check(out):
    s=get(out/'seal.json');s.pop('utc')
    assert s==validate(out)
    return s['accepted']
def keys_and_preds(out,tag,audit):
    inv=get(out/'inventory'/(tag+'.json'));data=[]
    for side in ('train','test'):
        path=out/'keys'/(tag+'_'+side+'.csv')
        assert sha(path)==inv[side+'_sha256']
        q=rows(path)
        assert len(q)==inv['final'][side+'_n'] and [r['id'] for r in q]==sorted(set(r['id'] for r in q))
        assert all(partition(r['group'])==side and 0<=int(r['label'])<10 for r in q)
        for k in ('group','source','id','pcm','cep','features'):
            audit[k][side].update(t[k] for t in q)
        data.append(q)
    train,test=data
    combo=train+test
    assert inv['final']==countset([(int(t['label']),t['group']) for t in combo])
    assert max(Counter(r['label'] for r in train).values())<=1000
    for k in ('id','pcm','cep','features'):assert len(set(t[k] for t in combo))==len(combo)
    for k in ('group','source'):assert not {t[k] for t in train}&{t[k] for t in test}
    pred=rows(out/'pred'/(tag+'.csv'))
    assert [r['id'] for r in test]==[r['id'] for r in pred]
    return train,test,pred
def calculate(train,test,pred):
    y=[int(t['label']) for t in test];n=len(y);truth=[r['group'] for r in test]
    labels=[int(t['label']) for t in train];counts=[labels.count(i) for i in range(10)]
    freq=[y.count(i) for i in range(10)];units=sorted(set(truth))
    index={g:i for i,g in enumerate(units)};npeople=len(units)
    byid=[index[g] for g in truth];tot=[byid.count(i) for i in range(npeople)]
    assert min(freq)>=5 and npeople>=20 and n>=200
    result=dict(n=n,train_n=len(train),train_people=len({r['group'] for r in train}),people=npeople,counts=freq,
                train_counts=counts,majority_train=freq[counts.index(max(counts))]/n,
                largest_person=max(tot)/n,models={},paired={})
    hits={};items={};words={}
    # Each model gets an integer numerator in thirds. Thus a tie with the mean of three runs is exact.
    for k in MODELS:
        fields=cols(k);f=len(fields)
        good=[sum(int(r[q])==d for q in fields)*(3//f) for r,d in zip(pred,y)]
        one=[0]*npeople;cats=[0]*10
        for i,d,t in zip(byid,y,good):one[i]+=t;cats[d]+=t
        runs=[sum(int(r[q])==d for r,d in zip(pred,y)) for q in fields]
        assert sum(one)==sum(good)==sum(cats)==sum(runs)*(3//f)
        hits[k]=one;items[k]=good;words[k]=cats
        result['models'][k]=dict(accuracy=sum(good)/(3*n),speaker=fmean(v/(3*s) for v,s in zip(one,tot)),
            word=fmean(v/(3*s) for v,s in zip(cats,freq)),runs=runs,word_hits_times_three=cats)
    new=items['fisher_time'];old=items['fisher_global']
    better=sum(b>a for a,b in zip(old,new));worse=sum(b<a for a,b in zip(old,new))
    a=sum(old)//3;b=sum(new)//3;assert b-a==better-worse
    result.update(fixed=better,broken=worse,net=b-a,wrong_before=n-a,wrong_after=n-b)
    for k in NETWORKS:
        raw=result['models'][k]['runs'];s=sum(raw)
        result[k+'_position']=dict(mean_cross=3*a<s<3*b,all_cross=all(a<r<b for r in raw),cross_count=sum(a<r<b for r in raw),
                        already=3*a>s,after=3*b>s,before_tie=3*a==s,after_tie=3*b==s,
                        reverse=3*b<s<3*a,still_below=3*a<s and 3*b<s)
    gaps={name:[u-v for u,v in zip(hits[a1],hits[b1])] for name,(a1,b1) in PAIRS.items()}
    rng=random.Random(7741);draws={k:[] for k in gaps}
    for _ in range(10000):
        samp=rng.choices(range(npeople),k=npeople)
        den=3*sum(tot[i] for i in samp)
        for k,g in gaps.items():draws[k].append(sum(g[i] for i in samp)/den)
    for k,(ka,kb) in PAIRS.items():
        z=gaps[k];w=sum(v>0 for v in z);l=sum(v<0 for v in z)
        wd=[u-v for u,v in zip(words[ka],words[kb])]
        loo=[(sum(z)-v)/(3*(n-size)) for v,size in zip(z,tot)]
        m=result['models']
        result['paired'][k]=dict(difference=sum(z)/(3*n),ci=interval(draws[k]),win=w,loss=l,tie=npeople-w-l,
             sign_p=sign(w,l),leave_person_out=[min(loo),max(loo)],word_win=sum(v>0 for v in wd),word_loss=sum(v<0 for v in wd),
             speaker_diff=m[ka]['speaker']-m[kb]['speaker'],word_diff=m[ka]['word']-m[kb]['word'])
    return result
def aggregate(tasks):
    A=list(tasks.values())
    holm([r['paired'][c] for r in A for c in PAIRS])
    by={k:{q:fmean(r['models'][k][q] for r in A) for q in ('accuracy','speaker','word')} for k in MODELS}
    result=dict(languages=len(A),total_test=sum(r['n'] for r in A),total_train=sum(r['train_n'] for r in A),
                average=by,paired={},position={},average_majority_train=fmean(r['majority_train'] for r in A))
    for k in PAIRS:
        z=[r['paired'][k] for r in A]
        diff=[q['difference'] for q in z]
        result['paired'][k]=dict(mean=fmean(diff),median=median(diff),win=sum(x>0 for x in diff),loss=sum(x<0 for x in diff),
                   tie=diff.count(0),holm_win=sum(q['holm_p']<.05 and q['win']>q['loss'] for q in z),
                   holm_loss=sum(q['holm_p']<.05 and q['win']<q['loss'] for q in z),
                   speaker_win=sum(q['speaker_diff']>1.e-12 for q in z),word_win=sum(q['word_diff']>1.e-12 for q in z),
                   low_positive=sum(q['ci'][0]>0 for q in z),drop_one_positive=sum(q['leave_person_out'][0]>0 for q in z))
    for k in NETWORKS:
        key=k+'_position'
        result['position'][k]={field:sum(r[key][field] for r in A) for field in A[0][key] if field!='cross_count'}
    return result
def make(out):
    tasks={};audit=defaultdict(lambda:defaultdict(set))
    for tag in check(out):
        tr,te,pred=keys_and_preds(out,tag,audit)
        tasks[tag]=calculate(tr,te,pred)
    summary=aggregate(tasks)
    counts={k:dict(train=len(v['train']),test=len(v['test']),shared=len(v['train']&v['test'])) for k,v in audit.items()}
    assert counts['group']['shared']==0
    return dict(summary=summary,language=tasks,across_languages=counts)
def table(d):
    entries=[]
    for tag,r in d['language'].items():
        m=r['models'];row={k:r[k] for k in ('train_n','train_people','n','people','wrong_before','wrong_after','fixed','broken','net')}
        row={**dict(language=tag),**row}
        for k in MODELS:
            for q in ('accuracy','word','speaker'):row[k+'_'+q]=m[k][q]
        for k in NETWORKS:
            for s,c in zip(SEEDS,m[k]['runs']):row[k+'_correct_'+str(s)]=c
            for q,v in r[k+'_position'].items():row[k+'_'+q]=int(v)
        for k in PAIRS:
            z=r['paired'][k]
            for q in ('difference','win','loss','tie','word_win','word_loss','sign_p','holm_p'):row[k+'_'+q]=z[q]
            row[k+'_low'],row[k+'_high']=z['ci']
        entries.append(row)
    stream=io.StringIO(newline='')
    w=csv.DictWriter(stream,list(entries[0]))
    w.writeheader();w.writerows(entries)
    return stream.getvalue().encode('utf-8-sig')
def registers(out):
    paths=['seal.json','metrics.json','languages.csv']+sorted(q.relative_to(out).as_posix() for q in (out/'keys').glob('*.csv'))
    return {k:sha(out/k) for k in paths}
def score(base,out):
    tasks=check(out)
    assert not (out/'scored.json').exists()
    (out/'keys').mkdir(exist_ok=True,parents=True)
    start=utc()
    for tag in tasks:
        for kind in ('train','test'):
            src=base/tag/'keys'/(kind+'.csv')
            assert sha(src)==get(out/'inventory'/(tag+'.json'))[kind+'_sha256']
            shutil.copyfile(src,out/'keys'/(tag+'_'+kind+'.csv'))
    d=make(out);put(out/'metrics.json',d)
    (out/'languages.csv').write_bytes(table(d))
    put(out/'scored.json',dict(utc=start,completed=utc(),files=registers(out)))
    print('Scored all tasks',d['summary'],flush=True)
def verify(out):
    audit=get(out/'scored.json')
    assert audit['files']==registers(out)
    d=make(out)
    assert d==get(out/'metrics.json') and table(d)==(out/'languages.csv').read_bytes()
    print('Multilingual tests verified',d['summary']['languages'],'of',len(LANGS),
         'improved',d['summary']['paired']['added']['win'],'crossed',d['summary']['position']['delta']['mean_cross'])
if __name__=='__main__':
    if len(sys.argv)==1:verify(ROOT/'many_results')
    elif sys.argv[1]=='seal':seal(Path(sys.argv[2]))
    elif sys.argv[1]=='score':score(Path(sys.argv[2]),Path(sys.argv[3]))
    elif sys.argv[1]=='verify':verify(Path(sys.argv[2]))
    else:raise ValueError('seal, score, or verify')
