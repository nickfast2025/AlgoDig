"""Decode only fixed words, audit duplicates, and separate answers from model inputs."""
from pathlib import Path
from collections import Counter,defaultdict
import sys,io,math,tarfile,csv,unicodedata,datetime
import numpy as np
import soundfile as sf
from threadpoolctl import threadpool_limits
from inventory import LANGS,sha,plan,put,get,partition,countset,reason
S=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(S/'blind'))
from prepare import sample,code,resample_poly
from front import reduced
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def sign(a):return code(np.ascontiguousarray(a,dtype='<f4').tobytes())
def take(x,records):
    # Each component connects recordings identical under any tested representation.
    parent=list(range(len(records)))
    def root(i):
        while i!=parent[i]:
            parent[i]=parent[parent[i]];i=parent[i]
        return i
    keys={};groups=defaultdict(list)
    for i,r in enumerate(records):
        for col,k in enumerate(r[:4]):
            if (col,k) in keys:parent[root(i)]=root(keys[col,k])
            else:keys[col,k]=i
    for i in range(len(records)):groups[root(i)].append(i)
    remove=Counter();kept=[]
    for items in groups.values():
        if len({tuple(records[i][4:6]) for i in items})!=1:
            remove['conflict']+=len(items);continue
        kept.append(min(items,key=lambda i:(records[i][0],records[i][6])))
        remove['same_group_duplicate']+=len(items)-1
    result={'train':[],'test':[]};freq=Counter()
    for i in sorted(kept,key=lambda i:records[i][0]):
        c,g=records[i][4:6];side=partition(g)
        if side=='train':
            if freq[c]>=1000:remove['over_cap']+=1;continue
            freq[c]+=1
        result[side].append(i)
    ids=result['train']+result['test']
    assert sum(remove.values())+len(ids)==len(x)
    for col in range(4):assert len(set(records[i][col] for i in ids))==len(ids)
    for col in (5,6):
        assert not {records[i][col] for i in result['train']}&{records[i][col] for i in result['test']}
    return result,{k:remove[k] for k in ('conflict','same_group_duplicate','over_cap')}
def decode(archive,selection):
    seen=set();bad=Counter();types=Counter();steps=[];records=[]
    canonical=lambda path:unicodedata.normalize('NFC',path)
    mapped={canonical(k):v for k,v in selection.items()}
    assert len(mapped)==len(selection)
    with tarfile.open(archive,'r|gz') as tar:
        for item in tar:
            if not item.isfile():continue
            path=canonical('/'.join(item.name.split('/')[-2:]))
            if path not in mapped:continue
            assert path not in seen;seen.add(path)
            content=tar.extractfile(item).read()
            try:
                x,rate=sf.read(io.BytesIO(content),always_2d=True,dtype='float64')
            except (sf.LibsndfileError,ValueError,EOFError):
                bad['decode']+=1;continue
            types[f'{rate}_ch{x.shape[1]}']+=1
            if len(x)<rate/40 or not np.isfinite(x).all():bad['invalid']+=1;continue
            x=x.mean(1)*32768.
            if np.ptp(x)==0:bad['constant']+=1;continue
            step=math.gcd(rate,8000)
            y=resample_poly(x,8000//step,rate//step)
            h,pcm,c,_,_=sample(content,y);c=c[:,:10].copy()
            steps.append(c);records.append([h,pcm,sign(c),None,*mapped[path]])
    bad['missing']=len(selection)-len(seen)
    assert sum(bad.values())+len(records)==len(mapped) and len(records)>0
    for p in range(0,len(steps),256):
        for j,a in enumerate(reduced(np.array(steps[p:p+256]),10,.5)):records[p+j][3]=sign(a)
    return np.asarray(steps,'f'),records,dict(bad),dict(types)
def process(base,out,name):
    root=base/'prepared'/name;dest=out/'inventory'/(name+'.json')
    info,selected=plan(base/'splits'/(name+'.tar.gz'),name)
    assert info==get(base/'metadata'/(name+'.json'))
    if info['unavailable']:
        info['eligible']=False;put(dest,info);return
    file=base/'audio'/(name+'.tar.gz')
    if dest.exists():
        obj=get(dest)
        assert sha(file)==obj['audio_sha256']
        for path,h in obj['arrays'].items():assert sha(root/path)==h
        return
    print(utc(),name,'start',len(selected),flush=True)
    x,r,bad,types=decode(file,selected)
    side,removed=take(x,r)
    post=countset([(r[i][4],r[i][5]) for i in side['train']+side['test']])
    info.update(audio_sha256=sha(file),soundfile=sf.__version__,libsndfile=sf.__libsndfile_version__,
                formats=types,unreadable=bad,removed=removed,final=post,unavailable=reason(post),arrays={})
    info['eligible']=not info['unavailable']
    if info['eligible']:
        for subset,idx in side.items():
            d=root/subset;d.mkdir(exist_ok=True,parents=True)
            np.save(d/'cep.npy',x[idx])
            np.save(d/'ids.npy',[r[i][0] for i in idx])
            if subset=='train':np.save(d/'labels.npy',np.asarray([r[i][4] for i in idx],np.int64))
            for key in sorted(d.glob('*.npy')):info['arrays'][key.relative_to(root).as_posix()]=sha(key)
            target=root/'keys'/(subset+'.csv')
            target.parent.mkdir(exist_ok=True,parents=True)
            with target.open('w',newline='',encoding='ascii') as f:
                w=csv.writer(f);w.writerow(['id','pcm','cep','features','label','group','source'])
                w.writerows(r[i] for i in idx)
            info[subset+'_sha256']=sha(target)
    put(dest,info)
    print(utc(),name,'prepared',post['train_n'],post['test_n'],'removed',bad,removed,'eligible',info['eligible'],flush=True)
def run(base,out,names):
    assert get(S/'many/record.json')['plan']==sha(S/'many/plan.md')
    (out/'inventory').mkdir(exist_ok=True,parents=True)
    files=['many/'+k for k in ['record.json','plan.md','acquire.py','inventory.py','sound_input.py']]+[
        'blind/prepare.py','front.py','features.py','audiomnist.py']
    prep=out/'preprocessing.json';src={p:sha(S/p) for p in files}
    if prep.exists():assert get(prep)['sources']==src
    else:put(prep,dict(utc=utc(),sources=src))
    assert not (out/'seal.json').exists()
    for name in names:
        assert name in LANGS
        process(base,out,name)
    print('Inventories available',len(list((out/'inventory').glob('*.json'))),flush=True)
if __name__=='__main__':
    with threadpool_limits(1):run(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3:] or LANGS)
