"""Use the official test archives without changing their denominators. Never fit to test audio."""
from read_base import *
from collections import defaultdict,Counter
import math,tarfile,tempfile
import numpy as np
from threadpoolctl import threadpool_limits
sys.path.insert(0,str(ROOT/'commands35'))
from prepare_full import WIDTH,WORDS,code,sample,resample_poly,wavfile
from front import reduced
def ah(a):return code(np.ascontiguousarray(a,dtype='<f4').tobytes())
def vector(wav,x):
    assert x.ndim==1 and len(x)>=400
    y=resample_poly(x.astype('d'),1,2)
    if np.ptp(y)==0:
        # Fixed representation for any perfectly flat recording, preserving the test denominator.
        u=np.zeros(WIDTH,dtype='<f4')
        u[-2:]=[len(y)/8000,len(y)/8000]
        return code(wav),code(np.zeros(len(y),'<i2').tobytes()),ah(u),u
    h,pcm,c,m,t=sample(wav,y)
    u=np.concatenate([c[:,:10].ravel(),m.ravel(),t]).astype('<f4')
    return h,pcm,ah(u),u
def noises(num):
    rng=np.random.default_rng(28417)
    hz=np.fft.rfftfreq(16000,1./16000)
    for i in range(num):
        # Four deterministic families. No samples, noise profiles or amplitudes from the test set.
        slope=[0,.5,1.,.65][i%4]
        shape=(1+hz/rng.uniform(15.,190.))**(-slope)
        if i%4==3:
            for _ in range(3):
                center=np.exp(rng.uniform(np.log(48.),np.log(2800.)))
                shape*=1.+rng.uniform(3,30)*np.exp(-.5*((hz-center)/rng.uniform(1,25))**2)
        y=np.fft.irfft(np.fft.rfft(rng.standard_normal(16000))*shape)
        y=np.rint(y/np.max(np.abs(y))*rng.uniform(500.,16500.)).astype('<i2')
        yield y
def add_features(rows,mat):
    for i in range(0,len(rows),512):
        b=mat[i:i+512]
        feats=reduced(b[:,:280].reshape(len(b),28,10),10,.5)
        for r,x,f in zip(rows[i:i+len(b)],b,feats):
            assert r['full']==ah(x)
            r['feat']=ah(f);r['mel']=ah(x[280:2200])
            r['path_hash']=code(r['path'].encode('utf8'))
            r['id']=code((r['raw']+'|'+r['path_hash']).encode('ascii'))
def extras(archive,base,count,file,features):
    index={}
    for r in base:
        if r['split']=='test':
            index[r['path']]=r
    extra=[];constant=0
    with file.open('wb') as f:
        with tarfile.open(archive,'r|gz') as z:
            for obj in z:
                if not obj.isfile() or not obj.name.endswith('.wav'):continue
                path=Path(obj.name)
                label=path.parent.name
                assert label in WANTED
                wav=z.extractfile(obj).read()
                hz,x=wavfile.read(io.BytesIO(wav));assert hz==16000
                h,pcm,full,u=vector(wav,x);f.write(u.tobytes())
                constant+=int(np.ptp(x.astype('d'))==0)
                ref_id=''
                if label=='_silence_':
                    speaker='background'
                else:
                    word,stem=path.name.split('_',1) if label=='_unknown_' else (label,path.name)
                    ref=index[word+'/'+stem.replace('.wav.wav','.wav')]
                    ref_id=ref['raw']
                    # The separate official set right-pads short recordings. Recreate
                    # the original PCM only for the identity check, not for features.
                    if pcm!=ref['pcm']:
                        size=round(float(features[ref['offset'],-2])*16000)
                        assert any(400<=l<len(x) and not np.any(x[l:]) and
                            vector(wav,x[:l])[1]==ref['pcm'] for l in (size,size-1))
                    assert (WORDS[int(ref['word'])]==label or
                        (WORDS[int(ref['word'])] not in WANTED and label=='_unknown_'))
                    speaker=ref['speaker']
                extra.append(dict(path=obj.name,raw=h,pcm=pcm,full=full,speaker=speaker,source35=ref_id,
                         label=WANTED.index(label),split='test',offset=len(extra),source='extra'))
        assert len(extra)==4890 and sum(r['speaker']=='background' for r in extra)==408
        for i,y in enumerate(noises(count)):
            h,pcm,full,u=vector(y.tobytes(),y);f.write(u.tobytes())
            extra.append(dict(path='noise_'+str(i),raw=h,pcm=pcm,full=full,speaker='synth',label=10,
                 split='train',offset=len(extra),source='extra'))
    return extra,constant
def duplicate(rows):
    parents=list(range(len(rows)))
    def root(i):
        while i!=parents[i]:
            parents[i]=parents[parents[i]];i=parents[i]
        return i
    for k in ('raw','pcm','full','feat','mel'):
        known={}
        for i,r in enumerate(rows):
            if r[k] in known:parents[root(i)]=root(known[r[k]])
            else:known[r[k]]=i
    for i,r in enumerate(rows):
        other=rows[root(i)]
        assert r['speaker']==other['speaker'] and r['label']==other['label']
        r['cluster']=other['id']
    return len(set(r['cluster'] for r in rows))
def save(base,out,tag,train,test,matrices,constants):
    path=base/tag;path.mkdir(exist_ok=True,parents=True)
    labels=WORDS if tag=='words35' else WANTED
    # Legacy pilot overlap counts omitted from the portable release.
    initial=len(train)
    audit={}
    for k in ['raw','pcm','full','feat','mel','speaker']:
        testvalues={r[k] for r in test}
        audit[k]=sum(r[k] in testvalues for r in train)
        if audit[k]:train=[r for r in train if r[k] not in testvalues]
    assert all(not {r[k] for r in train}&{r[k] for r in test} for k in audit)
    info=dict(tag=tag,labels=labels,cross_check=audit,train_removed=initial-len(train),arrays={},
         test_flat=constants)
    assert len(test)==(11005 if tag=='words35' else 4890)
    for split,rows in [('train',train),('test',test)]:
        rows=sorted(rows,key=lambda r:(r['raw'],r['path_hash']))
        unique=duplicate(rows)
        assert len({r['id'] for r in rows})==len(rows) and {r['label'] for r in rows}==set(range(len(labels)))
        info[split]=dict(n=len(rows),unique=unique,people=len({r['speaker'] for r in rows}-{'synth','background'}),
                    noise=sum(r['speaker'] in ('background','synth') for r in rows))
        target=path/split;target.mkdir(exist_ok=True)
        (path/'keys').mkdir(exist_ok=True)
        key=path/'keys'/(split+'.csv')
        with key.open('w',newline='',encoding='ascii') as f:
            w=csv.writer(f);fields=['id','raw','pcm','full','feat','mel','speaker','label','cluster']
            if tag=='kws12' and split=='test':fields.append('source35')
            w.writerow(fields)
            w.writerows([r[k] for k in fields] for r in rows)
        info[split]['key']=sha(key)
        if split=='train':np.save(target/'y.npy',[r['label'] for r in rows])
        np.save(target/'ids.npy',[r['id'] for r in rows])
        for kind,l,h,shape in [('cep',0,280,(28,10)),('mel',280,2200,(40,48))]:
            dest=np.lib.format.open_memmap(target/(kind+'.npy'),mode='w+',dtype='f',shape=(len(rows),*shape))
            for j in range(0,len(rows),1024):
                v=np.stack([matrices[r['source']][r['offset'],l:h] for r in rows[j:j+1024]])
                assert np.isfinite(v).all()
                dest[j:j+len(v)]=v.reshape(len(v),*shape)
            dest.flush();del dest
        for file in sorted(target.glob('*.npy')):info['arrays'][split+'/'+file.name]=sha(file)
    print(tag,info['train']['n'],info['test']['n'],info['train']['unique'],info['test']['unique'],audit,'flat',constants,flush=True)
    put(out/(tag+'_inventory.json'),info)
def run(archive,source,work,out):
    assert sha(archive)==TEST_SHA
    for k,h in get(out/'base.json')['sources'].items():assert sha(ROOT/k)==h
    ck=get(out/'decoded.json');table=source/'wave_features.csv';data=source/'wave_features.bin'
    assert ck['manifest']==sha(table) and ck['raw']==sha(data)
    signatures={k:sha(ROOT/k) for k in ['standard/split_data.py','front.py']}
    record=out/'preparation.json'
    if record.exists():assert get(record)['sources']==signatures
    else:put(record,dict(utc=utc(),sources=signatures,archive=TEST_SHA))
    assert not (out/'protocol.json').exists()
    rows=csv_rows(table)
    for i,r in enumerate(rows):
        r.update(offset=i,source='base',label=int(r['word']))
    training=[r for r in rows if r['split']=='train']
    tests=[r for r in rows if r['split']=='test']
    assert len(training)==84843 and len(tests)==11005
    M=np.memmap(data,dtype='<f4',mode='r',shape=(len(rows),WIDTH))
    add_features(rows,M)
    positives=[dict(r,label=WANTED.index(WORDS[int(r['word'])])) for r in training if WORDS[int(r['word'])] in WANTED]
    others=[dict(r,label=11) for r in training if WORDS[int(r['word'])] not in WANTED]
    count=math.ceil(len(positives)/10)
    selected=sorted(others,key=lambda r:(r['raw'],r['path_hash']))[:count]
    extra=source/'additional.bin'
    vals,constant=extras(archive,rows,count,extra,M)
    N=np.memmap(extra,dtype='<f4',mode='r',shape=(len(vals),WIDTH))
    add_features(vals,N)
    table={'base':M,'extra':N}
    save(work,out,'kws12',positives+selected+vals[4890:],vals[:4890],table,constant)
    save(work,out,'words35',training,tests,table,0)
    print('Prepared the complete official test denominators.',flush=True)
if __name__=='__main__':
    with threadpool_limits(1):run(*map(Path,sys.argv[1:5]))
