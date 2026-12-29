"""Prepare the audio-only GRID benchmark. Paths are never handed to classifiers."""
from pathlib import Path
from collections import Counter,defaultdict
from scipy.io import wavfile
from scipy.signal import resample_poly,lfilter
from scipy.fft import dct,rfft
import numpy as np
import hashlib,zipfile,csv,json,re,io,sys,argparse
from threadpoolctl import threadpool_limits
WAV_MD5='4b3ac37b1a258f55d1eebe657de491a9'
ALIGN_MD5='df892a5adea6595339b331cc065501f9'
SLOTS=('bin lay place set','blue green red white','at by in with',
       'a b c d e f g h i j k l m n o p q r s t u v x y z',
       'zero one two three four five six seven eight nine','again now please soon')
VOCAB=sum([s.split() for s in SLOTS],[])
assert len(VOCAB)==len(set(VOCAB))==51
S=4
PAUSE=S*len(VOCAB)
def hashfile(p,algo='sha256'):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,algo).hexdigest()
def digest(b):return hashlib.sha256(b).hexdigest()
def dump(path,o):path.write_text(json.dumps(o,indent=2),encoding='utf8')
def get(path):return json.loads(path.read_text(encoding='utf8'))
def split(s):return 'train' if s<=20 else 'dev' if s<=24 else 'test'
def read_alignments(source):
    assert hashfile(source,'md5')==ALIGN_MD5
    names={};seen=set()
    with zipfile.ZipFile(source) as z:
        for filename in z.namelist():
            m=re.fullmatch(r'alignments/s([0-9]+)/([a-z0-9]+)\.align',filename)
            if not m:continue
            s,k=m.groups()
            sentences=z.read(filename).decode().strip().splitlines()
            r=[(int(a),int(b),w) for a,b,w in (line.split() for line in sentences if line.strip())]
            assert r[0][2]==r[-1][2]=='sil' and all(u[1]==v[0] for u,v in zip(r,r[1:]))
            words=[t for _,_,t in r[1:-1] if t!='sp']
            assert len(words)==6 and all(w in allowed.split() for allowed,w in zip(SLOTS,words))
            code=''.join(w[0] for w in words[:4])+('z' if words[4]=='zero' else str(SLOTS[4].split().index(words[4])))+words[5][0]
            assert k==code and k not in names and tuple(words) not in seen
            seen.add(tuple(words));names[k]=(int(s),words,r[1:-1])
    assert len(names)==34000
    return names
def matching(zipobj,labels):
    matching=defaultdict(list);map_s=defaultdict(set);allkeys=set()
    for o in zipobj.infolist():
        m=re.fullmatch(r'audio_25k/s([0-9]+)/([a-z0-9]+)\.wav',o.filename)
        if not m:continue
        s,k=m.groups();s=int(s)
        a,words,r=labels[k];map_s[s].add(a)
        assert k not in allkeys
        assert o.file_size==44+2*(501+r[-1][1]-r[0][0])
        allkeys.add(k);matching[s].append((o.filename,k))
    assert allkeys==set(labels)
    assert set(matching)==set(range(1,35)) and all(len(x)==1000 for x in matching.values())
    assert all(len(v)==1 for v in map_s.values())
    mapping={s:next(iter(v)) for s,v in map_s.items()}
    assert set(mapping.values())==set(matching)
    return matching,mapping

# 8 kHz. The count of analysis windows depends only on the waveform.
def filterbank():
    hz=np.linspace(0,4000,129)
    f=np.geomspace(760,4600,42)-700
    left=(hz[None]-f[:-2,None])/(f[1:-1]-f[:-2])[:,None]
    right=(f[2:,None]-hz[None])/(f[2:]-f[1:-1])[:,None]
    return np.maximum(np.minimum(left,right),0)
FB=filterbank()
WIN=np.hamming(200)
def cepstra(x):
    x=resample_poly(x.astype('d'),8,25)
    x-=x.mean()
    x/=max(np.abs(x).max(),1.e-8)
    frames=np.lib.stride_tricks.sliding_window_view(x,200)[::80]
    energy=np.log(np.mean(frames**2,axis=1)+1.e-8)
    y=lfilter([1.,-.97],[1.],x)
    f=np.lib.stride_tricks.sliding_window_view(y,200)[::80]*WIN
    amp=np.abs(rfft(f,256,axis=1))**2
    mel=amp@FB.T
    feat=dct(np.log(mel+max(mel.max()*1.e-7,1.e-12)),axis=1,norm='ortho')[:,:13].copy()
    feat[:,0]=energy
    feat-=feat.mean(axis=0)
    assert np.isfinite(feat).all()
    return feat.astype('f')
def reference_states(r):
    # Only training labels. Intra-word subdivisions are an initialization, not phoneme labels.
    blocks=[]
    for a,b,w in r:
        n=(b-a)//250
        assert b-a==n*250 and n>0
        if w=='sp':q=np.full(n,PAUSE,dtype=int)
        else:
            assert n>=S
            q=VOCAB.index(w)*S+np.floor((np.arange(n)+.5)*S/n).astype(int)
        blocks.append(q)
    return np.concatenate(blocks).astype('i2')
def decode(buf):
    sr,x=wavfile.read(io.BytesIO(buf))
    assert sr==25000 and x.ndim==1 and x.dtype==np.int16
    a=np.abs(x.astype('d')).max()
    assert a>0
    h=digest(np.rint(x.astype('d')*30000/a).astype('<i2').tobytes())
    return h,cepstra(x)
def build_group(s,items,labels,dest,read):
    training=s<=20
    data=[]
    for name,k in items:
        buf=read(name)
        rowid=digest(buf)
        p,feat=decode(buf)
        _,words,segs=labels[k]
        if training:
            target=reference_states(segs)
            assert len(target)==len(feat)
        else:target=None
        data.append((rowid,p,' '.join(words),feat,target))
    data.sort(key=lambda q:q[0])
    batch={'ids':np.array([r[0] for r in data]),'lens':np.array([len(r[3]) for r in data],dtype='i4'),
           'x':np.concatenate([r[3] for r in data])}
    if training:batch['states']=np.concatenate([r[4] for r in data])
    assert len(batch['x'])==sum(batch['lens'])
    folder=dest/split(s);folder.mkdir(exist_ok=True,parents=True)
    keydir=dest/'keys'/split(s);keydir.mkdir(exist_ok=True,parents=True)
    with (keydir/f'{s:02d}.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['id','pcm','words']);w.writerows(r[:3] for r in data)
    p=folder/f'{s:02d}.npz'
    np.savez(p.with_suffix('.part.npz'),**batch);p.with_suffix('.part.npz').replace(p)
    print('Prepared group',s,len(data),len(batch['x']),flush=True)
def audit(dest,mapping):
    counts=Counter();checks=defaultdict(Counter);speakers=defaultdict(set)
    raw=defaultdict(list);pcm=defaultdict(list);content=defaultdict(list)
    for s in range(1,35):
        group=split(s)
        with (dest/'keys'/group/f'{s:02d}.csv').open() as f:labels=list(csv.DictReader(f))
        with np.load(dest/group/f'{s:02d}.npz') as f:
            assert set(f.files)==({'ids','lens','x','states'} if group=='train' else {'ids','lens','x'})
            assert [r['id'] for r in labels]==list(f['ids']) and len(labels)==1000
            checks[group]['frames']+=int(sum(f['lens']))
        for r in labels:
            raw[r['id']].append(s);pcm[r['pcm']].append(s);content[r['words']].append(s)
        counts[group]+=len(labels);speakers[group].add(s)
    assert len(raw)==len(pcm)==len(content)==34000,'Review and remove conflicting records before training'
    meta=dict(counts=dict(counts),frame_counts=checks,audio_to_alignment=mapping,groups={k:sorted(v) for k,v in speakers.items()},
              audio_md5=WAV_MD5,alignment_md5=ALIGN_MD5,distinct_files=len(raw),distinct_pcm=len(pcm),distinct_sentences=len(content),
              mismatched_folder_count=sum(s!=a for s,a in mapping.items()),words=VOCAB)
    dump(dest/'audit.json',meta)
    print('All audio and transcript checks',counts)
def main(wav,align,dest):
    assert hashfile(wav,'md5')==WAV_MD5
    labels=read_alignments(align)
    with zipfile.ZipFile(wav) as f:
        groups,mapping=matching(f,labels)
        for s in range(1,35):
            build_group(s,groups[s],labels,dest,f.read)
    audit(dest,mapping)
if __name__=='__main__':
    with threadpool_limits(1):main(*map(Path,sys.argv[1:4]))
