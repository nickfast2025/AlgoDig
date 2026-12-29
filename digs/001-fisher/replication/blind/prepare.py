"""Build separate anonymous features and answer keys. No test-set normalization."""
from __future__ import annotations
from pathlib import Path
import sys,os,io,zipfile,hashlib,math,time,csv,argparse
import numpy as np
from scipy.signal import resample_poly,lfilter
from scipy.io import wavfile
from scipy.fft import rfft
from scipy.ndimage import gaussian_filter1d
from threadpoolctl import threadpool_limits
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from audiomnist import members
from features import describe, WINDOW

# Use the same 8 kHz input, trimming and frame boundaries as the MFCC branches.
HZ=np.linspace(0,4000,129)
K=np.geomspace(760,4600,42)-700
U=(HZ[None]-K[:-2,None])/(K[1:-1]-K[:-2])[:,None]
D=(K[2:,None]-HZ[None])/(K[2:]-K[1:-1])[:,None]
FB=np.maximum(np.minimum(U,D),0)
def mel(raw):
    x=raw.astype('d')
    x-=x.mean()
    x=x/(np.abs(x).max()+1e-9)
    f=np.lib.stride_tricks.sliding_window_view(x,200)[::64]
    e=np.mean(f*f,axis=1)
    valid=np.flatnonzero(e>=e.max()*.005)
    a=max(0,valid[0]-1); b=min(len(f),valid[-1]+2)
    y=lfilter([1.,-.97],[1.],x)
    win=np.lib.stride_tricks.sliding_window_view(y,200)[::64][a:b]
    p=np.abs(rfft(win*WINDOW,n=256))**2
    power=p@FB.T
    log=np.log(power+power.max()*1e-5+1e-12)
    sm=gaussian_filter1d(log,max(.35,len(log)/48*.35),axis=0)
    grid=np.linspace(0,len(sm)-1,48); idx=np.floor(grid).astype(int)
    spec=sm[idx]+(sm[np.minimum(idx+1,len(sm)-1)]-sm[idx])*(grid-idx)[:,None]
    spec=(spec-spec.mean())/(spec.std()+1.e-7)
    return spec.T.astype('f'),np.array([len(x)/8000,(b-a)*.008],dtype='f')
def code(b):
    return hashlib.sha256(b).hexdigest()
def sample(buf,raw):
    spec,duration=mel(raw)
    feat=describe(raw)
    assert np.isfinite(feat).all() and np.isfinite(spec).all()
    pcm=np.rint(raw.astype(float)*30000/np.abs(raw.astype(float)).max()).astype('<i2')
    return code(buf),code(pcm.tobytes()),feat,spec,duration
def save_group(key,group,cache):
    assert len(group)==500
    assert sorted(group)==[(d,k) for d in range(10) for k in range(50)]
    rows=sorted([(record[0],record[1],digit,k,*record[2:]) for (digit,k),record in group.items()])
    assert len({r[0] for r in rows})==len(rows)
    filename=cache/'input'/(key+'.npz')
    secret=cache/'truth'/(key+'.csv')
    with secret.open('w',encoding='utf-8',newline='') as f:
        w=csv.writer(f)
        w.writerow(['id','pcm','digit','trial'])
        w.writerows([r[:4] for r in rows])
    np.savez(filename.with_suffix('.part.npz'),ids=[r[0] for r in rows],
             cep=np.stack([r[4] for r in rows]),mel=np.stack([r[5] for r in rows]),
             lengths=np.stack([r[6] for r in rows]))
    filename.with_suffix('.part.npz').replace(filename)
    print('Encoded',key,len(rows),time.strftime('%H:%M:%S'),flush=True)
def encode_fsdd(src,cache):
    grouped={}
    with zipfile.ZipFile(src) as z:
        for p in sorted(t for t in z.namelist() if t.endswith('.wav')):
            d,s,k=Path(p).stem.split('_')
            if (cache/'input'/('F_'+s+'.npz')).exists():continue
            buf=z.read(p);sr,x=wavfile.read(io.BytesIO(buf))
            assert x.ndim==1 and sr==8000
            grouped.setdefault(s,{})[int(d),int(k)]=sample(buf,x)
    for who,g in grouped.items():save_group('F_'+who,g,cache)
    assert len(list((cache/'input').glob('F_*.npz')))==6
def encode_aud(src,cache,stop=60):
    grouped={};done={p.stem for p in (cache/'input').glob('A_*.npz')}
    for s,d,k,buf in members(src):
        if int(s)>stop:continue
        key='A_'+s
        if key in done:continue
        sr,x=wavfile.read(io.BytesIO(buf))
        assert sr==48000 and x.ndim==1 and np.abs(x.astype('d')).max()>0
        u=resample_poly(x.astype('d'),1,6)
        group=grouped.setdefault(key,{})
        assert (d,k) not in group
        group[(d,k)]=sample(buf,u)
        if len(group)==500:save_group(key,grouped.pop(key),cache)
    print('Complete input groups',len(list((cache/'input').glob('A_*.npz'))),flush=True)
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('fsdd',type=Path)
    ap.add_argument('audio',type=Path)
    ap.add_argument('cache',type=Path)
    ap.add_argument('--stop',type=int,default=60)
    a=ap.parse_args()
    for part in ['input','truth','train','models','guesses']:
        (a.cache/part).mkdir(exist_ok=True,parents=True)
    with threadpool_limits(limits=1):
        encode_fsdd(a.fsdd,a.cache)
        encode_aud(a.audio,a.cache,a.stop)
    # Only training labels go into the training-key directory. The loader requests
    # strictly the training speakers of its own experimental arm.
    import shutil
    for p in (a.cache/'truth').glob('*.csv'):
        if p.stem.startswith('F_') or int(p.stem[2:])<=24:
            shutil.copyfile(p,a.cache/'train'/p.name)
if __name__=='__main__':main()
