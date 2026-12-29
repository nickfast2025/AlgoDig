"""Input preparation for isolated-digit recognition. No corpus statistics used."""
from zipfile import ZipFile
from pathlib import Path
import io,sys,hashlib
import numpy as np
from scipy.io import wavfile
from scipy.fft import dct,rfft
from scipy.ndimage import gaussian_filter1d
from scipy.signal import lfilter

def melbank():
    hz=np.linspace(0,4000,129)
    knots=np.geomspace(700+60,700+3900,34)-700
    up=(hz[None,:]-knots[:-2,None])/(knots[1:-1]-knots[:-2])[:,None]
    down=(knots[2:,None]-hz[None,:])/(knots[2:]-knots[1:-1])[:,None]
    return np.maximum(np.minimum(up,down),0)
WINDOW=np.hamming(200)
BANK=melbank()
T=28
def describe(raw):
    x=raw.astype('d')
    x-=x.mean()
    x=x/(np.abs(x).max()+1e-9)
    f=np.lib.stride_tricks.sliding_window_view(x,200)[::64]
    e=np.mean(f*f,axis=1)
    valid=np.flatnonzero(e>=e.max()*.005)
    a=max(0,valid[0]-1); b=min(len(f),valid[-1]+2)
    y=lfilter([1.,-.97],[1.],x)
    f=np.lib.stride_tricks.sliding_window_view(y,200)[::64][a:b]
    p=np.abs(rfft(f*WINDOW,n=256))**2
    mel=p@BANK.T
    spec=np.log(mel+mel.max()*1e-5+1e-12)
    c=dct(spec,axis=1,norm='ortho')[:,:20]
    c[:,0]=np.log(e[a:b]+1e-8)*3.
    c=gaussian_filter1d(c,max(.55,len(c)/T*.42),axis=0)
    t=np.linspace(0,len(c)-1,T)
    i=np.floor(t).astype(int)
    return (c[i]+(c[np.minimum(i+1,len(c)-1)]-c[i])*(t-i)[:,None]).astype('f')
def load(source,out):
    names=[]; xs=[]; digests=set()
    with ZipFile(source) as z:
        print('Archive',z.comment)
        for path in sorted(f for f in z.namelist() if f.endswith('.wav')):
            key=Path(path).stem
            sr,raw=wavfile.read(io.BytesIO(z.read(path)))
            assert sr==8000 and raw.ndim==1
            digests.add(hashlib.sha256(raw.tobytes()).digest())
            names.append(key);xs.append(describe(raw))
    assert len(digests)==len(xs)==3000
    y,who,idx=map(np.array,zip(*(s.split('_') for s in names)))
    assert len(np.unique(who))==6
    for spk in np.unique(who):
        assert (np.bincount(y[who==spk].astype(int))==50).all()
    np.savez(out,features=np.array(xs),names=names,y=y.astype(int),spk=who,index=idx.astype(int))
    print(np.shape(xs),np.unique(who))
def enhanced(F):
    # Per-recording normalization, with no access to other utterances.
    z=F-F.mean(axis=1,keepdims=True)
    z=z/(np.sqrt(np.mean(z*z,axis=1,keepdims=True))+.75)
    smooth=gaussian_filter1d(z,.72,axis=1)
    delta=gaussian_filter1d(smooth,1.,order=1,axis=1)
    return np.concatenate([smooth,delta*2.0],axis=2).astype('f')
if __name__=='__main__':load(*sys.argv[1:3])
