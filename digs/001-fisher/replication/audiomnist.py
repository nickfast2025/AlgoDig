"""Extract non-identifying acoustic features from the public AudioMNIST zip.
Reads members in order, validating lengths and CRC-32. Never extracts paths to disk.
A complete 500-utterance speaker is the smallest admissible test unit.
"""
from pathlib import Path
from collections import Counter
import sys, argparse, csv, io, hashlib, struct, zlib, re, os, time
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly
from features import describe
from threadpoolctl import threadpool_limits
NAME=re.compile(r'^[^/]+/data/([0-9]{2})/([0-9])_([0-9]{2})_([0-9]{1,2})\.wav$')

def members(src):
    # GitHub codeload archives have local headers with known lengths and CRCs.
    with open(src,'rb') as f:
        while True:
            h=f.read(30)
            if len(h)<30:return
            magic,v,flag,method,t,d,crc,length,nbytes,ln,le=struct.unpack('<IHHHHHIIIHH',h)
            if magic in (0x02014b50,0x06054b50):return
            if magic!=0x04034b50 or flag & 9 or method not in (0,8):raise ValueError('Unexpected ZIP format')
            name=f.read(ln).decode('utf-8')
            f.seek(le,1)
            mo=NAME.fullmatch(name)
            if not mo:
                f.seek(length,1)
                continue
            sp,digit,who,n=mo.groups()
            assert sp==who and 1<=int(sp)<=60 and 0<=int(n)<50
            if length>2000000 or nbytes>2000000:raise ValueError('Unexpected file size')
            buf=f.read(length)
            if len(buf)<length:return
            b=zlib.decompress(buf,-15) if method==8 else buf
            if len(b)!=nbytes or zlib.crc32(b)!=crc:raise ValueError('CRC error '+name)
            yield sp,int(digit),int(n),b

def convert(src,dest,start=1,end=60):
    dest=Path(dest)
    dest.mkdir(parents=True,exist_ok=True)
    included=set();group={};t=time.time()
    for sp,digit,n,b in members(src):
        if not start<=int(sp)<=end:continue
        if (sp,digit,n) in included:raise ValueError('Duplicate recording ID')
        included.add((sp,digit,n))
        target=dest/(sp+'.npz')
        if target.exists():continue
        sr,y=wavfile.read(io.BytesIO(b))
        assert sr==48000 and y.ndim==1 and len(y)>1000,(sp,digit,n,sr,y.shape)
        level=float(np.max(np.abs(y.astype(float))))
        assert level>0
        x=resample_poly(y.astype(np.float64),1,6)
        features=describe(x)
        assert features.shape==(28,20) and np.isfinite(features).all()
        group.setdefault(sp,{})[(digit,n)]=(features,hashlib.sha256(b).hexdigest(),len(y))
        if len(group[sp])==500:
            rows=sorted(group.pop(sp).items())
            np.savez(target,features=np.stack([r[1][0] for r in rows]),names=[f'{d}_{sp}_{k}' for (d,k),_ in rows],
                     spk=[sp]*500,y=[d for (d,k),_ in rows],index=[k for (d,k),_ in rows],
                     digest=[val[1] for _,val in rows],length=[val[2] for _,val in rows])
            print('Prepared',sp,round(time.time()-t,1),'s',flush=True)
    print('Members seen',len(included),'incomplete speakers',[(k,len(v)) for k,v in group.items()])

def read(p,lo,hi):
    combined={}
    for s in range(lo,hi+1):
        with np.load(Path(p)/f'{s:02d}.npz',allow_pickle=False) as z:
            assert z['features'].shape==(500,28,20)
            assert np.array_equal(np.bincount(z['y']),[50]*10)
            assert set(z['spk'])=={f'{s:02d}'}
            for k in z.files:combined.setdefault(k,[]).append(z[k])
    return {k:np.concatenate(v) for k,v in combined.items()}

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('archive',type=Path)
    ap.add_argument('dir',type=Path)
    ap.add_argument('--start',type=int,default=1)
    ap.add_argument('--end',type=int,default=60)
    args=ap.parse_args()
    with threadpool_limits(limits=1):
        convert(args.archive,args.dir,args.start,args.end)
