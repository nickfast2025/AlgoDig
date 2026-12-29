"""Check the original archive and official split files, separate blind inputs from keys.
Exclusion rules depend on data identity only, before any predictions.
"""
from pathlib import Path
import sys,os,time,json,tarfile,io,csv,hashlib,tempfile,zipfile,collections
import numpy as np
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'blind'))
from prepare import code,sample,resample_poly,wavfile
from data import digest
ARCHIVE_SHA='af14739ee7dc311471de98f5f9d2c9191b18aedfe957f4a6ff791c709868ff58'
WORDS=sorted(('backward bed bird cat dog down eight five follow forward four go happy house left learn marvin nine no off on '
              'one right seven sheila six stop three tree two up visual wow yes zero').split())
DIGITS='zero one two three four five six seven eight nine'.split()
assert len(set(WORDS))==35 and set(DIGITS)<=set(WORDS)
WIDTH=280+1920+2
def dump(p,o):p.write_text(json.dumps(o,indent=2),encoding='utf8')
def source_reference(base,mini):
    train=set()
    for k in range(1,25):
        with (base/'blind/train'/f'A_{k:02d}.csv').open() as f:
            train.update(row['pcm'] for row in csv.DictReader(f))
    assert len(train)==12000
    official=json.loads((ROOT/'extra_results'/'audit_mini.json').read_text())['source']
    assert official['source_sha256']==digest(mini)
    recording=set();persons=set();count=0
    with zipfile.ZipFile(mini) as z:
        for name in sorted(z.namelist()):
            p=Path(name)
            if p.suffix.lower()!='.wav' or p.name.startswith('.') or '__MACOSX' in p.parts:continue
            assert p.parent.name not in DIGITS and '_nohash_' in p.stem
            persons.add(code(('speech-group-v1|'+p.stem.split('_nohash_')[0]).encode())[:18])
            wav=z.read(name);rate,x=wavfile.read(io.BytesIO(wav))
            assert rate==16000
            y=resample_poly(x.astype('d'),1,2)
            recording.add(code(np.rint(y*30000/np.abs(y).max()).astype('<i2').tobytes()));count+=1
    assert count==8000
    return train,recording,persons

def load_archive(archive,raw):
    records=[];bad=[];seen=set();lists={};t=time.time()
    with raw.open('wb') as f,tarfile.open(archive,'r|gz') as z:
        for item in z:
            if not item.isfile():continue
            name=item.name.removeprefix('./')
            p=Path(name)
            if name in ('validation_list.txt','testing_list.txt'):
                key='test' if name.startswith('test') else 'dev'
                names=z.extractfile(item).read().decode('utf8').strip().splitlines()
                lists[key]=set(n.strip().removeprefix('./') for n in names)
                assert len(names)==len(lists[key])
                continue
            if p.suffix.lower()!='.wav' or p.parent.name=='_background_noise_':continue
            assert len(p.parts)==2 and p.parent.name in WORDS and '_nohash_' in p.stem
            assert name not in seen
            seen.add(name)
            group=code(('speech-group-v1|'+p.stem.split('_nohash_')[0]).encode())[:18]
            b=z.extractfile(item).read()
            try:rate,x=wavfile.read(io.BytesIO(b))
            except (ValueError,EOFError):
                bad.append([code(b),'unreadable']);continue
            assert rate==16000 and x.ndim==1
            if len(x)<400 or not np.ptp(x.astype('d')):
                bad.append([code(b),'short_or_constant']);continue
            y=resample_poly(x.astype('d'),1,2)
            h,pcm,cep,mel,lens=sample(b,y)
            u=np.concatenate([cep[:,:10].ravel(),mel.ravel(),lens]).astype('<f4')
            assert len(u)==WIDTH and np.isfinite(u).all()
            buf=u.tobytes()
            ah=code(buf)
            records.append((name,h,pcm,ah,group,WORDS.index(p.parent.name)))
            f.write(buf)
            if len(records)%5000==0:print('Extracted',len(records),'elapsed',round(time.time()-t,1),flush=True)
    assert len(lists)==2 and not (lists['test']&lists['dev']) and lists['test']|lists['dev']<=seen
    assert len(seen)==len(records)+len(bad)==105829
    return records,lists,bad,seen

def choose(records,lists,donor):
    kind=['test' if r[0] in lists['test'] else 'dev' if r[0] in lists['dev'] else 'train' for r in records]
    members=collections.defaultdict(set);pairs=collections.defaultdict(list)
    for i,row in enumerate(records):
        members[row[4]].add(kind[i])
        for h in row[1:4]:pairs[h].append(i)
    mixed={g for g,m in members.items() if len(m)>1}
    people={i for i,r in enumerate(records) if r[4] in mixed}
    conflict=set();duplicates=set();overlap=set()
    for entries in pairs.values():
        if len(entries)<2:continue
        if len({(kind[i],records[i][4],records[i][5]) for i in entries})>1:
            conflict.update(entries)
            if len({kind[i] for i in entries})>1:overlap.update(entries)
        else:
            duplicates.update(sorted(entries,key=lambda i:(records[i][1],records[i][0]))[1:])
    cross={i for i,r in enumerate(records) if r[2] in donor}
    blocked=people|conflict|cross|duplicates
    selected={k:sorted([i for i,v in enumerate(kind) if k==v and i not in blocked],key=lambda i:records[i][1]) for k in ('train','dev','test')}
    kept=set().union(*(set(q) for q in selected.values()))
    for j in [1,2,3]:assert len({records[i][j] for i in kept})==len(kept)
    assert not any({records[i][4] for i in selected[a]}&{records[j][4] for j in selected[b]}
                for a,b in [('train','test'),('dev','test'),('train','dev')])
    check=dict(mixed_speaker_groups=len(mixed),mixed_speaker_rows=len(people),conflict_rows=len(conflict),
         split_overlap_rows=len(overlap),duplicate_excess_rows=len(duplicates),donor_waveform_rows=len(cross),
         removed_unique_rows=len(blocked),remaining_unique=len(kept),kept_cross_split_person_and_waveform_overlap=0)
    return selected,check
def prepare(archive,mini,donor,base):
    assert digest(archive)==ARCHIVE_SHA
    train,old_files,old_people=source_reference(donor,mini)
    base.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory(dir=base) as temp:
        raw=Path(temp)/'features.bin'
        rows,lists,bad,seen=load_archive(archive,raw)
        selected,check=choose(rows,lists,train)
        info=dict(archive_sha256=ARCHIVE_SHA,mini_sha256=digest(mini),n_files=len(seen),bad=bad,audit=check,
                  classes=WORDS,original=dict(train=len(seen)-len(lists['dev'])-len(lists['test']),
                         dev=len(lists['dev']),test=len(lists['test'])),retained={})
        M=np.memmap(raw,dtype='<f4',mode='r',shape=(len(rows),WIDTH))
        for mode,indices in selected.items():
            known_people={rows[i][4] for i in indices}
            info['retained'][mode]=dict(n=len(indices),people=len(known_people),
                old_people=len(known_people&old_people),old_recordings=sum(rows[i][2] in old_files for i in indices))
            if mode=='dev':continue
            inputs=base/mode;inputs.mkdir(exist_ok=True)
            keys=base/'keys';keys.mkdir(exist_ok=True)
            codes=[rows[i][1] for i in indices];assert codes==sorted(codes)
            with (keys/(mode+'.csv')).open('w',newline='') as f:
                wr=csv.writer(f);wr.writerow(['id','group','label','prior_speaker','prior_audio'])
                for i in indices:
                    name,h,pcm,ah,g,y=rows[i]
                    wr.writerow([h,g,y,int(g in old_people),int(pcm in old_files)])
            np.save(inputs/'ids.npy',codes)
            if mode=='train':np.save(inputs/'y.npy',[rows[i][-1] for i in indices])
            for name,start,end,shape in [('cep',0,280,(28,10)),('mel',280,2200,(40,48)),('lengths',2200,2202,(2,))]:
                A=np.lib.format.open_memmap(inputs/(name+'.npy'),mode='w+',shape=(len(indices),*shape),dtype='f')
                for j in range(0,len(indices),1500):
                    ix=indices[j:j+1500];A[j:j+len(ix)]=M[ix,start:end].reshape(len(ix),*shape)
                A.flush();del A
        del M
    info['files']={m+'/'+p.name:digest(p) for m in ['train','test'] for p in sorted((base/m).glob('*.npy'))}
    assert set(p.name for p in (base/'test').iterdir())=={'cep.npy','mel.npy','ids.npy','lengths.npy'}
    dump(base/'inventory.json',info)
    print('Original',info['original'],'retained',info['retained'],'checks',check,flush=True)
if __name__=='__main__':
    with threadpool_limits(1):prepare(*map(Path,sys.argv[1:5]))
