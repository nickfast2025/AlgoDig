"""Fix languages and choose ten labels using training-side coverage only."""
from pathlib import Path
from collections import Counter,defaultdict
import json,tarfile,csv,io,sys,hashlib
from acquire import LANGS,sha,acquire
def put(file,obj):file.write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding='utf8')
def get(file):return json.loads(file.read_text(encoding='utf8'))
def anon(x):return hashlib.sha256(x.encode('utf8')).hexdigest()
def partition(person):return 'test' if int(person[:16],16)%10<3 else 'train'
def countset(rows):
    tr=[(w,g) for w,g in rows if partition(g)=='train'];te=[(w,g) for w,g in rows if partition(g)=='test']
    a=Counter(w for w,g in tr);b=Counter(w for w,g in te)
    u=Counter(w for w,g in set(tr));v=Counter(w for w,g in set(te))
    return dict(train_n=len(tr),test_n=len(te),train_people=len({g for _,g in tr}),test_people=len({g for _,g in te}),
                train_min=min(a.values(),default=0) if len(a)==10 else 0,test_min=min(b.values(),default=0) if len(b)==10 else 0,
                train_min_people=min(u.values(),default=0) if len(u)==10 else 0)
def reason(sets):
    names=[('train_n',1000),('test_n',200),('train_people',40),('test_people',20),
           ('train_min',30),('train_min_people',8),('test_min',5)]
    return [k+'<'+str(v) for k,v in names if sets[k]<v]
def plan(archive,lang):
    books={};observed={};repeated=0;conflict=set()
    source=defaultdict(set)
    lines=0;bad=0
    with tarfile.open(archive,'r:gz') as tf:
        for split in ('train','dev','test'):
            people=set()
            file=lang+'_'+split+'.csv'
            for r in csv.DictReader(io.TextIOWrapper(tf.extractfile(file),encoding='utf-8-sig',newline='')):
                lines+=1
                name,word,flag,p=(r[k].strip() for k in ['LINK','WORD','VALID','SPEAKER'])
                if not name or not word or not p or p.lower() in ('na','unknown','nan','none','null') or flag.lower()!='true':
                    bad+=1;continue
                g=anon('mswc-person-1|'+p)[:24];people.add(g)
                sentence=Path(name).stem
                source[sentence].add(g)
                record=(word,g,sentence)
                if name in books:
                    if books[name]!=record:conflict.add(name)
                    repeated+=1
                else:books[name]=record
            observed[split]=people
    badsource={s for s,persons in source.items() if len(persons)>1}
    remaining={k:r for k,r in books.items() if k not in conflict and r[2] not in badsource}
    training=[(w,g) for w,g,s in remaining.values() if partition(g)=='train']
    freq=Counter(w for w,g in training);unique=Counter(w for w,g in set(training))
    labels=sorted(freq,key=lambda k:(-unique[k],-freq[k],k))[:10]
    selected={k:(labels.index(w),g,anon('mswc-utterance|'+s)[:24]) for k,(w,g,s) in remaining.items() if w in labels}
    pre=countset([(c,g) for c,g,_ in selected.values()])
    issue=reason(pre)
    if sum(min(freq[k],1000) for k in labels)<1000 and 'train_n<1000' not in issue:issue.append('capped_train_n<1000')
    obj=dict(language=lang,splits_sha256=sha(archive),rows=lines,invalid=bad,repeated_paths=repeated,
             conflicts_excluded=len(books)-len(remaining),original_train_test_groups=len(observed['train']&observed['test']),
             vocabulary=labels,train_word_counts=[freq[w] for w in labels],train_word_people=[unique[w] for w in labels],
             metadata=pre,unavailable=issue)
    assert len(selected)==pre['train_n']+pre['test_n']
    return obj,selected
def run(folder,path):
    path.mkdir(exist_ok=True,parents=True)
    keep=[]
    for name in LANGS:
        archive=folder/'splits'/(name+'.tar.gz')
        obj,_=plan(archive,name)
        put(path/(name+'.json'),obj)
        c=obj['metadata'];r=obj['unavailable']
        print(name,'file lines',obj['rows'],'train',c['train_n'],c['train_people'],'test',c['test_n'],c['test_people'],
              'overlap before regrouping',obj['original_train_test_groups'],'excluded' if r else 'eligible',','.join(r),flush=True)
        if not r:keep.append(name)
    put(path/'ready.json',keep)
    print('Languages ready for waveform audit',len(keep),keep,flush=True)
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))
