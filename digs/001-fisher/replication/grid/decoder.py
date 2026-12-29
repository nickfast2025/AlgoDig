"""Shared left-to-right word loop decoder, optional position grammar, and edit distance."""
from context import *
import math
NEG=-1.e20
C=len(VOCAB)
def edit(ref,hyp):
    # (total, substitutions, deletions, insertions); prioritize substitution in a tie.
    row=[(k,0,0,k) for k in range(len(hyp)+1)]
    for i,a in enumerate(ref,1):
        prev=row;row=[(i,0,i,0)]
        for j,b in enumerate(hyp,1):
            v=prev[j-1]
            if a==b:row.append(v);continue
            d=prev[j];h=row[-1]
            paths=[(v[0]+1,v[1]+1,v[2],v[3]),(d[0]+1,d[1],d[2]+1,d[3]),(h[0]+1,h[1],h[2],h[3]+1)]
            row.append(min(paths,key=lambda x:x[0]))
    return row[-1]
def errors(truth,hyp):
    assert len(truth)==len(hyp)
    a=np.array([edit(t,g) for t,g in zip(truth,hyp)],dtype='i8')
    err,sub,dele,ins=map(int,a.sum(0))
    words=sum(map(len,truth))
    assert err==sub+dele+ins
    return dict(n=len(truth),words=words,error=err,sub=sub,delete=dele,insert=ins,wer=err/words,
                exact=int((a[:,0]==0).sum()),sentence_accuracy=float((a[:,0]==0).mean()))
def viterbi(E,lens,stay,pause,scale,bonus,grammar=False,return_spans=False):
    # The free path has no reference token count or lexicon-position information.
    # All 51 words can start, follow or end it. Optional short pauses share one emission state.
    assert E.ndim==3 and E.shape[2]==PAUSE+1 and (lens>0).all()
    B,T,L=E.shape
    if grammar:
        lengths=[len(s.split()) for s in SLOTS]
        cut=np.cumsum([0]+lengths)
        pieces=[slice(a,b) for a,b in zip(cut,cut[1:])]
    else:
        lengths=[C];pieces=[slice(0,C)]
    V=len(pieces);eps=np.float32(NEG)
    total=PAUSE+V
    assert total<256
    move=np.log1p(-stay).astype('f')
    wait=np.log(stay).astype('f')
    lps=float(np.log(pause));lnp=float(np.log1p(-pause))
    states=np.arange(PAUSE,dtype='u1').reshape(C,S)
    prev=np.full((B,C,S),eps,dtype='f')
    prev[:,pieces[0],0]=E[:,0,:PAUSE].reshape(B,C,S)[:,pieces[0],0]*scale-float(np.log(lengths[0]))
    ps=np.full((B,V),eps,'f')
    back=np.empty((T,B,total),'u1')
    js=np.arange(B)
    final=np.zeros(B,dtype=int)
    delay=wait[:PAUSE].reshape(C,S)
    advance=move[:PAUSE].reshape(C,S)
    for t in range(1,T):
        bt=back[t,:,:PAUSE].reshape(B,C,S)
        v=prev+delay
        candidate=prev[:,:,:-1]+advance[:,:-1]
        bt[:,:,1:]=np.where(candidate>v[:,:,1:],states[:,:-1],states[:,1:])
        np.maximum(v[:,:,1:],candidate,out=v[:,:,1:])
        bt[:,:,0]=states[:,0]
        psnext=np.full_like(ps,eps)
        end=prev[:,:,-1]+advance[:,-1]
        for slot,src in enumerate(pieces):
            if grammar and slot==V-1:continue
            dst=(slot+1)%V
            dest=pieces[dst]
            best=end[:,src].argmax(axis=1)+src.start
            cost=end[js,best]
            origin=states[best,-1]
            silence=ps[:,slot]
            pauseid=PAUSE+slot
            # silence may repeat or be entered on a word boundary
            back[t,:,pauseid]=np.where((cost+lps)>(silence+wait[-1]),origin,pauseid)
            psnext[:,slot]=np.maximum(cost+lps,silence+wait[-1])+scale*E[:,t,-1]
            # new word may follow a silence or directly another word
            direct=cost+lnp
            after=silence+move[-1]
            pick=np.where(after>direct,pauseid,origin)
            q=(np.maximum(direct,after)-np.log(lengths[dst])+bonus).astype('f')
            bt[:,dest,0]=np.where(q[:,None]>v[:,dest,0],pick[:,None],states[dest,0])
            np.maximum(v[:,dest,0],q[:,None],out=v[:,dest,0])
        prev=v+scale*E[:,t,:PAUSE].reshape(B,C,S)
        ps=psnext
        done=np.flatnonzero(lens==t+1)
        if len(done):
            part=pieces[-1]
            winner=(prev[done,part,-1]+advance[part,-1]).argmax(axis=1)+part.start
            assert np.min(prev[done,winner,-1])>NEG/2
            final[done]=winner*S+S-1
    result=[]
    for b in range(B):
        node=int(final[b]);seq=[];spans=[];edge=int(lens[b])
        for t in range(int(lens[b])-1,0,-1):
            parent=int(back[t,b,node])
            if node<PAUSE and node%S==0 and parent!=node:
                seq.append(node//S)
                spans.append((node//S,t,edge));edge=t
            if node>=PAUSE and parent<PAUSE:edge=t
            node=parent
        assert node<PAUSE and node%S==0
        seq.append(node//S);seq.reverse()
        spans.append((node//S,0,edge));spans.reverse()
        assert all(a+S<=b for _,a,b in spans)
        if grammar:assert len(seq)==V
        result.append(spans if return_spans else seq)
    return result
def decode(scores,params,scale,bonus,grammar=False,return_spans=False):
    output=[]
    for j in range(0,len(scores),80):
        seq=scores[j:j+80];lens=np.array([len(x) for x in seq])
        mat=np.zeros((len(seq),int(lens.max()),PAUSE+1),'f')
        for b,x in enumerate(seq):mat[b,:len(x)]=x
        output.extend(viterbi(mat,lens,params['stay'],float(params['pause']),scale,bonus,grammar,return_spans))
    return output
def tune(scores,ref,params):
    table=[]
    for scale in (.05,.15,.4,1.):
        for bonus in (0.,-3.,3.):
            a=decode(scores,params,scale,bonus)
            table.append(dict(scale=scale,bonus=bonus,**errors(ref,a)))
    best=min(table,key=lambda d:(d['error'],-d['exact']))
    return dict(chosen=best,all=table)
def targets(r):
    return [VOCAB.index(w) for w in r['words'].split()]
def to_text(seq):return ' '.join(VOCAB[k] for k in seq)
def save_predictions(path,rows):
    with path.with_suffix('.tmp').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    path.with_suffix('.tmp').replace(path)
def run_decoder(base,params,score,output,model):
    # Development tuning uses the first 125 waveform hashes from each dev speaker.
    tuning=[];truth=[]
    for s in G['dev']:
        keys=read_key(base,'dev',s)[:125]
        ids,cost=score(s,125)
        assert list(ids)==[r['id'] for r in keys] and len(cost)==len(ids)
        tuning.extend(cost);truth.extend(targets(row) for row in keys)
    dev=tune(tuning,truth,params);del tuning,truth
    best=dev['chosen']
    print('Chosen on dev',model,best,flush=True)
    output.mkdir(exist_ok=True,parents=True)
    dump(output/(model+'_dev.json'),dev)
    rows=[]
    for s in G['test']:
        ids,cost=score(s,None)
        values=[decode(cost,params,best['scale'],best['bonus'],flag) for flag in (False,True)]
        assert len(ids)==len(values[0])==len(values[1])
        rows.extend(dict(id=i,free=to_text(free),fixed=to_text(fixed)) for i,free,fixed in zip(ids,*values))
        print('Predicted',model,s,flush=True)
    path=output/(model+'_pred.csv');save_predictions(path,rows)
    print('Predictions',model,len(rows),hashfile(path),flush=True)
