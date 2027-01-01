"""Paired, frozen BABILong read-path interventions on the 157 inputs."""
from scripts import modal_length157 as prev
from scripts.modal_length157 import m,h,s,time,json,Path,modal
from torch.nn import functional as F
from jaxtyping import Int
import torch
NAME='taal-158-babilong-ablation'
DIR=h.DIR.parent/'158_babilong_ablation'
ROOT=h.ROOT.parent/NAME
app=modal.App(NAME,include_source=False)
MODES=['both','neural','copy','neither','recent','stable','half','balanced','first2k']
def validate(c):
    assert c['source']==s.base.digest(__file__) and c['modes']==MODES
    assert c['arm']=='C' and c['policy']=='verify' and c['adaptive']
    prev.validate(dict(c,source=c['previous']))

@torch.no_grad()
def run(model,c,tok,ds,small=False):
    mem,opt,recipe=m.init(model,c,small)
    cp=mem[0].copy_path
    captured=[]
    def remember(model,cp,x,c):
        mat=m.offsets(model,cp,x,c)
        captured.append(mat)
        return mat
    old=m.g.b.offsets
    m.g.b.offsets=remember
    answers={}
    roomids=[tok.encode(' '+v,add_special_tokens=False).ids[0]%model.config.vocab_size for v in ['office','hallway','kitchen','bathroom','garden','bedroom']]
    def trace(z):
        assert z.isfinite().all()
        return dict(top=int(z.argmax()),margin=float(z.max()-z[0,roomids].max()),room=int(z[0,roomids].argmax()),spread=float(z.std()))
    try:
        for k,rows in ds.items():
            result=[]
            for r,(mat,banks),gate in h.batches(model,mem,recipe,c,rows):
                recent,stable=captured
                captured.clear()
                q: Int[torch.Tensor, "R S_query"] = h.tensor(model,[r['q']])
                sc,_=cp.features(model,q)
                addr=(sc[:,-24:,0]*cp.temp).softmax(1)[:,None]@cp.address[q[:,-24:]]
                def direction(matrix):
                    return (addr[:,None]@matrix).squeeze(2)
                def boost(matrix):
                    return recipe['copy_gain']*cp.gain.clamp(-2,2).exp()*(F.normalize(direction(matrix),dim=-1)@cp.vocab.T)
                rec,sta=direction(recent),direction(stable)
                # Equalize read magnitudes per offset before applying the trained gate.
                scale=rec.norm(dim=-1)/sta.norm(dim=-1).clamp_min(1e-12)
                balanced=gate*recent+(1-gate)*scale[:,:,None,None]*stable
                first=[(a.initial.unbind(),(0.,0.,0.)) for a in mem]
                for block in h.tensor(model,[r['ctx'][:2048]]).split(128,1):
                    first=s.segment(model,mem,block,first,True)
                first=[(w,None) for w,_ in first]
                base=s.segment(model,mem,q,None)[:,-1]
                neural=s.segment(model,mem,q,banks)[:,-1]
                copy=boost(mat)
                diagnostics=dict(gate=gate,recent_norm=float(rec[0,0].norm()),stable_norm=float(sta[0,0].norm()),
                    cosine=float(F.cosine_similarity(rec[:,0],sta[:,0]).item()),copy_vote=trace(copy[:,0]),recent_vote=trace(boost(recent)[:,0]),stable_vote=trace(boost(stable)[:,0]))
                outcomes={}
                for mode in MODES:
                    b=None if mode in ('copy','neither') else first if mode=='first2k' else banks
                    matrix=dict(recent=recent,stable=stable,balanced=balanced).get(mode,mat)
                    z=base if b is None else s.segment(model,mem,q,first)[:,-1] if mode=='first2k' else neural
                    if mode not in ('neural','neither'):
                        bonus=copy if matrix is mat else boost(matrix)
                        if mode=='half':bonus=bonus*.5
                        z=z+bonus[:,0]
                    else:bonus=None
                    stats=trace(z)
                    gen=[]
                    for j in range(c['limit']):
                        if j:
                            z=s.segment(model,mem,h.tensor(model,[r['q']+gen]),b)[:,-1]
                            if bonus is not None and j<8:z=z+bonus[:,j]
                        assert z.isfinite().all()
                        token=int(z.argmax())
                        if token in (151643,151645):break
                        gen.append(token)
                    stop=token in (151643,151645)
                    if small and mode in ['both','copy','neural','neither']:
                        ref=m.generate(model,mem,recipe,r['ctx'],r['q'],dict(neural='banks').get(mode,mode),(None,None) if mode=='neither' else (mat,banks),c['limit'])
                        assert (gen,stop)==ref
                    item=s.prior.grade(tok,k,r,gen)
                    item.update(stop=stop,first=stats)
                    outcomes[mode]=item
                result.append(dict(ix=r['ix'],read=diagnostics,modes=outcomes))
            answers[k]=result
            print(c['name'],k,len(result),'finished',flush=True)
    finally:m.g.b.offsets=old
    return answers

@app.function(image=prev.image,**m.opts)
def verify(c):
    start=time.monotonic()
    validate(c)
    src=Path('/long157.json')
    assert s.base.digest(src)==c['data']
    data=prev.panel(c,json.loads(src.read_text()))
    model=m.u.load_model().eval().requires_grad_(False)
    tok=s.old.Tokenizer.from_file('/q3tok.json')
    answers=run(model,c,tok,data)
    obj=dict(contract=c,logs=[],answers=answers,seconds=time.monotonic()-start)
    p=ROOT/c['name']
    p.mkdir(parents=True,exist_ok=False)
    (p/'result.json').write_text(json.dumps(obj,allow_nan=False))
    s.base.artifacts.commit()
    return obj
