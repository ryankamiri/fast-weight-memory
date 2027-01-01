"""Study 249. Fresh paired controls, read-only local context and single-key acquisition."""
from pathlib import Path
import json
import time
from unittest.mock import patch

from scripts import modal_review1217 as rv
from jaxtyping import Float
from scripts.modal_review1217 import modal, m, s, h, a, F, torch, digest, prev, origin

NAME='taal-249-retrieval-replication'
ROOT=rv.ROOT.parent/NAME
T=rv.T.parent/'249_replication'
app=modal.App(NAME,include_source=False)
image=rv.parent.image.add_local_file(T/'panel.json','/panel249.json').add_local_file(T/'train.json','/train249.json')
LIMITS={'panel-neural':1150,'panel-copy':900,'panel-full':930,'prefix-write':960,
        'schedule-A':1160,'curriculum-B':1400,'extend-A':1000}

def check(c):
    name=c['name']
    assert c['app']==NAME and c['source']==digest(__file__) and name in LIMITS
    assert c['review']==digest(rv.__file__)
    assert c['seconds']==LIMITS[name] and c['seed']==17201
    assert c['manifest']['F17408']['pilot']=='f25f02e3e8252817cadcca4068077cc410a5b9d59c811cc5f7d5a9752aca6394'
    assert c['manifest']['copy']['pilot']=='fafd7a5672ad945cfc9c5eec28da83af014833bab955c2f71cb4556859227f0b'
    assert c['baseline']['sha'] and c['baseline']['contract']['steps']==864
    assert c['baseline']['contract']['arm']=='joint'
    assert c['rates']==[.0005,.000025,.0005] and c['warmup']==12

def protected(model,c):
    if c['name']=='panel-full':
        return rv.Full(model),[]
    copy=c['name']=='panel-copy'
    con=c['manifest']['copy' if copy else 'F17408']
    par=con['parent']
    src=ROOT.parent/par['app']/par['name']
    if copy:
        path=src/f"step{par['steps']}.pt"
        return rv.Copy(model,con,path),[(path,con['pilot'])]
    ref=origin(con)
    ck=prev.ROOT/ref['origin']['name']/'step576.pt'
    path=src/'resume.pt'
    return rv.Neural(model,con,ck,path),[(path,con['pilot']),(ck,ref['sha'])]

def paired(sys,ds,report):
    out=[]
    for i,b in enumerate(ds['panel']):
        result={}
        for form,ctx in b['variants'].items():
            state=sys.prefill(ctx)
            answers={}
            for prompt,extra in [('plain',[]),('example',ds['shot'])]:
                answers[prompt]=[sys.ask(state,extra+r['q'],cap=9) for r in b['rows']]
                assert all(1<=len(x)<=9 for x in answers[prompt])
                if isinstance(sys,rv.Full):
                    assert state[0].get_seq_length()==len(ctx)
            result[form]=answers
            del state
            report('variant',3*i+len(result),3*len(ds['panel']))
        out.append(result)
    return dict(predictions=out)

@torch.no_grad()
def prefix_state(sys,ctx,mode,random32,block=512):
    # Only the frozen passage computation sees the extra tokens. Let the original
    # writer calculate addresses on ctx once. Exclude support even from decay pooling.
    if mode=='none':
        return sys.prefill(ctx)
    def encode(model,mem,recipe,ids):
        assert recipe['width']==0 and recipe['banks']==1 and recipe['chunk']==block
        state=[(l.initial.unbind(),(0.,)*len(l.initial)) for l in mem]
        for start in range(0,ids.size(1),block):
            extra=[] if start==0 else {'newline':[198],'real':ctx[start-32:start],'unrelated':random32}[mode]
            z=ids[:,start:start+block]
            if extra:
                z=torch.cat((h.tensor(model,[extra]),z),1)
            n=len(extra)
            hidden: Float[torch.Tensor, "B S D_model"] = model.model.embed_tokens(z)
            rope=model.model.rotary_emb(hidden,torch.arange(z.size(1),device=z.device)[None])
            # Bank sees the original core positions. The transformer sees the prefix.
            core_rope=model.model.rotary_emb(hidden[:,n:],torch.arange(z.size(1)-n,device=z.device)[None])
            route=s.bank.mix(mem,hidden[:,n:],True)
            for i,layer in enumerate(model.model.layers):
                assert mem[i].active
                u=layer.input_layernorm(hidden[:,n:])
                att=layer.self_attn
                raw=[None,att.k_proj(u),att.v_proj(u)]
                _,state[i]=s.bank.layer(mem[i],u,raw,core_rope,state[i],att.head_dim,True,route)
                if i+1<len(mem):
                    hidden=layer(hidden,position_embeddings=rope,use_cache=False)
                    if isinstance(hidden,tuple):
                        hidden=hidden[0]
        return None,[pair[0] for pair in state],None
    with patch.object(a,'encode',encode):
        return sys.prefill(ctx)

@torch.no_grad()
def teacher(sys,state,row):
    # Same content scores as Neural.read. Save all positions with gold history.
    gold=row['y'][:-1]
    tokens=h.tensor(sys.model,[row['q']+gold[:-1]])
    addr=sys.ad.address(tokens,sys.vocab)
    parts=[]
    def recall(
        l,
        u: Float[torch.Tensor, "R S D_model"],
        raw: Float[torch.Tensor, "R S D_q"],
        w: tuple[Float[torch.Tensor, "B H d_m d_f"], Float[torch.Tensor, "B H d_f d_m"]],
        route: Float[torch.Tensor, "R 1 S 1"] | None,
        recipe,
    ) -> Float[torch.Tensor, "R S H*d_m"]:
        z: Float[torch.Tensor, "R H S d_m"] = F.normalize(l.address(raw+l.lora[0](u),0)+.15*addr,dim=-1)
        delta: Float[torch.Tensor, "R H S d_m"] = F.rms_norm(
            a.read(z, tuple(w)) - a.read(z, sys.init(l)), (sys.d,), eps=1e-12
        )
        out: Float[torch.Tensor, "R S H*d_m"] = (
            delta.transpose(1, 2) * F.silu(l.gate(u)).unsqueeze(-1)
        ).flatten(2)
        parts.append(out[:,-len(gold):])
        return out
    with patch.object(a,'recall',recall):
        z=a.logits(sys.model,sys.mem,sys.r,(None,state,None),h.tensor(sys.model,[row['q']]),
                   tokens[:,len(row['q']):],len(gold))
    aux=32*(F.normalize(F.linear(torch.stack(parts).mean(0),sys.head),dim=-1)@sys.vocab.T)
    scores=z+aux
    scores[:,0]=aux[:,0]
    assert scores.isfinite().all()
    scores[:,:,sys.eos]=-torch.inf
    if sys.eos==151645:
        scores[:,:,151643]=-torch.inf
    return scores[0].argmax(-1).tolist()

def prefix(sys,ds,report):
    cases=[]
    for i,b in enumerate(ds['edge']):
        row=b['row']
        result={}
        for which in ('ctx','second'):
            answers={}
            for mode in ('none','newline','unrelated','real'):
                state=prefix_state(sys,b[which],mode,b['irrelevant'])
                answers[mode]=teacher(sys,state,row)
                if i==0:
                    for j,hit in enumerate(answers[mode]):
                        score=sys.read(state,row['q'],row['y'][:j])[0]
                        score[sys.eos]=-torch.inf
                        if sys.eos==151645:score[151643]=-torch.inf
                        assert int(score.argmax())==hit
            result[which]=answers
        cases.append(result)
        report('split',i+1,len(ds['edge']))
    controls=[]
    for b in ds['controls']:
        result={}
        for mode in ('none','newline','real'):
            state=prefix_state(sys,b['ctx'],mode,[])
            result[mode]=[sys.ask(state,r['q']) for r in b['rows']]
        controls.append(result)
    return dict(split=cases,intact=controls)

def worker(c):
    start=time.monotonic()
    check(c)
    name=c['name']
    def report(stage,n,total):
        dt=time.monotonic()-start
        if n in (1,2,total) or n%8==0:
            print(name,stage,n,'/',total,round(dt,1),'s',flush=True)
        if dt>c['seconds']-10:
            raise TimeoutError('study 249 worker budget')
    s.base.artifacts.reload()
    p=ROOT/name
    p.mkdir(parents=True,exist_ok=True)
    path=p/'result.json'
    if path.exists():
        result=json.loads(path.read_bytes())
        assert result['contract']==c
        return result
    eval_only=name.startswith(('panel-','prefix-'))
    data=Path('/panel249.json' if eval_only else '/train249.json')
    assert c['data']==digest(data)
    ds=json.loads(data.read_bytes())
    recipe=c['baseline']['contract']['recipe']
    print('validated',name,c['data'][:12],torch.cuda.get_device_name(),flush=True)
    model=a.b.load(recipe)
    if eval_only:
        sys,checks=protected(model,c)
        print('verified read-only inputs',name,[sha[:12] for _,sha in checks],flush=True)
        out=(prefix if name=='prefix-write' else paired)(sys,ds,report)
        for source,sha in checks:
            assert digest(source)==sha
    else:
        from scripts import replicate_fit249 as fit
        assert digest(fit.__file__)==c['fit_source']
        out=fit.run(model,c,ds,p,s.base.artifacts.commit,report)
    result=dict(contract=c,seconds=time.monotonic()-start,peak_MB=torch.cuda.max_memory_allocated()/1e6,
                gpu=torch.cuda.get_device_name(),**out)
    temp=p/'result.tmp'
    temp.write_text(json.dumps(result,allow_nan=False))
    temp.replace(path)
    s.base.artifacts.commit()
    print('finished',name,round(result['seconds']),flush=True)
    return result

@app.function(image=image,**dict(m.opts,gpu='A100-40GB',max_containers=5,timeout=1200,retries=0))
def primary(c):
    assert c['name'] in ('panel-neural','panel-copy','panel-full','prefix-write','schedule-A')
    return worker(c)

@app.function(image=image,**dict(m.opts,gpu='A100-40GB',max_containers=1,timeout=1440,retries=0))
def conditional(c):
    assert c['name'] in ('curriculum-B','extend-A')
    return worker(c)
