"""Study 186. All passage information flows through fast weights."""
from scripts import modal_capacity181 as cap
from jaxtyping import Float
from scripts.modal_capacity181 import e,a,torch,s,h,m,modal,F,Path,json,digest,time,patch
NAME='taal-186-binding-screen'
ROOT=a.ROOT.parent/NAME
T=a.D.parent/'186_binding'
app=modal.App(NAME,include_source=False)
image=a.image.add_local_file(T/'panels.json','/data186.json')
native=a.logits
from scripts import modal_objectives182 as old

def check(c):
    r=c['recipe']
    a.check(r)
    assert c['source']==digest(__file__) and c['app']==NAME
    assert c['worker']==digest(old.__file__)
    assert r['wide']==(r['banks']==1) and r['seed']==17201
    assert r['chunk']==512 and r['path']=='neural' and r['levels']==28 and r['steps']==256
    assert r['norm'] and r['mlp']=='silu' and r['inject']=='kv'
    assert not r['wide'] or 'R' not in r['losses']
    assert set(r['losses'])<=set('AQRSVBX')
    assert ('B' in r['losses'])<=('X' in r['losses'])
    assert c['name']==r['name'] and c['name'].replace('-','').isalnum()
    if 'parent' in c:
        parent=c['parent']
        assert parent['recipe']['seed']==17201 and parent['recipe']['banks']==r['banks']
        assert parent['recipe']['chunk']==512 and parent['name'].replace('-','').isalnum()

def forward(model,mem,r,st,q,prior,last):
    # Output index zero corresponds to the last question token.
    parts=[]
    def recall(l,u,raw,w,route,c):
        z=l.address(raw+l.lora[0](u),0)
        if hasattr(l,'pos182'):
            start=q.size(1)-1
            epos=l.pos182[:z.size(2)-start].transpose(0,1)
            z=torch.cat((z[:,:,:start],F.normalize(z[:,:,start:]+epos,dim=-1)),2)
        ref=a.read(z,tuple(F.normalize(t,dim=-2) for t in l.initial))
        if c['banks']==2:
            x,y=[a.read(z,tuple(p[:,i] for p in w)) for i in range(2)]
            delta=(x+y)/2-ref+(x-y)*route/2
        else:
            delta=a.read(z,w)-ref
        v=(F.rms_norm(delta,(l.w,),eps=1e-12).transpose(1,2)*F.silu(l.gate(u)).unsqueeze(-1)).flatten(2)
        parts.append(v[:,-last:])
        return v
    with patch.object(a,'recall',recall):
        logits=native(model,mem,r,st,q,prior,last)
    aux=None
    if hasattr(mem[0],'decode182') and parts and (torch.is_grad_enabled() or 'direct' in r['terms']):
        vec=mem[0].decode182(torch.stack(parts).mean(0))
        aux=32*(F.normalize(vec,dim=-1)@mem[0].copy_path.vocab.T)
        if 'direct' in r['terms']:logits=logits+aux
    return logits,aux,torch.stack(parts).mean(0)

def step(model,mem,opt,r,rows,i):
    opt.zero_grad(set_to_none=True)
    for group in opt.param_groups:group['lr']=group['peak']*r['rate']*min(i/12,1.)
    loss=r['losses']
    x,q,y=a.tensors(model,rows)
    assert all(rows[j]['ctx']==rows[j^1]['ctx'] for j in range(len(rows)))
    other=torch.arange(len(rows),device=y.device)^1
    mask=y!=y[other]
    ix=mask.float().argmax(1)
    ar=torch.arange(len(y),device=y.device)
    def score(ctx,tgt):
        st=a.encode(model,mem,r,ctx)
        z,aux,reads=forward(model,mem,r,st,q,tgt[:,:-1],tgt.size(1))
        logp=z.log_softmax(-1)
        nll=-logp.gather(-1,tgt[...,None]).squeeze(-1)
        obj=nll.mean()
        if 'A' in loss:
            obj=obj+.25*F.softplus(1-z[ar,ix,tgt[ar,ix]]+z[ar,ix,tgt[other,ix]]).mean()
        if 'Q' in loss:
            obj=obj+.25*F.softplus(1-logp[ar,ix,tgt[ar,ix]]+logp[other,ix,tgt[ar,ix]]).mean()
        if aux is not None:
            obj=obj+.2*F.cross_entropy(aux[:,:-1].flatten(0,1),tgt[:,:-1].flatten())
        if 'V' in loss:
            aligned=F.normalize(mem[0].value186(reads[:,[0,2]]),dim=-1)
            obj=obj+.25*(1-(aligned*mem[0].copy_path.vocab[tgt[:,[0,2]]]).sum(-1)).mean()
        return obj,nll,F.normalize(reads[ar,ix],dim=-1)
    obj,nll,v=score(x,y)
    if 'R' in loss:
        route=s.bank.mix(mem,model.model.embed_tokens(q),False)[:,0,-1,0]
        obj=obj+.2*((route+route[other]).square()+1.-route.square()).mean()
    if 'S' in loss:
        obj=obj+.25*F.relu((v*v[other]).sum(-1)-.1).mean()
    if 'X' in loss:
        # Counterbalanced exposure for B and its controls. Both views receive NLL.
        alt,_,w=score(h.tensor(model,[row['swap'] for row in rows]),y[other])
        obj=.5*(obj+alt)
        if 'B' in loss:
            # Same answer, different query and assignment vs same question or same state.
            def binding(left,right):
                pos=(left*right[other]).sum(-1)
                same_question=(left*right).sum(-1)
                same_state=(left*left[other]).sum(-1)
                return F.softplus(5*(.2+torch.stack([same_question,same_state])-pos)).mean()
            obj=obj+.125*(binding(v,w)+binding(w,v))
    obj.backward()
    norm: Float[torch.Tensor, ""] = torch.nn.utils.clip_grad_norm_(
        mem.parameters(), 1.0, error_if_nonfinite=True
    )
    watch=mem[0].head167[-1].weight
    before=watch.detach().clone()
    opt.step()
    log=dict(step=i,loss=obj.item(),answer=nll[:,:-1].mean().item(),end=nll[:,-1].mean().item(),norm=norm.item(),delta=(watch-before).abs().max().item())
    if i<3 or i%64==0:print(r['name'],log,flush=True)
    return log

def work(model,c,ds,tok,p,commit,steps,parent_path=None):
    mem,opt,logs=e.init(model,c)
    r=c['recipe']
    if r['wide']:cap.widen(mem,opt)
    old.add_heads(model,mem,opt,r)
    if 'V' in r['losses']:
        mem[0].value186=torch.nn.Linear(mem[0].w*mem[0].initial[0].size(0),model.config.hidden_size,bias=False,device=model.device)
        opt.add_param_group(dict(params=list(mem[0].value186.parameters()),peak=.001))
    checks={}
    if 'parent' in c:
        assert digest(parent_path)==c['parent_sha']
        logs,_=h.restore(parent_path,c['parent'],mem,opt)
        assert len(logs)==steps
        checks[str(steps)]=c['parent_sha']
    else:
        for i in range(steps):
            logs.append(step(model,mem,opt,r,ds['train'][4*i:4*i+4],i+1))
            if i+1 in (128,steps):
                checks[str(i+1)]=h.save(p,c,mem,opt,logs,checks.copy())
                commit()
                ck=p/f'step{i+1}.pt'
                assert digest(ck)==checks[str(i+1)] and h.restore(ck,c,mem,opt)[0]==logs
    answers={}
    with patch.object(a,'logits',old.inference),torch.no_grad():
        for panel,rows in ds.items():
            if panel=='train':continue
            results=answers[panel]={}
            for j in range(0,len(rows),8):
                batch=rows[j:j+8]
                x,q,y=a.tensors(model,batch)
                mat,banks,cache=a.encode(model,mem,r,x)
                variants={'native':banks}
                if panel=='held':
                    variants.update(off=None,donor=[tuple(t[torch.arange(len(batch),device=x.device)^2] for t in states) for states in banks])
                for key,w in variants.items():
                    results.setdefault(key,[]).extend(a.generate(model,mem,r,tok,(mat,w,cache),q,batch))
    return dict(contract=c,logs=logs,checks=checks,answers=answers,state=sum(t.numel() for l in mem for t in l.initial)*r['banks'])

@app.function(image=image,**dict(m.opts,max_containers=10,timeout=1250))
def run(c):
    check(c)
    t=time.monotonic()
    p=ROOT/c['name']
    p.mkdir(parents=True,exist_ok=False)
    assert digest('/data186.json')==c['data']
    ds=json.loads(Path('/data186.json').read_text())
    parent=c.get('parent')
    ck=ROOT.parent/parent['app']/parent['name']/'step256.pt' if parent else None
    o=work(a.b.load(c['recipe']),c,ds,s.old.Tokenizer.from_file('/q3tok.json'),p,s.base.artifacts.commit,256,ck)
    o['seconds']=time.monotonic()-t
    (p/'result.json').write_text(json.dumps(o,allow_nan=False))
    s.base.artifacts.commit()
    return o
