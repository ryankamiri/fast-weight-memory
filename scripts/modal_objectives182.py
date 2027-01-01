"""Study 182. All passage information flows through fast weights."""
from scripts import modal_capacity181 as cap
from jaxtyping import Float
from scripts.modal_capacity181 import e,a,torch,s,h,m,modal,F,Path,json,digest,time,patch
NAME='taal-182-selection-order'
ROOT=a.ROOT.parent/NAME
T=a.D.parent/'182_objectives'
app=modal.App(NAME,include_source=False)
image=a.image.add_local_file(T/'data.json','/data182.json')
native=a.logits
def check(c):
    r=c['recipe']
    a.check(r)
    assert c['source']==digest(__file__) and c['app']==NAME
    assert r['wide']==(r['banks']==1) and r['levels']==28 and r['steps']==256
    assert not r['wide'] or 'route' not in r['terms']
    assert r['path']=='neural' and not r['width'] and r['mlp']=='silu' and r['norm']
    assert set(r['terms'])<=set('first query swap invariant all pos aux direct route immediate delayed persist rename'.split())
    assert c['name'].replace('-','').isalnum() and c['name']==r['name']
    assert c['train'] in ['train','earlytrain','varlen','multi','fixed']

def add_heads(model,mem,opt,r):
    terms=r['terms']
    d=model.config.hidden_size
    if 'pos' in terms:
        for l in mem:
            l.pos182=torch.nn.Parameter(torch.zeros(10,l.initial[0].size(0),l.w,device=model.device))
        opt.add_param_group(dict(params=[l.pos182 for l in mem],peak=.001))
    if 'aux' in terms or 'direct' in terms:
        mem[0].decode182=torch.nn.Linear(mem[0].w*mem[0].initial[0].size(0),d,bias=False,device=model.device)
        opt.add_param_group(dict(params=list(mem[0].decode182.parameters()),peak=.001))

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
        if hasattr(mem[0],'decode182'):parts.append(v[:,-last:])
        return v
    with patch.object(a,'recall',recall):
        logits=native(model,mem,r,st,q,prior,last)
    aux=None
    if parts and (torch.is_grad_enabled() or 'direct' in r['terms']):
        vec=mem[0].decode182(torch.stack(parts).mean(0))
        aux=32*(F.normalize(vec,dim=-1)@mem[0].copy_path.vocab.T)
        if 'direct' in r['terms']:logits=logits+aux
    return logits,aux

def inference(*args):
    return forward(*args)[0]

def train_step(model,mem,opt,r,rows,i):
    opt.zero_grad(set_to_none=True)
    for group in opt.param_groups:group['lr']=group['peak']*r['rate']*min(i/12,1.)
    x,q,y=a.tensors(model,rows)
    def field(key):return h.tensor(model,[v[key] for v in rows])
    def score(ctx,question):
        st=a.encode(model,mem,r,ctx)
        return forward(model,mem,r,st,question,y[:,:-1],y.size(1))
    terms=r['terms']
    z,aux=score(x,q)
    nll=F.cross_entropy(z.flatten(0,1),y.flatten(),reduction='none').view_as(y)
    obj=nll.mean()
    def pick(logits,ids):return logits.gather(-1,ids[...,None]).squeeze(-1)
    neg=field('neg')
    diff=y!=neg
    first=diff & (diff.long().cumsum(1)==1)
    def avg(v,mask):return ((v*mask).sum(1)/mask.sum(1).clamp_min(1)).mean()
    target=pick(z,y)
    margin=target-pick(z,neg)
    if 'first' in terms or 'all' in terms:
        obj=obj+.25*avg(F.softplus(1-margin),diff if 'all' in terms else first)
    # Compare identical prefixes across questions. Two adjacent rows share one state.
    if 'query' in terms and rows[0]['others']:
        other=torch.arange(len(y),device=y.device)^1
        assert all(rows[j]['ctx']==rows[j^1]['ctx'] for j in range(len(rows)))
        own=pick(z.log_softmax(-1),y)
        alt=pick(z[other].log_softmax(-1),y)
        obj=obj+.25*avg(F.softplus(1-own+alt),first)
    if 'route' in terms:
        route=s.bank.mix(mem,model.model.embed_tokens(q),False)[:,0,-1,0]
        obj=obj+.2*((route+route.view(-1,2).flip(1).flatten()).square()+1.-route.square()).mean()
    if 'swap' in terms:
        alt,_=score(field('swap'),q)
        # Force both directions using the same prefix and the competing noun or adjective.
        gap=pick(alt,neg)-pick(alt,y)
        obj=obj+.125*avg(F.softplus(1-gap)+F.softplus(1-margin),first)
    if 'invariant' in terms or 'rename' in terms:
        alt,_=score(field('alt' if 'invariant' in terms else 'renctx'),q if 'invariant' in terms else field('renq'))
        altloss=-pick(alt.log_softmax(-1),y)
        obj=obj+.25*F.relu(altloss-nll.detach()).mean()
    if aux is not None:
        obj=obj+.2*F.cross_entropy(aux[:,:-1].flatten(0,1),y[:,:-1].flatten())
    if 'immediate' in terms or 'persist' in terms:
        early,_=score(x[:,:512],q)
        loss=-pick(early.log_softmax(-1),y)
        if 'immediate' in terms:obj=obj+.25*loss.mean()
        if 'persist' in terms:obj=obj+.25*F.relu(nll-loss.detach()).mean()
    obj.backward()
    norm: Float[torch.Tensor, ""] = torch.nn.utils.clip_grad_norm_(
        mem.parameters(), 1.0, error_if_nonfinite=True
    )
    watch=mem[0].head167[-1].weight
    old=watch.detach().clone()
    opt.step()
    log=dict(step=i,loss=obj.item(),answer=nll[:,:-1].mean().item(),end=nll[:,-1].mean().item(),norm=norm.item(),delta=(watch-old).abs().max().item())
    if i<=2 or i%32==0:print(r['name'],log,flush=True)
    return log

def work(model,c,ds,tok,p,commit,steps):
    mem,opt,logs=e.init(model,c)
    r=c['recipe']
    if r['wide']:cap.widen(mem,opt)
    add_heads(model,mem,opt,r)
    state=sum(t.numel() for l in mem for t in l.initial)*r['banks']
    checks={}
    for i in range(steps):
        rows=ds[c['train']][4*i:4*i+4]
        if c.get('neartrain'):rows=[dict(t,ctx=t['ctx'][:512]) for t in rows]
        logs.append(train_step(model,mem,opt,r,rows,i+1))
        if i+1 in (128,steps):
            checks[str(i+1)]=h.save(p,c,mem,opt,logs,checks.copy())
            commit()
            ck=p/f'step{i+1}.pt'
            assert digest(ck)==checks[str(i+1)] and h.restore(ck,c,mem,opt)[0]==logs
    answers={}
    with patch.object(a,'logits',inference),torch.no_grad():
        for panel in c['eval']:
            results=answers[panel]={}
            for j in range(0,len(ds[panel]),4):
                rows=ds[panel][j:j+4]
                x,q,y=a.tensors(model,rows)
                mat,banks,cache=a.encode(model,mem,r,x)
                variants={'native':banks}
                if panel=='held':
                    variants.update(off=None,donor=[tuple(t.roll(2,0) for t in states) for states in banks])
                for key,w in variants.items():
                    results.setdefault(key,[]).extend(a.generate(model,mem,r,tok,(mat,w,cache),q,rows))
                if panel=='held' or panel.startswith('count'):
                    pred=inference(model,mem,r,(mat,banks,cache),q,y[:,:-1],y.size(1)).argmax(-1)
                    results.setdefault('forced',[]).extend((pred==y).tolist())
    return dict(contract=c,logs=logs,checks=checks,answers=answers,state=state,trained=sum(t.numel() for t in mem.parameters() if t.requires_grad))

@app.function(image=image,**dict(m.opts,max_containers=10,timeout=1250))
def run(c):
    check(c)
    t=time.monotonic()
    p=ROOT/c['name']
    p.mkdir(parents=True,exist_ok=False)
    assert digest('/data182.json')==c['data']
    ds=json.loads(Path('/data182.json').read_text())
    o=work(a.b.load(c['recipe']),c,ds,s.old.Tokenizer.from_file('/q3tok.json'),p,s.base.artifacts.commit,256)
    o['seconds']=time.monotonic()-t
    (p/'result.json').write_text(json.dumps(o,allow_nan=False))
    s.base.artifacts.commit()
    return o
