"""Controlled, trainable projections with frozen study 189 base weights."""
from scripts import modal_objective195 as first
from jaxtyping import Float, Int
from scripts.modal_objective195 import dec,prev,w,a,s,h,m,torch,json,time,digest,Path,modal,F
from unittest.mock import patch
NAME='taal-196-token-identity'
ROOT=a.ROOT.parent/NAME
T=w.T.parent/'196_identity'
app=modal.App(NAME,include_source=False)
image=first.image.add_local_file(T/'stream.json','/stream196.json')
arms=['context','token','blend','address','both']

def check(c):
    first.check(c['parent'])
    assert c['source']==digest(__file__) and c['app']==NAME and c['arm'] in arms
    assert c['steps']==128 and c['objective'] in first.arms and c['data']==c['parent']['data']
    assert c['ref']==c['parent']['ref'] and c['name']=='identity-'+c['arm'] and len(c['pilot'])==64

class Adapter(torch.nn.Module):
    code: Float[torch.Tensor, "vocab_size d_m"]

    def __init__(self, vocab: Float[torch.Tensor, "vocab_size D_model"], width, arm):
        super().__init__()
        self.arm=arm
        self.value: Float[torch.Tensor, "d_m d_m"] = torch.nn.Parameter(torch.eye(width,device=vocab.device))
        if arm in ('token','blend','both'):
            self.embed: Float[torch.Tensor, "D_model D_model"] = torch.nn.Parameter(
                torch.eye(vocab.size(1), device=vocab.device)
            )
        if arm in ('address','both'):
            gen=torch.Generator().manual_seed(196)
            self.register_buffer('code',F.normalize(torch.randn(len(vocab),width,generator=gen),dim=-1).to(vocab.device),persistent=False)
            self.where=torch.nn.Linear(vocab.size(1),1,bias=False,device=vocab.device)
            torch.nn.init.zeros_(self.where.weight)
            self.proj: Float[torch.Tensor, "d_m d_m"] = torch.nn.Parameter(
                torch.eye(width, device=vocab.device)
            )

    def address(
        self, tokens: Int[torch.Tensor, "B S"], vocab: Float[torch.Tensor, "vocab_size D_model"]
    ) -> Float[torch.Tensor, "B 1 S d_m"] | None:
        if not hasattr(self,'code'):return None
        # Causal soft selection among preceding tokens, with a shared score for passage and question.
        raw: Float[torch.Tensor, "B S d_m"] = self.code[tokens]
        scores: Float[torch.Tensor, "B S"] = self.where(vocab[tokens]).squeeze(-1)*10
        weights: Float[torch.Tensor, "B S w"] = (
            F.pad(scores, (12, 0), value=-100.0).unfold(1, 12, 1)[:, :-1].softmax(-1)
        )
        pool: Float[torch.Tensor, "B S d_m"] = (
            F.pad(raw, (0, 0, 12, 0)).unfold(1, 12, 1)[:, :-1] * weights.unsqueeze(2)
        ).sum(-1)
        return F.normalize(pool@self.proj,dim=-1)[:,None]

# B passages yield R question rows. The local address broadcasts across H heads.
def forward(
    model, mem, r, adapter, batch, empty=False
) -> tuple[
    Float[torch.Tensor, "R S_target H*d_m"],
    Float[torch.Tensor, "R S_target vocab_size"],
    Int[torch.Tensor, "R S_target"],
]:
    vocab: Float[torch.Tensor, "vocab_size D_model"] = mem[0].copy_path.vocab
    x: Int[torch.Tensor, "B T"] = h.tensor(model,[b['ctx'] for b in batch])
    key: Float[torch.Tensor, "B 1 T d_m"] | None = adapter.address(x,vocab)
    emb: Float[torch.Tensor, "B H T d_m"] | None = (
        mem[0].split(vocab[x] @ adapter.embed) if hasattr(adapter, "embed") else None
    )
    original=a.update
    def update(
        weights,
        mu,
        k: Float[torch.Tensor, "B H C d_m"],
        v: Float[torch.Tensor, "B H C d_m"],
        eta: Float[torch.Tensor, "B H C 1"],
        beta: Float[torch.Tensor, "B H 1 1"],
        loss,
    ):
        if key is not None:k=F.normalize(k+.15*key,dim=-1)
        if emb is not None:
            val: Float[torch.Tensor, "B H C d_m"] = (
                F.normalize(emb, dim=-1) * v.norm(dim=-1, keepdim=True).detach()
            )
            v=val if adapter.arm=='token' else v+.15*val
        return original(weights,mu,k,v@adapter.value,eta,beta,loss)
    with patch.object(a,'update',update):
        state=w.write(model,mem,r,batch)
    q: Int[torch.Tensor, "R S_query"]
    y: Int[torch.Tensor, "R S_target"]
    q,y=state[2:4]
    orig=type(mem[0]).address
    def predict(
        prior: Int[torch.Tensor, "R S_prefix"],
    ) -> tuple[Float[torch.Tensor, "R S_logits H*d_m"], Float[torch.Tensor, "R S_logits vocab_size"]]:
        addr: Float[torch.Tensor, "R 1 S d_m"] | None = adapter.address(torch.cat([q,prior],1),vocab)
        def address(layer, z: Float[torch.Tensor, "R S D_proj"], i) -> Float[torch.Tensor, "R H S d_m"]:
            t: Float[torch.Tensor, "R H S d_m"] = orig(layer,z,i)
            return t if addr is None else F.normalize(t+.15*addr,dim=-1)
        with patch.object(type(mem[0]),'address',address):
            logits: Float[torch.Tensor, "R S_logits vocab_size"]
            aux: Float[torch.Tensor, "R S_logits vocab_size"]
            rep: Float[torch.Tensor, "R S_logits H*d_m"]
            logits,aux,_,rep=w.predict(model,mem,r,state,prior)
        return rep,logits-aux
    rep: Float[torch.Tensor, "R S_target H*d_m"]
    base: Float[torch.Tensor, "R S_target vocab_size"]
    rep,base=predict(y[:,:-1])
    if empty:
        xx: Float[torch.Tensor, "R 1 H*d_m"]
        zz: Float[torch.Tensor, "R 1 vocab_size"]
        xx,zz=predict(q[:,:0])
        rep=torch.cat([xx,rep[:,1:]],1)
        base=torch.cat([zz,base[:,1:]],1)
    return rep,base,y

def train(model, mem, r, adapter, head: Float[torch.Tensor, "D_model H*d_m"], opt, stream, obj):
    vocab: Float[torch.Tensor, "vocab_size D_model"] = mem[0].copy_path.vocab
    logs=[]
    for i,batch in enumerate(stream):
        opt.zero_grad(set_to_none=True)
        x: Float[torch.Tensor, "R S_target H*d_m"]
        z: Float[torch.Tensor, "R S_target vocab_size"]
        y: Int[torch.Tensor, "R S_target"]
        x,z,y=forward(model,mem,r,adapter,batch)
        rep: Float[torch.Tensor, "R S_target D_model"] = F.normalize(F.linear(x,head),dim=-1)
        aux: Float[torch.Tensor, "R S_target vocab_size"] = 32*(rep@vocab.T)
        nll: Float[torch.Tensor, "R S_target"] = F.cross_entropy(
            (z + aux).flatten(0, 1), y.flatten(), reduction="none"
        ).view_as(y)
        loss: Float[torch.Tensor, ""] = .5*nll[:,0].mean()+.2*F.cross_entropy(aux[:,0],y[:,0])
        if 'split' not in obj:loss=loss+.5*nll[:,1].mean()
        err: Float[torch.Tensor, "R D_model"] = rep[:,0]-vocab[y[:,0]]
        if obj=='reconstruct':loss=loss+err.square().sum(-1).mean()
        if 'edit' in obj:
            n=len(batch[0]['rows'])
            dif: Float[torch.Tensor, "N_pairs 1 N_questions D_model"] = err.view(-1, 2, n, err.size(-1)).diff(
                dim=1
            )
            loss=loss+2*dif.square().sum(-1).mean()
        loss.backward()
        assert all(t.grad is not None for t in adapter.parameters())
        norm: Float[torch.Tensor, ""] = torch.nn.utils.clip_grad_norm_(
            [head, *adapter.parameters()], 1.0, error_if_nonfinite=True
        )
        opt.step()
        logs.append([float(loss.detach()),float(norm)])
        if i==0 or (i+1)%32==0:print('step',i+1,logs[-1],flush=True)
    return logs

def work(model,c,ds,ck,p,commit,pilot,stream):
    ref=c['ref']
    mem,r=first.setup(model,ref,ck)
    assert digest(pilot)==c['pilot']
    state=torch.load(pilot,map_location='cpu',weights_only=True)
    assert state['contract']==c['parent']
    vocab=mem[0].copy_path.vocab
    torch.manual_seed(17201)
    adapter=Adapter(vocab,mem[0].w,c.get('arch',c['arm']))
    if 'heads' in state:
        j=first.arms.index(c['objective'])
        init,stop=state['heads'][j],state['stops'][j]
        head=torch.nn.Parameter(init.to(model.device).clone())
        opt=torch.optim.AdamW([head])
        opt.load_state_dict(state['opts'][j])
        opt.param_groups[0]['lr']=.00015
        opt.add_param_group(dict(params=list(adapter.parameters()),lr=.0003))
    else:
        adapter.load_state_dict(state['adapter'])
        init,stop=state['head'],state['stop']
        head=torch.nn.Parameter(init.to(model.device).clone())
        opt=torch.optim.AdamW([head])
        opt.add_param_group(dict(params=list(adapter.parameters())))
        opt.load_state_dict(state['opt'])
    start=int(opt.state[head]['step'])
    assert len(stream)==c['steps'] and opt.state[head]['exp_avg'].norm()>0
    before=[t.detach().clone() for t in adapter.parameters()]
    logs=train(model,mem,r,adapter,head,opt,stream,c['objective'])
    delta=[float((t.detach()-v).norm()) for t,v in zip(adapter.parameters(),before)]
    assert min(delta)>0 and int(opt.state[head]['step'])==start+c['steps']
    head=head.detach()
    stop=stop.to(model.device) if 'split' in c['objective'] else head
    dest=p/'pilot.pt'
    torch.save(dict(contract=c,head=head,stop=stop,adapter=adapter.state_dict(),opt=opt.state_dict(),logs=logs),dest)
    assert torch.equal(torch.load(dest,map_location='cpu',weights_only=True)['head'],head.cpu())
    commit()
    results={}
    with torch.no_grad():
        for k,rows in ds['tests'].items():
            def it():
                for i in range(0,len(rows),4):
                    yield forward(model,mem,r,adapter,rows[i:i+4],True)
            results[k]=first.measure(head[None],stop[None],it(),vocab)
            print('scored',k,len(results[k]),flush=True)
    assert digest(ck)==ref['sha'] and digest(pilot)==c['pilot']
    return dict(contract=c,logs=logs,results=results,checkpoint=digest(dest),updates=start+len(logs),delta=delta)

def execute(c,root,source,loc,ref):
    start=time.monotonic()
    s.base.artifacts.reload()
    assert digest('/data194.json')==c['data'] and digest(loc)==c['stream']
    ds=json.loads(Path('/data194.json').read_bytes())
    stream=json.loads(Path(loc).read_bytes())[c['arm']]
    ck=prev.ROOT/ref['origin']['name']/'step576.pt'
    p=root/c['name']
    p.mkdir(parents=True,exist_ok=False)
    obj=work(a.b.load(ref['origin']['origin']['recipe']),c,ds,ck,p,s.base.artifacts.commit,source,stream)
    obj['seconds']=time.monotonic()-start
    (p/'result.json').write_text(json.dumps(obj,allow_nan=False))
    s.base.artifacts.commit()
    return obj

@app.function(image=image,**dict(m.opts,max_containers=5,timeout=650))
def run(c):
    check(c)
    return execute(c,ROOT,first.ROOT/c['parent']['name']/'heads.pt','/stream196.json',c['parent']['ref'])
