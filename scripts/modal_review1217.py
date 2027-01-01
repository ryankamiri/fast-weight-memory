"""Review diagnostics, December 17. Claude for Ryan. $30 Modal ceiling, separate from Group 4.
Reads archived checkpoints only. Writes only to output/review-1217."""
from jaxtyping import Bool, Float, Int
from scripts.modal_nouns217 import first,prev,a,s,h,m,torch,json,time,digest,Path,modal,F,diag,attach,origin,parent
from scripts import modal_length222 as len222
from unittest.mock import patch
import re,random
NAME='review-1217'
ROOT=parent.ROOT.parent/NAME
T=parent.T.parent/'review_2026-12-17'
app=modal.App(NAME,include_source=False)
image=parent.image.add_local_file(T/'cases.json','/review.json').add_local_file(len222.T/'stream.json','/stream222.json').add_local_file(T/'contracts.json','/contracts.json')
EOS=(151645,151643)

# ---------- plain Qwen, no memory ----------
class Full:
    def __init__(self,model,shot=None,ban=None):
        self.model,self.shot,self.ban=model,shot,ban
    @torch.no_grad()
    def prefill(self,ctx):
        from transformers import DynamicCache
        x: Int[torch.Tensor, "1 S"] = h.tensor(self.model, [ctx])
        cache = DynamicCache()
        for off in range(0,x.size(1),2048):
            self.model.model(input_ids=x[:,off:off+2048],past_key_values=cache,use_cache=True)
        return cache,x.size(1)
    @torch.no_grad()
    def ask(self,state,q,cap=9,teacher=None):
        cache,n=state
        cur=(self.shot or [])+q; ids=[]
        for _ in range(cap):
            out=self.model(input_ids=h.tensor(self.model,[cur]),past_key_values=cache,use_cache=True,logits_to_keep=1)
            z: Float[torch.Tensor, "vocab_size"] = out.logits[0,-1].float()
            if self.ban is not None:z=z.masked_fill(self.ban,-1e9)
            ids.append(int(z.argmax())); cur=ids[-1:]
            if ids[-1] in EOS:break
        cache.crop(n)
        return ids

def placeholder_mask(model) -> Bool[torch.Tensor, "vocab_size"]:
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file('/q3/tokenizer.json') if Path('/q3/tokenizer.json').exists() else Tokenizer.from_file(str(T.parent/'146_qwen3/tokenizer.json'))
    v=model.config.vocab_size; bad: Bool[torch.Tensor, "vocab_size"] = torch.zeros(v,dtype=torch.bool)
    for i in range(min(v,tok.get_vocab_size())):
        w=tok.decode([i],skip_special_tokens=False).lower()
        if 'blank' in w or '_' in w or '[' in w or '…' in w or '...' in w:bad[i]=True
    return bad.to(model.device)

def panels(ds,names):
    for name in names:
        g,k=name.split('/')
        yield name,ds[g][k]

def sweep(sys,ds,names,limit=None,every=24):
    out={}
    for name,rows in panels(ds,names):
        res=[]
        for j,b in enumerate(rows[:limit]):
            st=sys.prefill(b['ctx'])
            res.append([sys.ask(st,r['q']) for r in b['rows']])
            if j==0 or (j+1)%every==0:print('done',name,j+1,flush=True)
        out[name]=res
    return out

def lora_fit(model,ds222,c,p,commit):
    """Same Q/V rank 8 adapters, same 864 passages and all-key labels as F's final stage."""
    torch.manual_seed(c['seed'])
    mods,_=attach(model,model.device)
    params=list(mods.parameters())
    for t in params:t.requires_grad_(True)
    opt=torch.optim.AdamW(params,lr=c['lr'],weight_decay=0.)
    order=list(range(len(ds222['train']))); random.Random(c['seed']).shuffle(order)
    logs=[]
    model.gradient_checkpointing_disable()
    for i in range(c['steps']):
        for g in opt.param_groups:g['lr']=c['lr']*min((i+1)/24,1.)*(1 if i<c['steps']*.7 else max(.1,(c['steps']-i)/(c['steps']*.3)))
        b=len222.select(ds222,order[i%len(order)],0,'task-extended')
        rows=b['rows']; L=max(len(r['q'])+len(r['y']) for r in rows)
        # One passage, all questions as separate sequences that share the passage prefix.
        seq=[b['ctx']+r['q']+r['y'] for r in rows]; W=max(map(len,seq))
        x=h.tensor(model,[z+[151643]*(W-len(z)) for z in seq])
        lab=torch.full_like(x,-100)
        for j,(r,z) in enumerate(zip(rows,seq)):
            lo=len(b['ctx'])+len(r['q']); lab[j,lo:len(z)]=x[j,lo:len(z)]
        keep=L+1
        opt.zero_grad(set_to_none=True)
        tot=0.
        step=max(1,5000//W)
        for part in range(0,len(rows),step):
            sl=slice(part,part+step)
            z=model(input_ids=x[sl],use_cache=False,logits_to_keep=keep).logits.float()
            loss=F.cross_entropy(z[:,:-1].flatten(0,1),lab[sl][:,-keep+1:].flatten(),reduction='sum')/(lab!=-100).sum()
            loss.backward(); tot+=float(loss.detach())
        norm: Float[torch.Tensor, ""] = torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        opt.step(); logs.append([tot,float(norm)])
        if i<2 or (i+1)%48==0:print('lora',c['name'],i+1,[round(sum(v[0] for v in logs[-48:])/len(logs[-48:]),4),round(float(norm),3)],flush=True)
    if p is not None:
        torch.save(dict(contract=c,state=mods.state_dict(),logs=logs),p/'lora.pt'); commit()
    for t in params:t.requires_grad_(False)
    return logs

# ---------- ordered copy ----------
class Copy:
    def __init__(self,model,c,pilot):
        self.model,self.r=model,c['recipe']
        self.mem,opt,_=a.setup(model,self.r)
        assert digest(pilot)==c['pilot']
        h.restore(pilot,dict(c['parent'],recipe=self.r),self.mem,opt)
    @torch.no_grad()
    def prefill(self,ctx):return a.encode(self.model,self.mem,self.r,h.tensor(self.model,[ctx]))
    @torch.no_grad()
    def ask(self,st,q,cap=9):
        ids=[];qq=h.tensor(self.model,[q])
        for _ in range(cap):
            ids.append(int(a.logits(self.model,self.mem,self.r,st,qq,h.tensor(self.model,[ids]).view(1,-1).long(),1)[0,-1].argmax()))
            if ids[-1] in EOS:break
        return ids

# ---------- architecture F, read-only ----------
class Neural:
    def __init__(self,model,c,ck,pilot):
        self.model=model; ref=origin(c); dev=self.dev=model.device
        if c['fresh']:
            torch.manual_seed(227); base=ref['origin']['origin']
            model.eval().requires_grad_(False)
            mem,tmp,_=first.e.init(model,base); first.cap.widen(mem,tmp); first.w.add(model,mem,tmp,base); r=base['recipe']
        else:mem,r=first.setup(model,ref,ck)
        mem.eval().requires_grad_(False)
        assert digest(pilot)==c['pilot'],'checkpoint hash'
        st=torch.load(pilot,map_location='cpu',weights_only=True)
        assert st['contract']==c['parent']
        self.vocab: Float[torch.Tensor, "vocab_size D_model"] = mem[0].copy_path.vocab
        self.ad=diag.Adapter(self.vocab,mem[0].w,'address'); self.ad.load_state_dict(st['adapter'])
        self.head: Float[torch.Tensor, "D_model H*d_m"] = st["head"].to(dev)
        self.halt: Float[torch.Tensor, "H*d_m+9"] = st["extra"]["halt"].to(dev)
        mods,_=attach(model,dev)
        ch={k:t for k,t in mem.named_parameters() if '.lora.' in k or k.split('.')[1] in ('initial','lr','decay','gate','scale','bias')}
        ch.update({'qwen.'+k:t for k,t in mods.named_parameters()})
        assert ch.keys()==st['changed'].keys()
        with torch.no_grad():
            for k,t in ch.items():t.copy_(st['changed'][k])
        for t in list(mods.parameters())+list(self.ad.parameters()):t.requires_grad_(False)
        self.mem,self.r,self.d=mem,dict(r,controller='off'),mem[0].w
        self.N=len(mem); self.eos=r['eos']
    def init(self, l) -> tuple[Float[torch.Tensor, "H d_m d_f"], Float[torch.Tensor, "H d_f d_m"]]:
        x: Float[torch.Tensor, "H d_m d_base"]
        t: Float[torch.Tensor, "H d_base d_m"]
        x,t=(F.normalize(v,dim=-2) for v in l.initial)
        return (torch.cat([x,x.roll(1,-2)],-1),F.normalize(torch.cat([t,t.roll(1,-1)],-2),dim=-2))
    @torch.no_grad()
    def prefill(self,ctx,mask=None,zero=False,snaps=()):
        ids: Int[torch.Tensor, "1 S"] = h.tensor(self.model, [ctx])
        loc: Float[torch.Tensor, "1 1 S d_m"] = self.ad.address(ids, self.vocab)
        count = 0
        self.stats = []
        self.snap = {}
        cur=[None]*self.N
        mk: Int[torch.Tensor, "S"] | None = None if mask is None else torch.tensor(mask,device=self.dev)
        def step(
            w: tuple[Float[torch.Tensor, "*batch H d_in d_out"], ...],
            mu: tuple[Float[torch.Tensor, "B H d_in d_out"], ...] | tuple[float, ...],
            k: Float[torch.Tensor, "B H C d_m"],
            v: Float[torch.Tensor, "B H C d_m"],
            eta: Float[torch.Tensor, "B H C 1"],
            beta: Float[torch.Tensor, "B H 1 1"],
        ):
            nonlocal count
            i,l=divmod(count,self.N); count+=1
            k=F.normalize(k+.15*loc[:,:,512*i:512*(i+1)],dim=-1)
            if not i:
                u,t=w; w=(torch.cat([u,u.roll(1,-2)],-1),F.normalize(torch.cat([t,t.roll(1,-1)],-2),dim=-2))
            if mk is not None:
                mm: Int[torch.Tensor, "C"] = mk[512*i:512*(i+1)]
                if zero:eta=eta*(mm!=0)[None,None,:,None]
            new,vel=a.update(w,mu,k,v@self.ad.value,eta,beta,'dot')
            if mk is not None and not zero:
                e: Float[torch.Tensor, "C"] = eta[0,:,:,0].mean(0)
                role=[float(e[mm==j].mean()) if (mm==j).any() else None for j in range(4)]
                rel: Float[torch.Tensor, ""] = (
                    sum((x - y).square().sum() for x, y in zip(new, w)) / sum(y.square().sum() for y in w)
                ).sqrt()
                self.stats.append([i,l,*role,float(rel),float(beta.mean())])
            cur[l]=new
            if l==self.N-1 and (i+1) in snaps:self.snap[i+1]=list(cur)
            return new,vel
        with patch.object(s.bank.m,'step',step):
            _,banks,cache=a.encode(self.model,self.mem,self.r,ids)
        assert cache is None and count==self.N*((len(ctx)+511)//512)
        return banks
    @torch.no_grad()
    def read(
        self, banks, q, prior, parts_out: list[Float[torch.Tensor, "L H*d_m"]] | None = None
    ) -> tuple[Float[torch.Tensor, "vocab_size"], Float[torch.Tensor, "S_logits vocab_size"]]:
        q: Int[torch.Tensor, "1 S_query"] = h.tensor(self.model, [q])
        prior: Int[torch.Tensor, "1 S_prefix"] = h.tensor(self.model, [prior]).view(1, -1).long()
        size = prior.size(1) + 1
        addr: Float[torch.Tensor, "1 1 S d_m"] = self.ad.address(torch.cat([q, prior], 1), self.vocab)
        parts: list[Float[torch.Tensor, "1 S_logits H*d_m"]] = []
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
                a.read(z, tuple(w)) - a.read(z, self.init(l)), (self.d,), eps=1e-12
            )
            out: Float[torch.Tensor, "R S H*d_m"] = (
                delta.transpose(1, 2) * F.silu(l.gate(u)).unsqueeze(-1)
            ).flatten(2)
            parts.append(out[:,-size:]); return out
        with patch.object(a,'recall',recall):
            z: Float[torch.Tensor, "1 S_logits vocab_size"] = a.logits(
                self.model, self.mem, self.r, (None, banks, None), q, prior, size
            )
        x: Float[torch.Tensor, "1 S_logits H*d_m"] = torch.stack(parts).mean(0)
        aux: Float[torch.Tensor, "1 S_logits vocab_size"] = 32 * (
            F.normalize(F.linear(x, self.head), dim=-1) @ self.vocab.T
        )
        sc: Float[torch.Tensor, "1 S_logits vocab_size"] = z + aux
        sc[:, 0] = aux[:, 0]
        pos: Int[torch.Tensor, "S_logits"] = torch.arange(size,device=self.dev).clamp(max=8)
        halt: Float[torch.Tensor, "1 S_logits"] = 16 * (
            F.normalize(x, dim=-1) @ self.halt[:-9] + self.halt[-9:][pos]
        )
        sc[:,:,self.eos]=torch.where(halt>0,1e5,-1e5); sc[:,:,151643 if self.eos==151645 else self.eos]=sc[:,:,self.eos] if self.eos!=151645 else -1e5
        if parts_out is not None:parts_out.append(torch.stack(parts)[:,0,0])
        return sc[0,-1],aux[0]
    def ask(self,banks,q,cap=9):
        ids=[]
        for _ in range(cap):
            ids.append(int(self.read(banks,q,ids)[0].argmax()))
            if ids[-1]==self.eos:break
        return ids

def attribution(sys,rows,limit):
    """Which layers does the direct first-token readout listen to? Exact linear split before normalization."""
    out=[]
    for j,b in enumerate(rows[:limit]):
        st=sys.prefill(b['ctx']); golds=[r['y'][0] for r in b['rows']]
        for i,r in enumerate(b['rows']):
            box=[]; sys.read(st,r['q'],[],box); P=box[0]   # layers x width
            rep=F.linear(P/sys.N,sys.head)                 # layer contributions, sum is the unnormalized readout
            tot=rep.sum(0); alt=[g for g in golds if g!=r['y'][0]]
            dirn=sys.vocab[r['y'][0]]-(sys.vocab[alt].mean(0) if alt else sys.vocab.mean(0))
            out.append(dict(margin=((rep@dirn)/tot.norm()).tolist(),part=P.norm(dim=-1).tolist(),proj=rep.norm(dim=-1).tolist()))
        if j%12==0:print('attribution',j+1,flush=True)
    return out

def traces(sys,ds,task):
    out={}
    for L in ('2048','16384'):
        rows=[]
        for b in ds['trace'][task+L]:
            snaps=tuple(x for x in (1,2,4,8,16,24,32) if x<=len(b['ctx'])//512)
            end=sys.prefill(b['ctx'],b['mask'],snaps=snaps); stats=sys.stats; snap=sys.snap
            rec=dict(stats=stats,path={k:[sys.ask(w,r['q']) for r in b['rows']] for k,w in snap.items()},native=[sys.ask(end,r['q']) for r in b['rows']])
            quiet=sys.prefill(b['ctx'],b['mask'],zero=True); rec['quiet']=[sys.ask(quiet,r['q']) for r in b['rows']]
            rows.append(rec); print('trace',task,L,len(rows),flush=True)
        out[L]=rows
    return out

def work(c,model,ds,p,commit,paths):
    k=c['kind']; out={}; lim=c.get('limit')
    if k=='full':
        sys=Full(model,shot=ds['shot'] if c['prompt']=='shot' else None,ban=placeholder_mask(model) if c['prompt']=='ban' else None)
        out['answers']=sweep(sys,ds,c['panels'],lim)
    elif k=='lora':
        ds222=json.loads(Path(paths['222']).read_bytes())
        out['logs']=lora_fit(model,ds222,c,p,commit)
        out['answers']=sweep(Full(model),ds,c['panels'],lim)
    elif k=='copy':
        out['answers']=sweep(Copy(model,c['contract'],paths['pilot']),ds,c['panels'],lim)
    else:
        sys=Neural(model,c['contract'],paths['ck'],paths['pilot'])
        if c.get('panels'):out['answers']=sweep(sys,ds,c['panels'],lim)
        if c.get('attr'):out['attr']={q:attribution(sys,ds[q.split('/')[0]][q.split('/')[1]],c['attr']) for q in c['attrpanels']}
        if c.get('trace'):out['trace']=traces(sys,ds,c['trace'])
    return out

@app.function(image=image,**dict(m.opts,gpu='A100-40GB',max_containers=3,timeout=5400))
def run(c):
    start=time.monotonic(); s.base.artifacts.reload()
    assert digest('/review.json')==c['data'] and c['source']==digest(__file__)
    ds=json.loads(Path('/review.json').read_bytes()); folder=ROOT/c['name']; folder.mkdir(parents=True,exist_ok=True)
    paths={'222':'/stream222.json'}
    recipe=c['recipe']
    if c['kind'] in ('neural','copy'):
        con=c['contract']; par=con['parent']; src=ROOT.parent/par['app']/par['name']
        if c['kind']=='neural':
            ref=origin(con); recipe=ref['origin']['origin']['recipe']
            paths.update(ck=prev.ROOT/ref['origin']['name']/'step576.pt',pilot=src/'resume.pt')
        else:paths['pilot']=src/f"step{par['steps']}.pt"
    model=a.b.load(recipe)
    print('start',c['name'],torch.cuda.get_device_name(),flush=True)
    out=work(c,model,ds,folder,s.base.artifacts.commit,paths)
    res=dict(contract={k:v for k,v in c.items() if k!='contract'},seconds=time.monotonic()-start,gpu=torch.cuda.get_device_name(),peak=torch.cuda.max_memory_allocated()/1e6,**out)
    (folder/'result.json').write_text(json.dumps(res)); s.base.artifacts.commit()
    print('finished',c['name'],round(res['seconds']),flush=True)
    return res
