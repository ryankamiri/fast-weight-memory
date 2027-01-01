"""Additional controlled trials with content-addressed fast weights."""
import re
from scripts import modal_matched142 as core
from jaxtyping import Float, Int
from scripts.modal_matched142 import (DIR,DATA,LIMIT,base,torch,nn,F,json,Path,modal,volumes,image,
                                     bank,panels,time,Tokenizer,math)
NAME='taal-142-content-addressing'
app=modal.App(NAME,include_source=False)
ARMS=dict(R='associative-copy',S='banks-plus-copy')
def config(arm,rate,seed):
    assert arm in ARMS
    c=core.config('C' if arm=='S' else 'M',rate,seed)
    c.update(arm=arm,name=f'{arm}-{ARMS[arm]}-lr{round(rate*10000)}-s{seed}',copy_gain=32.)
    c['sources'].append(base.digest(__file__))
    return c

class Copy(nn.Module):
    """One bounded matrix for arbitrary token associations, with a learned write score."""
    def __init__(self,model):
        super().__init__()
        d=model.config.hidden_size
        self.where=nn.Linear(d,2,bias=False,device=model.device)
        nn.init.zeros_(self.where.weight)
        self.gain=nn.Parameter(torch.zeros((),device=model.device))
        self.register_buffer('vocab',F.normalize(model.model.embed_tokens.weight.detach(),dim=-1),persistent=False)

    def features(self,model,ids):
        with torch.no_grad():
            x=model.model(input_ids=ids,use_cache=False).last_hidden_state
            x=F.rms_norm(x,(x.size(-1),),eps=1e-6)
        return self.where(x),self.vocab[ids]

    def write(self,model,ctx,size,off):
        if off:return None
        state=0.
        for ids in ctx.split(size,1):
            scores,tokens=self.features(model,ids)
            t=ids.shape[1]
            i: Int[torch.Tensor, "t"] = torch.arange(t,device=ids.device)
            delta=i[:,None]-i[None,:]
            mask=(delta>=1)&(delta<=12)
            # Each token is a potential value. Read its preceding local key.
            # Avoid all-masked softmax for the first position, then skip its write.
            if t<2:continue
            logits=scores[:,None,:,0].expand(-1,t-1,-1).masked_fill(~mask[None,1:],-torch.inf)
            keys=F.normalize(logits.softmax(-1)@tokens,dim=-1)
            values=tokens[:,1:]*scores[:,1:,1:].softmax(1)
            state=state+keys.transpose(1,2)@values
        return state

    def read(self,model,q,state,gain):
        if state is None:return 0.
        scores,tokens=self.features(model,q)
        query=scores[:,-24:,0].softmax(1)[:,None]@tokens[:,-24:]
        read=F.normalize((query@state).squeeze(1),dim=-1)
        return (gain*self.gain.clamp(-2,2).exp())*(read@self.vocab.T)

def setup(model,c):
    model.eval().requires_grad_(False)
    if c['arm']=='S':
        mem,opt=core.setup(model,c)
        mem[0].copy_path=Copy(model)
        opt.add_param_group(dict(params=list(mem[0].copy_path.parameters()),lr=c['lr'],peak=c['lr']))
    else:
        torch.manual_seed(c['seed'])
        mem=nn.ModuleList([nn.Module()])
        mem[0].copy_path=Copy(model)
        opt=torch.optim.AdamW([dict(params=list(mem.parameters()),lr=c['lr'],peak=c['lr'])],betas=(.9,.95),weight_decay=.1)
    return mem,opt

def encode(model,mem,ctx,c,repeat=1,off=False):
    mat=mem[0].copy_path.write(model,ctx,c['segment'],off)
    if mat is not None:mat=mat.repeat_interleave(repeat,0)
    banks=core.encode(model,mem,ctx,c,repeat,off) if c['banks'] else None
    return mat,banks

def local(model,mem,q,c,write,st):
    assert not write
    mat,banks=st
    if c['banks']:z=core.local(model,mem,q,c,False,banks)
    else:z=model(input_ids=q,use_cache=False,logits_to_keep=1).logits[:,-1].float()
    return z+mem[0].copy_path.read(model,q,mat,c['copy_gain'])

def predict(model,mem,x,c,multi,off=False):
    n=c['segment']*2
    k=2 if multi else 1
    if multi:assert torch.equal(x[::2,:n],x[1::2,:n])
    st=encode(model,mem,x[::k,:n],c,k,off)
    return local(model,mem,x[:,n:-1],c,False,st)

def update(model,mem,opt,b,c,i,multi):
    opt.zero_grad(set_to_none=True)
    for g in opt.param_groups:
        w=c['warmup']
        g['lr']=g['peak']*i/w if i<=w else 1e-5+(g['peak']-1e-5)*.5*(1+math.cos(math.pi*(i-w)/(c['updates']-w)))
    p=next(mem.parameters())
    old=p.detach().clone()
    ce=penalty=0.
    for x in b.split(c['micro']):
        z=predict(model,mem,x,c,multi)
        loss: Float[torch.Tensor, ""] = F.cross_entropy(z,x[:,-1])*len(x)/len(b)
        ce+=loss.detach().item()
        if c['contrast'] and multi:
            q=model.model.embed_tokens(x[:,2*c['segment']:-1])
            gates=bank.mix(mem,q,False)[:,0,-1,0].reshape(-1,2)
            reg=.5*(1+gates.prod(1)).mean()*len(x)/len(b)
            penalty+=reg.detach().item()
            loss=loss+reg
        loss.backward()
    norm: Float[torch.Tensor, ""] = torch.nn.utils.clip_grad_norm_(
        mem.parameters(), 1.0, error_if_nonfinite=True
    )
    opt.step()
    change=(old-p.detach()).abs().max().item()
    assert math.isfinite(change+ce+penalty) and (change>0 or i>1)
    return dict(step=i,nll=ce,aux=penalty,multi=multi,change=change,grad=norm.item(),lr=[g['lr'] for g in opt.param_groups])

@torch.no_grad()
def measure(model,mem,data,c,multi,off=False):
    z=torch.cat([predict(model,mem,x,c,multi,off) for x in data.split(8)])
    assert z.isfinite().all()
    y=data[:,-1]
    j=torch.arange(len(y),device=y.device)
    margin=z[j,y]-z[j,y[j^1]]
    target=z[j,y]
    pred: Int[torch.Tensor, "B"] = z.argmax(1)
    hit=pred==y
    return dict(pred=pred.tolist(),target=y.tolist(),nll=F.cross_entropy(z,y,reduction='none').tolist(),
                margin=margin.tolist(),rank=((z>target[:,None]).sum(1)+1).tolist(),hits=int(hit.sum()),
                both=int(hit.view(-1,2).all(1).sum()),all4=int(hit.view(-1,4).all(1).sum()))

@torch.no_grad()
def transfer(model,mem,c,external,tok):
    results={}
    for task,group in external.items():
        results[task]=[]
        for row in group['rows']:
            ctx=torch.tensor([row['ctx']],device=model.device)
            st=encode(model,mem,ctx,c)
            ans=[]
            for _ in range(10):
                q=torch.tensor([row['q']+ans],device=model.device)
                token=int(local(model,mem,q,c,False,st).argmax(1))
                if token in (151643,151645):break
                ans.append(token)
            text=tok.decode(ans)
            pattern=r'(?<!\d)\d{7}(?!\d)' if task.startswith('niah') else r'\b(?:office|hallway|bathroom|garden|kitchen|bedroom)\b'
            match=re.search(pattern,text.lower())
            results[task].append(dict(index=row['index'],gold=row['gold'],pred=text,ids=ans,
                                      hit=bool(match and match[0]==row['gold'])))
    return results

def fit(model,data,c,out,commit,external,tok,start,pause=None):
    mem,opt=setup(model,c)
    out.mkdir(exist_ok=True,parents=True)
    path=out/'latest.pt'
    def restore():
        ck=torch.load(path,map_location=model.device,weights_only=True)
        assert ck['contract']==c
        mem.load_state_dict(ck['mem'])
        opt.load_state_dict(ck['opt'])
        torch.set_rng_state(ck['rng'].cpu())
        if model.device.type=='cuda':torch.cuda.set_rng_state(ck['gpu'].cpu())
        assert opt.state and all(v['step'].item()==len(ck['steps']) for v in opt.state.values())
        return ck['steps'],ck['probes']
    steps,probes=restore() if path.exists() else ([],[])
    def elapsed():return time.monotonic()-start
    def panel(k):return data[c['split']+'_'+k]
    def log(x):return json.dumps(x,allow_nan=False)
    for j in range(len(steps),c['updates']):
        form,ix,multi=data['order'][j]
        row=update(model,mem,opt,data['t'+str(form)][ix],c,j+1,bool(multi))
        row.update(elapsed=elapsed(),form=form)
        steps.append(row)
        i=j+1
        if i==1 or i%64==0 or i==c['updates']:
            print(c['name'],i,row['nll'],row['change'],round(elapsed()),flush=True)
            (out/'updates.json').write_text(log(steps))
            if i==1:commit()
        if i%192==0 or i==c['updates'] or i==pause:
            if i%192==0:
                probes.append(dict(step=i,train=measure(model,mem,data['t0'][1],c,True)))
            tmp=out/'saving.pt'
            torch.save(dict(contract=c,mem=mem.state_dict(),opt=opt.state_dict(),steps=steps,probes=probes,
                            rng=torch.get_rng_state(),gpu=torch.cuda.get_rng_state() if model.device.type=='cuda' else None),tmp)
            tmp.replace(path)
            commit()
            if i==pause:return
    train_seconds=elapsed()
    ref=measure(model,mem,panel('multi')[:8],c,True)
    assert restore()[0]==steps and ref==measure(model,mem,panel('multi')[:8],c,True)
    scores={k:measure(model,mem,panel(k),c,k!='single') for k in ('single','multi','names','unseen','reword')}
    for k in ('single','multi'):
        scores[k+'_off']=measure(model,mem,panel(k),c,k!='single',True)
    exposed=[]
    for form,ix,multi in data['order'][-16:]:
        exposed.append(measure(model,mem,data['t'+str(form)][ix],c,bool(multi)))
    bench=transfer(model,mem,c,external,tok) if c['split']=='test' else {}
    nstate=model.config.hidden_size**2 + (sum(x.initial.numel()*4 for x in mem) if c["banks"] else 0)
    obj=dict(contract=c,steps=steps,probes=probes,sha=base.digest(path),scores=scores,exposed=exposed,transfer=bench,
             params=sum(p.numel() for p in mem.parameters()),state_bytes=nstate*4,train_seconds=train_seconds,
             peak=torch.cuda.max_memory_allocated() if model.device.type=='cuda' else 0,seconds=elapsed())
    (out/'result.json').write_text(log(obj))
    commit()
    return obj

@app.function(image=image,cpu=3,memory=24576,gpu='A100-40GB',timeout=LIMIT,volumes=volumes,
              retries=0,max_containers=10,single_use_containers=True)
def train(c):
    start=time.monotonic()
    assert c==config(c['arm'],c['lr'],c['seed'])
    for path,sha in DATA.items():assert base.digest('/'+path)==sha
    weights=Path('/weights/mone128/model.safetensors')
    assert base.digest(weights)==c['model']
    folder=Path('/tmp/qwen142')
    folder.mkdir(exist_ok=True)
    (folder/'model.safetensors').symlink_to(weights)
    (folder/'config.json').write_text(base.CONFIG)
    torch.backends.cuda.matmul.allow_tf32=False
    model=base.Qwen2ForCausalLM.from_pretrained(folder,dtype=torch.float32,attn_implementation='sdpa').cuda()
    data=panels(c,'/data.npz','cuda')
    ext=json.loads(Path('/transfer.json').read_text())
    return fit(model,data,c,Path('/artifacts/output')/NAME/c['name'],base.artifacts.commit,ext,
               Tokenizer.from_file('/tokenizer.json'),start)
