"""Replay the exact ordered S training examples from 145 on Qwen3."""
import json,time,math
from pathlib import Path
from jaxtyping import Bool, Float, Int
import torch,modal
from torch import nn
from torch.nn import functional as F
from transformers import Qwen3ForCausalLM
from architectures.taal.qwen import mone
from scripts import modal_address145 as old
from scripts.modal_address145 import prior,base,copy
from scripts.modal_curriculum143 import bank

DIR=old.DIR.parent/'146_qwen3'
NAME='taal-146-ordered-s-qwen3'
app=modal.App(NAME,include_source=False)
files={'config.json':'660db3b73d788119c04535e48cf9be5f55bc3100841a718637ae695b442f27dd',
       'model.safetensors':'f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b',
       'tape.json':'a9ab5ca0d1fc5f24456dfc7cfaf4b87149f40f0fe780699738a40b088785f5bd'}
image=old.image
for file in files:image=image.add_local_file(DIR/file,'/q3/'+file)
def config():
    c=old.config('S-order')
    c.update(name='ordered-s-qwen3-replay',version=146,layers=list(range(28)),model=files['model.safetensors'],
             steps=224,updates=224,gate=None,split='matched-replay',checkpoints=[64,96,128,160,192,224])
    c['files'].update(files)
    c['sources'].extend(base.digest(p) for p in [__file__,mone.__file__])
    return c

class Bank(mone.Memory):
    def __init__(self,att,c):
        super().__init__(att,128,4)
        self.cfg=c
        self.w=self.width
    def split(self, x: Float[torch.Tensor, "B S D_model"]) -> Float[torch.Tensor, "B H S d_m"]:
        return x.reshape(*x.shape[:2],self.heads,self.width).transpose(1,2)
    def address(self, z: Float[torch.Tensor, "B S D_proj"], i) -> Float[torch.Tensor, "B H S d_m"]:
        if i==0:
            z=z.reshape(*z.shape[:2],self.heads*self.w//self.head_dim,-1,self.head_dim).mean(3).flatten(2)
        return super().address(z,i)

def setup(model,c):
    torch.manual_seed(c['seed'])
    model.eval().requires_grad_(False)
    mem=nn.ModuleList(Bank(l.self_attn,c) for l in model.model.layers).to(model.device)
    groups=[dict(params=[p for k,p in mem.named_parameters() if ('.lora.' in k)==flag],lr=lr,peak=lr)
            for flag,lr in [(False,c['lr']),(True,c['lr_proj'])]]
    opt=torch.optim.AdamW(groups,betas=(.9,.95),weight_decay=.1)
    bank.add_router(mem,opt,model,c)
    mem[0].copy_path=copy.Copy(model)
    opt.add_param_group(dict(params=list(mem[0].copy_path.parameters()),lr=c['lr'],peak=c['lr']))
    return mem,opt

def segment(model, mem, ids: Int[torch.Tensor, "B S"], state, write=False, last=1):
    x: Float[torch.Tensor, "B S D_model"] = model.model.embed_tokens(ids)
    route: Float[torch.Tensor, "B 1 S 1"] | None = bank.mix(mem,x,write)
    b,t=ids.shape
    pos: Int[torch.Tensor, "S"] = torch.arange(t,device=x.device)
    rope: tuple[Float[torch.Tensor, "1 S d_head"], Float[torch.Tensor, "1 S d_head"]] = (
        model.model.rotary_emb(x, pos[None])
    )
    mask: Bool[torch.Tensor, "S 2*S"] = (pos[:,None]>=pos[None,:]).repeat(1,2)
    new=[]
    for i,l in enumerate(model.model.layers):
        a=l.self_attn
        u: Float[torch.Tensor, "B S D_model"] = l.input_layernorm(x)
        raw: list[Float[torch.Tensor, "B S D_proj"]] = [p(u) for p in (a.q_proj,a.k_proj,a.v_proj)]
        def heads(z: Float[torch.Tensor, "B S D_proj"]) -> Float[torch.Tensor, "B h S d_head"]:
            return z.view(b, t, -1, a.head_dim).transpose(1, 2)
        q: Float[torch.Tensor, "B h_q S d_head"]
        k: Float[torch.Tensor, "B h_kv S d_head"]
        v: Float[torch.Tensor, "B h_kv S d_head"]
        q,k,v=map(heads,raw)
        q,k=mone.apply_rotary_pos_emb(a.q_norm(q),a.k_norm(k),*rope)
        if state is not None:
            h: Float[torch.Tensor, "B S D_model"] | None
            h,s=bank.layer(mem[i],u,raw,rope,state[i],a.head_dim,write,route)
            if write:new.append(s)
            else:
                mk: Float[torch.Tensor, "B h_kv S d_head"] = a.k_norm(heads(a.k_proj(h)))
                _,mk=mone.apply_rotary_pos_emb(mk,mk,*rope)
                k=torch.cat([k,mk],2)
                v=torch.cat([v,heads(a.v_proj(h))],2)
        copies=q.size(1)//k.size(1)
        y: Float[torch.Tensor, "B h_q S d_head"] = F.scaled_dot_product_attention(q,k.repeat_interleave(copies,1),v.repeat_interleave(copies,1),
            attn_mask=mask if k.size(2)>t else None,is_causal=k.size(2)==t,scale=a.scaling)
        x=x+a.o_proj(y.transpose(1,2).flatten(2))
        x=x+l.mlp(l.post_attention_layernorm(x))
    if write:return new
    return model.lm_head(model.model.norm(x[:,-last:])).float()

def encode(model, mem, x: Int[torch.Tensor, "B T"], c, off=False):
    if off:return old.encode(model,mem,x,c,True)
    states=[(r.initial.unbind(),(0.,0.,0.)) for r in mem]
    for ids in x.split(c['segment'],1):states=segment(model,mem,ids,states,True)
    return old.offsets(model,mem[0].copy_path,x,c),[(w,None) for w,_ in states]
def read(
    model, mem, c, st, q: Int[torch.Tensor, "B S_query"], prev: Int[torch.Tensor, "B S_prefix"], last
) -> Float[torch.Tensor, "B S_logits vocab_size"]:
    ids: Int[torch.Tensor, "B S"] = torch.cat((q,prev),1)
    mats,banks=st
    z: Float[torch.Tensor, "B S_logits vocab_size"] = segment(model,mem,ids,banks,False,last)
    if mats is None:return z
    cp=mem[0].copy_path
    scores: Float[torch.Tensor, "B S_query D_score"]
    tokens: Float[torch.Tensor, "B S_query D_model"]
    scores,tokens=cp.features(model,q)
    addr: Float[torch.Tensor, "B 1 D_model"] = scores[:,-24:,0].softmax(1)[:,None]@tokens[:,-24:]
    end=prev.size(1)+1
    vec: Float[torch.Tensor, "B S_logits D_model"] = (addr[:,None]@mats[:,end-last:end]).squeeze(2)
    return z+c['copy_gain']*cp.gain.clamp(-2,2).exp()*(F.normalize(vec,dim=-1)@cp.vocab.T)

def forward(model,mem,c,parts):
    x,q,y,_=prior.tensorize(parts,model.device)
    state=encode(model,mem,x,c)
    z=read(model,mem,c,state,q,y[:,:-1],y.size(1))
    return z,y

def train_step(model,mem,opt,c,parts,i):
    opt.zero_grad(set_to_none=True)
    prior.set_lr(opt,c,i)
    p=next(mem.parameters())
    old=p.detach().clone()
    stats=[]
    for group in parts:
        z,y=forward(model,mem,c,group)
        ce: Float[torch.Tensor, "R S_target"] = F.cross_entropy(
            z.flatten(0, 1), y.flatten(), reduction="none"
        ).view_as(y)
        stats.append(torch.stack((ce[:,:-1].detach().mean(),ce[:,-1].detach().mean())))
        (ce.mean()/len(parts)).backward()
    grad=torch.nn.utils.clip_grad_norm_(mem.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    nll,eos=torch.stack(stats).mean(0).tolist()
    change=(p-old).detach().abs().max().item()
    assert math.isfinite(nll+eos+change) and (change>0 or i>1)
    return dict(i=i,nll=nll,eos=eos,lr=opt.param_groups[0]['lr'],grad=grad.item(),change=change)

@torch.no_grad()
def evaluate(model,mem,c,groups,free=False,off=False):
    rows=[]
    for parts in groups:
        x,q,y,_=prior.tensorize(parts,model.device)
        st=encode(model,mem,x,c,off)
        z=read(model,mem,c,st,q,y[:,:-1],y.size(1))
        assert z.isfinite().all()
        pred=z.argmax(-1)
        ce=F.cross_entropy(z.flatten(0,1),y.flatten(),reduction='none').view_as(y)
        actual=q[:,:0]
        if free:
            for _ in range(y.size(1)):
                a=read(model,mem,c,st,q,actual,1).argmax(-1)
                actual=torch.cat((actual,a),1)
        for target,guess,loss,gen in zip(y.tolist(),pred.tolist(),ce.tolist(),actual.tolist()):
            rows.append(dict(target=target,pred=guess,loss=loss,generated=gen))
    return rows

def hits(rows):
    return sum((x['generated'] or x['pred'])[:-1]==x['target'][:-1] for x in rows)


def fit(model,c,data,tape,path,commit):
    start=time.monotonic()
    path.mkdir(exist_ok=True,parents=True)
    mem,opt=setup(model,c)
    x,q,y,_=prior.tensorize(data['2']['train'][0],model.device)
    with torch.no_grad():
        z=segment(model,mem,q,None,last=q.size(1))
        ref=model(input_ids=q,use_cache=False).logits
        torch.testing.assert_close(z,ref,atol=.0002,rtol=.0002)
        parity=(z-ref).abs().max().item()
    records=[]; steps=[]
    ck=path/'latest.pt'
    if ck.exists():
        obj=torch.load(ck,map_location=model.device,weights_only=True)
        assert obj['contract']==c
        mem.load_state_dict(obj['mem'])
        opt.load_state_dict(obj['opt'])
        records,steps=obj['records'],obj['steps']
    assert len(tape)==c['updates']
    for i,source in enumerate(tape,1):
        if i<=len(steps):continue
        parts=[data[n]['pool'][j] for n,j in source]
        row=train_step(model,mem,opt,c,parts,i)
        row.update(source=source)
        steps.append(row)
        if i==1 or i%16==0:print('ordered S Qwen3',i,row['nll'],row['change'],round(time.monotonic()-start),flush=True)
        if i not in c['checkpoints']:continue
        n=2+c['checkpoints'].index(i)
        d=data[str(n)]
        scores={k:evaluate(model,mem,c,v,True) for k,v in d.items() if k!='pool'}
        scores['pool']=evaluate(model,mem,c,d['pool'])
        scores['off']=evaluate(model,mem,c,d['known'],True,True)
        records.append(dict(n=n,step=i,scores=scores))
        tmp=path/'next.pt'
        torch.save(dict(contract=c,steps=steps,records=records,mem=mem.state_dict(),opt=opt.state_dict()),tmp)
        tmp.replace(ck)
        commit()
        print('held',n,hits(scores['both']),'dual',hits(scores['dual']),flush=True)
    obj=torch.load(ck,map_location=model.device,weights_only=True)
    mem.load_state_dict(obj['mem'])
    opt.load_state_dict(obj['opt'])
    assert opt.state and evaluate(model,mem,c,data[str(records[-1]['n'])]['both'],True)==records[-1]['scores']['both']
    result=dict(contract=c,records=records,steps=steps,parity=parity,sha=base.digest(ck),seconds=time.monotonic()-start)
    (path/'result.json').write_text(json.dumps(result,allow_nan=False))
    commit()
    return result

@app.function(image=image,cpu=3,memory=24576,gpu='A100-40GB',timeout=1450,volumes=old.core.volumes,
              retries=0,max_containers=1,single_use_containers=True)
def train(c):
    assert c==config() and base.digest('/address145.json')==old.SHA
    for f,h in files.items():assert base.digest('/q3/'+f)==h
    torch.backends.cuda.matmul.allow_tf32=False
    model=Qwen3ForCausalLM.from_pretrained('/q3',dtype=torch.float32,attn_implementation='sdpa').cuda()
    return fit(model,c,json.loads(Path('/address145.json').read_text()),json.loads(Path('/q3/tape.json').read_text()),
               Path('/artifacts/output')/NAME/c['name'],base.artifacts.commit)
