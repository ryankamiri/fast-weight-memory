"""Retrieval before reasoning. Paired word and sequence generation across five architectures."""
import json
import math
import re
import time
from pathlib import Path
import modal
from jaxtyping import Float, Int
import torch
from torch.nn import functional as F
from tokenizers import Tokenizer
from scripts import modal_assoc142 as copy
from scripts import modal_matched142 as core
from scripts.modal_matched142 import base, bank, m

DIR=core.DIR.parent/'143_retrieval_curriculum'
NAME='taal-143-retrieval-curriculum'
ARMS={'S':'banks-copy','R':'copy','H':'banks-direct','A':'direct','J':'dual'}
NAMES=['words','selection','sequences','longer','ruler','locations']
DATA='d1a1de8146873eb070637ce04c2e974fbc8872faaa4c6cce4d1700726c7b6ce4'
LIMIT=2760
app=modal.App(NAME,include_source=False)
image=core.image.add_local_file(DIR/'tape.json','/tape143.json')

def config(arm,base_lr,batch):
    assert arm in ARMS and base_lr in core.RATES and batch in (8,32)
    lib=copy if arm in 'RS' else core
    c=lib.config(arm,base_lr,1420)
    lr=base_lr*math.sqrt(batch/8)
    c.update(name=f'{arm}-{ARMS[arm]}-base{round(base_lr*1e4)}-batch{batch}',seed=143017,router_seed=143048,
             lr=lr,base_lr=base_lr,batch=batch,micro=4,lr_proj=.05*lr,router_lr=3*lr,
             warmup=192//batch,updates=4608//batch,steps=4608//batch,extra=512//batch,
             split='curriculum',files={'tape143.json':DATA,'tokenizer.json':core.DATA['tokenizer.json']},
             min_fraction=.3,gate=4,eos=151645,version=143,stages=[96,128,160,96,96,64])
    c['sources'].extend([base.digest(__file__),base.digest(copy.__file__)])
    return c

def setup(model,c):
    return (copy if c['arm'] in 'RS' else core).setup(model,c)

def encode(model,mem,x,c,repeat,off=False):
    return (copy if c['arm'] in 'RS' else core).encode(model,mem,x,c,repeat,off)

def query(model,mem,ids,c,states,last):
    """The query path of report 142 with all supervised prefix positions retained."""
    arm=c['arm']
    mat=None
    if arm in 'RS':
        mat,states=states
    if arm=='R':
        logits=model(input_ids=ids,use_cache=False,logits_to_keep=last).logits.float()
    else:
        x: Float[torch.Tensor, "B S D_model"] = model.model.embed_tokens(ids)
        n,t,_=x.shape
        pos: Int[torch.Tensor, "S"] = torch.arange(t,device=x.device)
        rope=model.model.rotary_emb(x,pos[None])
        causal=pos[:,None]>=pos[None,:]
        route=bank.mix(mem,x,False) if c['banks'] else None
        for i,l in enumerate(model.model.layers):
            a=l.self_attn
            u=l.input_layernorm(x)
            raw=[p(u) for p in (a.q_proj,a.k_proj,a.v_proj)]
            def heads(z: Float[torch.Tensor, "B S D_proj"]) -> Float[torch.Tensor, "B h S d_head"]:
                return z.view(n, t, -1, a.head_dim).transpose(1, 2)
            q,k,v=map(heads,raw)
            qr,kr=m.apply_rotary_pos_emb(q,k,*rope)
            h=direct=None
            if arm in 'AJ':
                if str(i) in mem:
                    mod=mem[str(i)]
                    aa,bb=states[i]
                    z=F.rms_norm(q.transpose(1,2),(a.head_dim,),eps=1e-6).reshape(n,1,-1,a.head_dim)
                    r=(F.silu(z@aa)@bb).reshape(n,t,-1,a.head_dim)
                    direct=(F.rms_norm(r,(a.head_dim,))*mod.gate.tanh()).flatten(2)
                    if arm=='J':h=a.o_proj(direct)
            else:
                h,_=bank.layer(mem[i],u,raw,rope,states[i],a.head_dim,False,route)
                if arm=='H':direct=h
            if h is not None:
                _,mk=m.apply_rotary_pos_emb(q,heads(a.k_proj(h)),*rope)
                kr=torch.cat((kr,mk),2)
                v=torch.cat((v,heads(a.v_proj(h))),2)
            copies=q.size(1)//kr.size(1)
            z=F.scaled_dot_product_attention(qr,kr.repeat_interleave(copies,1),v.repeat_interleave(copies,1),
                attn_mask=causal.repeat(1,2) if h is not None else causal,scale=a.scaling)
            z=z.transpose(1,2).flatten(2)
            x=x+a.o_proj(z if direct is None else z+direct)
            x=x+l.mlp(l.post_attention_layernorm(x))
        logits=model.lm_head(model.model.norm(x[:,-last:])).float()
    if mat is None:return logits
    cp=mem[0].copy_path
    sal,tokens=cp.features(model,ids)
    pos=torch.arange(ids.size(1),device=ids.device)
    delta=pos[-last:,None]-pos[None,:]
    mask=(delta>=0)&(delta<24)
    weights=sal[:,None,:,0].masked_fill(~mask[None],-torch.inf).softmax(-1)
    z=F.normalize((weights@tokens)@mat,dim=-1)
    return logits+c['copy_gain']*cp.gain.clamp(-2,2).exp()*(z@cp.vocab.T)

def tensorize(parts,device):
    def gather(k):
        return torch.tensor([row for g in parts for row in g[k]],dtype=torch.long,device=device)
    ctx,q,y=map(gather,('ctx','q','y'))
    rep=len(q)//len(ctx)
    assert rep in (1,2) and len(q)==4 and rep*len(ctx)==len(q)
    return ctx,q,y,rep

def pieces(parts,device):
    x,q,y,rep=tensorize(parts,device)
    step=2 if x.size(1)>512 else 4
    for i in range(0,len(q),step):
        yield x[i//rep:(i+step)//rep],q[i:i+step],y[i:i+step],rep

def score_prefix(model,mem,c,x,q,y,rep,off=False):
    st=encode(model,mem,x,c,rep,off)
    return query(model,mem,torch.cat((q,y[:,:-1]),1),c,st,y.size(1))

def set_lr(opt,c,i):
    total=c['updates']
    h=c['warmup']
    f=i/h if i<=h else c['min_fraction']+(1-c['min_fraction'])*.5*(1+math.cos(math.pi*(min(i,total)-h)/(total-h)))
    for group in opt.param_groups:group['lr']=group['peak']*f

def step(model,mem,opt,c,groups,i):
    opt.zero_grad(set_to_none=True)
    set_lr(opt,c,i)
    param=next(mem.parameters())
    before=param.detach().clone()
    losses=[]
    for parts in groups:
        for x,q,y,rep in pieces(parts,model.device):
            z=score_prefix(model,mem,c,x,q,y,rep)
            ce: Float[torch.Tensor, "R S_target"] = F.cross_entropy(
                z.flatten(0, 1), y.flatten(), reduction="none"
            ).view_as(y)
            weight=len(y)/c['batch']
            loss=ce.mean()*weight
            reg=loss.new_zeros(())
            if c['contrast'] and rep==2:
                route=bank.mix(mem,model.model.embed_tokens(q),False)[:,0,-1,0].reshape(-1,2)
                reg=.5*(1+route.prod(1)).mean()*weight
            losses.append(torch.stack([loss.detach(),reg.detach(),ce[:,:-1].detach().sum(),ce.new_tensor(y[:,:-1].numel())]))
            (loss+reg).backward()
    norm: Float[torch.Tensor, ""] = torch.nn.utils.clip_grad_norm_(
        mem.parameters(), 1.0, error_if_nonfinite=True
    )
    opt.step()
    ce,aux,nll,count=torch.stack(losses).sum(0).tolist()
    change=(before-param.detach()).abs().max().item()
    assert math.isfinite(ce+aux+nll+change) and (change>0 or i>1)
    return dict(step=i,ce=ce,aux=aux,nll=nll/count,tokens=int(count),grad=norm.item(),change=change,lr=[g['lr'] for g in opt.param_groups])

@torch.no_grad()
def evaluate(model,mem,c,groups,off=False):
    records=[]
    for parts in groups:
        for x,q,y,rep in pieces(parts,model.device):
            z=score_prefix(model,mem,c,x,q,y,rep,off)
            assert z.isfinite().all()
            pred=z.argmax(-1)
            nll=F.cross_entropy(z.flatten(0,1),y.flatten(),reduction='none').view_as(y)
            # Greedy exact success is equivalent to getting every gold prefix correct.
            alt=y.view(-1,2,y.size(1)).flip(1).view_as(y)
            first=(y!=alt).long().argmax(1)
            t=torch.arange(len(y),device=y.device)
            margin=z[t,first,y[t,first]]-z[t,first,alt[t,first]]
            for a,b,l,marg in zip(y.tolist(),pred.tolist(),nll.tolist(),margin.tolist()):
                records.append(dict(y=a,pred=b,nll=l,margin=marg))
    return records

def grade(tok,task,row,generated):
    text=tok.decode(generated)
    regex=r'(?<!\d)\d{7}(?!\d)' if task.startswith('niah') else r'\b(?:office|hallway|bathroom|garden|kitchen|bedroom)\b'
    match=re.search(regex,text.lower())
    return dict(ix=row['ix'],gold=row['gold'],ids=generated,text=text,hit=bool(match and match[0]==row['gold']),
                valid=bool(match),exact=text.strip().lower()==row['gold'])

@torch.no_grad()
def external(model,mem,c,data,tok):
    result={}
    for task,rows in data.items():
        result[task]=[]
        for row in rows:
            x=torch.tensor([row['ctx']],device=model.device)
            state=encode(model,mem,x,c,1)
            gen=[]
            for _ in range(10):
                q=torch.tensor([row['q']+gen],device=model.device)
                z=query(model,mem,q,c,state,1)
                assert z.isfinite().all()
                t=int(z[0,0].argmax())
                if t in (151643,c['eos']):break
                gen.append(t)
            result[task].append(grade(tok,task,row,gen))
    return result

def passed(scores,c):
    return all(sum(a['hit'] for a in scores[k])>=c['gate'] for k in ('niah_single_2','niah_multikey_1'))

PANELS=[('single',),('single','multi','rename'),('multi','compound','digit1','digit2','digit7'),
        ('multi','digit7','long','four'),('single','multi','rename','novel','both_new','compound','digit1','digit2','digit7','long','one','four'),
        ('location','single','multi','one','four')]
def fit(model,c,data,out,tok,commit,start,pause=0):
    mem,opt=setup(model,c)
    out.mkdir(exist_ok=True,parents=True)
    path=out/'latest.pt'
    def elapsed():return time.monotonic()-start
    def restore():
        loaded=torch.load(path,map_location=model.device,weights_only=True)
        assert loaded['contract']==c
        mem.load_state_dict(loaded['mem'])
        opt.load_state_dict(loaded['opt'])
        torch.set_rng_state(loaded['rng'].cpu())
        if model.device.type=='cuda':torch.cuda.set_rng_state(loaded['gpu'].cpu())
        assert opt.state and all(int(t['step'])<=len(loaded['steps']) for t in opt.state.values())
        return loaded['steps'],loaded['stages']
    steps,stages=restore() if path.exists() else ([],[])
    def save():
        tmp=out/'writing.pt'
        torch.save(dict(contract=c,mem=mem.state_dict(),opt=opt.state_dict(),steps=steps,stages=stages,
                        rng=torch.get_rng_state(),gpu=torch.cuda.get_rng_state() if model.device.type=='cuda' else None),tmp)
        tmp.replace(path)
        commit()
    def emit(line):print(c['name'],line,round(elapsed()),flush=True)
    plan=data['train']
    stride=c['batch']//8
    assert len(plan)==sum(c['stages']) and all(n%stride==0 for n in c['stages'])
    for j in range(len(steps),len(plan)//stride):
        items=plan[j*stride:(j+1)*stride]
        stage=items[0]['s']
        if stage==6 and not passed(stages[4]['external'],c):break
        group=[]
        for it in items:
            assert it['s']==stage
            units=it['groups']
            mid=2 if units[0]['n']==1 else 1
            group.extend([units[:mid],units[mid:]])
        assert sum(len(g['q']) for block in group for g in block)==c['batch']
        metrics=step(model,mem,opt,c,group,j+1)
        metrics.update(stage=stage,replay=sum(x['replay'] for x in items)*8,elapsed=elapsed())
        steps.append(metrics)
        i=j+1
        if i==1 or i%(64//stride)==0:
            emit(f"step {i} stage {stage} nll {metrics['nll']:.5g} change {metrics['change']:.5g}")
            (out/'updates.json').write_text(json.dumps(steps,allow_nan=False))
            if i==1:commit()
        if i==pause:
            save()
            return
        if i!=sum(c['stages'][:stage])//stride:continue
        assert len(stages)==stage-1
        rows={k:evaluate(model,mem,c,data['dev'][k]) for k in PANELS[stage-1]}
        if stage==5:
            for k in ('single','multi','digit7'):
                rows[k+'_off']=evaluate(model,mem,c,data['dev'][k],True)
        record=dict(stage=stage,step=i,scores=rows,train_tail=evaluate(model,mem,c,group))
        if stage>=5:record['external']=external(model,mem,c,data['external'],tok)
        stages.append(record)
        save()
        emit(f"saved {NAMES[stage-1]} step {i}")
        if stage==5 and passed(record['external'],c):
            import shutil
            shutil.copyfile(path,out/'ruler.pt')
            commit()
    assert len(stages)==5+int(passed(stages[4]['external'],c))
    assert len(steps)==c['updates']+c['extra']*(len(stages)-5)
    first=data['dev']['multi'][:1]
    probe=evaluate(model,mem,c,first)
    assert restore()==(steps,stages) and probe==evaluate(model,mem,c,first)
    obj=dict(contract=c,sha=base.digest(path),steps=steps,stages=stages,params=sum(t.numel() for t in mem.parameters()),
             seconds=elapsed(),peak=torch.cuda.max_memory_allocated() if model.device.type=='cuda' else 0)
    (out/'result.json').write_text(json.dumps(obj,allow_nan=False))
    commit()
    emit('complete')
    return obj

@app.function(image=image,cpu=3,memory=24576,gpu='A100-40GB',timeout=LIMIT,volumes=core.volumes,
              retries=0,max_containers=10,single_use_containers=True)
def train(c):
    start=time.monotonic()
    assert c==config(c['arm'],c['base_lr'],c['batch'])
    for path,sha in c['files'].items():assert base.digest('/'+path)==sha
    weights=Path('/weights/mone128/model.safetensors')
    assert base.digest(weights)==c['model']
    folder=Path('/tmp/qwen143')
    folder.mkdir(exist_ok=True)
    (folder/'model.safetensors').symlink_to(weights)
    (folder/'config.json').write_text(base.CONFIG)
    torch.backends.cuda.matmul.allow_tf32=False
    model=base.Qwen2ForCausalLM.from_pretrained(folder,dtype=torch.float32,attn_implementation='sdpa').cuda()
    tape=json.loads(Path('/tape143.json').read_text())
    return fit(model,c,tape,Path('/artifacts/output')/NAME/c['name'],Tokenizer.from_file('/tokenizer.json'),base.artifacts.commit,start)
