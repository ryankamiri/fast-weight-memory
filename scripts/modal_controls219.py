"""Attention references and a separately trained copy reader on study 218's data."""
from scripts import modal_campaign172 as a, modal_binding218 as fit
from jaxtyping import Bool, Float, Int
from scripts.modal_campaign172 import torch,F,h,m,s,modal,time,digest,Path,json
from scripts.modal_sweep166 import region
import gc
NAME='taal-219-word-controls'
T=fit.T.parent/'219_controls'
ROOT=a.ROOT.parent/NAME
app=modal.App(NAME,include_source=False)
image=a.image.add_local_file(fit.T/'stream.json','/controls219.json')
def check(c):
    assert digest(__file__)==c['source'] and c['app']==NAME and digest(fit.__file__)==c['fit']
    assert c['name'] in ['full-attention','rolling-512','ordered-copy']
    assert c['steps']==(864 if c['name']=='ordered-copy' else 0)
    a.check(c['recipe'])
    assert c['recipe']['name']=='span4-lr5' and c['recipe']['path']=='copy'
def now(device):
    if device.type=='cuda':torch.cuda.synchronize()
    return time.monotonic()
def size(x):
    return x.numel()*x.element_size() if torch.is_tensor(x) else sum(map(size,x)) if isinstance(x,(tuple,list)) else 0
def train(model,c,ds,folder,commit,mem,opt):
    r=c['recipe']
    log=[]
    for j in [c['steps'],c['steps']//2]:
        ck=folder/f'step{j}.pt'
        if ck.exists():
            log,_=h.restore(ck,c,mem,opt)
            assert len(log)==j
            break
    for i in range(len(log),c['steps']):
        b=fit.select(ds,i,1,'all')
        rows=b['rows']
        x: Int[torch.Tensor, "B T"] = h.tensor(model,[b['ctx']])
        q: Int[torch.Tensor, "R S_query"] = h.tensor(model,[r0['q'] for r0 in rows])
        L=max(len(row['y']) for row in rows)
        y: Int[torch.Tensor, "R S_target"] = h.tensor(
            model, [row["y"] + [-100] * (L - len(row["y"])) for row in rows]
        )
        opt.zero_grad(set_to_none=True)
        mat,_,_=a.encode(model,mem,r,x)
        z=a.logits(model,mem,r,(mat.expand(len(rows),-1,-1,-1),None,None),q,y[:,:-1].clamp_min(0),L)
        loss: Float[torch.Tensor, ""] = F.cross_entropy(z.flatten(0,1),y.flatten())
        loss.backward()
        norm: Float[torch.Tensor, ""] = torch.nn.utils.clip_grad_norm_(
            mem.parameters(), 1.0, error_if_nonfinite=True
        )
        watched=mem[0].head167[-1].weight
        old=watched.detach().clone()
        opt.step()
        delta=(watched.detach()-old).abs().max().item()
        log.append([loss.item(),norm.item(),delta])
        if i<2 or (i+1)%72==0:print('update',c['name'],i+1,log[-1],flush=True)
        if i+1 in (c['steps']//2,c['steps']):
            assert any(l[-1]>0 for l in log)
            sha=h.save(folder,c,mem,opt,log,{})
            commit()
            ck=folder/f'step{i+1}.pt'
            assert sha==digest(ck) and h.restore(ck,c,mem,opt)[0]==log
    opt.zero_grad(set_to_none=True)
    return log
@torch.no_grad()
def generate(model,r,mode,b,mem=None,verify=False):
    dev=model.device
    win=512 if mode=='rolling-512' else None
    x: Int[torch.Tensor, "B T"] = h.tensor(model,[b['ctx']])
    row=b['rows'][0]
    q: Int[torch.Tensor, "R S_query"] = h.tensor(model,[row['q']])
    if dev.type=='cuda':torch.cuda.reset_peak_memory_stats()
    start=now(dev)
    if mem is not None:
        st=a.encode(model,mem,r,x)
        nb=size(st)
    else:
        cache=None
        for off in range(0,x.size(1),512):
            block=x[:,off:off+512]
            mask: Bool[torch.Tensor, "1 1 S S_kv"] | None = (
                region(min(win, off) + block.size(1), win, dev)[:, :, -block.size(1) :] if win else None
            )
            pos: Int[torch.Tensor, "1 S"] = torch.arange(off,off+block.size(1),device=dev)[None]
            cache=model.model(input_ids=block,past_key_values=cache,attention_mask=mask,position_ids=pos,use_cache=True).past_key_values
            if win:
                for layer in cache.layers:
                    layer.keys=layer.keys[:,:,-win:].clone()
                    layer.values=layer.values[:,:,-win:].clone()
        nb=sum(size((l.keys,l.values)) for l in cache.layers)
    enc=now(dev)
    ids=[]
    for j in range(9):
        if mem is not None:
            z: Float[torch.Tensor, "vocab_size"] = a.logits(model,mem,r,st,q,h.tensor(model,[ids]),1)[0,-1]
        else:
            cur=q if not j else h.tensor(model,[ids[-1:]])
            off=x.size(1)+(q.size(1)+j-1 if j else 0)
            pos=torch.arange(off,off+cur.size(1),device=dev)[None]
            mask=region(cache.get_seq_length()+cur.size(1),win,dev)[:,:,-cur.size(1):] if win else None
            out=model(input_ids=cur,past_key_values=cache,position_ids=pos,attention_mask=mask,use_cache=True,logits_to_keep=1)
            cache=out.past_key_values
            if win:
                for layer in cache.layers:
                    layer.keys=layer.keys[:,:,-win:].clone()
                    layer.values=layer.values[:,:,-win:].clone()
            z=out.logits[0,-1]
            if verify:
                full: Int[torch.Tensor, "B T"] = h.tensor(model,[b['ctx']+row['q']+ids])
                ref=model(input_ids=full,attention_mask=region(full.size(1),win,dev) if win else None,use_cache=False,logits_to_keep=1).logits[0,-1]
                torch.testing.assert_close(z,ref,atol=1e-4,rtol=1e-4)
        assert z.isfinite().all()
        ids.append(int(z.argmax()))
        if j==0:first=now(dev)
        if ids[-1] in (r['eos'],151643):break
    end=now(dev)
    return dict(ids=ids,gold=row['y'],mb=nb/1e6,first=first-start,prefill=enc-start,
                decode=(end-first)/(len(ids)-1) if len(ids)>1 else None,
                peak=torch.cuda.max_memory_allocated()/1e6 if dev.type=='cuda' else 0)
def evaluate(model,c,ds,mem=None,label='final'):
    out={}
    for key,group in ds['final'].items():
        out[key]=[generate(model,c['recipe'],c['name'],b,mem) for b in group]
        print('eval',c['name'],label,key,sum(x['gold']==x['ids'] for x in out[key]),len(group),flush=True)
    return out
def work(model,c,ds,folder,commit,fixture=None):
    res=dict(contract=c,logs=[],device=torch.cuda.get_device_name() if model.device.type=='cuda' else 'cpu',dtype=str(model.dtype))
    mem=None
    if c['name']=='ordered-copy':
        r=c['recipe']
        mem,opt,_=a.setup(model,r)
        ck=fixture or a.ROOT/r['name']/f"step{r['steps']}.pt"
        assert digest(ck)==c['pilot']
        log,_=h.restore(ck,r,mem,opt)
        assert len(log)==r['steps']
        res['rates']=[g['lr'] for g in opt.param_groups]
        print('start',c['name'],len(log),res['rates'],flush=True)
        res['logs']=train(model,c,ds,folder,commit,mem,opt)
        res['sha']=digest(folder/f"step{c['steps']}.pt")
        del opt
        gc.collect()
    res['out']=evaluate(model,c,ds,mem)
    if mem is not None:
        # Load the original tensors on the original modules to avoid mixing checkpoints.
        assert digest(ck)==c['pilot']
        mem,opt,_=a.setup(model,r)
        h.restore(ck,r,mem,opt)
        del opt
        res['initial']=evaluate(model,c,ds,mem,'historical')
    return res
@app.function(image=image,**dict(m.opts,gpu='A100',max_containers=3,timeout=3600))
def run(c):
    check(c)
    start=time.monotonic()
    s.base.artifacts.reload()
    assert digest('/controls219.json')==c['data']
    ds=json.loads(Path('/controls219.json').read_bytes())
    folder=ROOT/c['name']
    folder.mkdir(parents=True,exist_ok=True)
    f=folder/'result.json'
    if f.exists():
        saved=json.loads(f.read_bytes())
        assert saved['contract']==c
        return saved
    print('validated',c['name'],flush=True)
    model=a.b.load(c['recipe'])
    res=work(model,c,ds,folder,s.base.artifacts.commit)
    res['seconds']=time.monotonic()-start
    f.write_text(json.dumps(res,allow_nan=False))
    s.base.artifacts.commit()
    return res
