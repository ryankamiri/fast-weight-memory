"""Matched single-bank and paired-query continuations of ordered S."""
from pathlib import Path
import json,random,time
import torch,modal
from scripts import modal_qwen146 as s
DIR=s.DIR.parent/'147_selection'
NAME='taal-147-bank-selection'
app=modal.App(NAME,include_source=False)
image=s.image.add_local_file(DIR/'dual.json','/dual147.json')
parent=Path('/artifacts/output')/s.NAME/'ordered-s-qwen3-replay/latest.pt'
arms=['one-paired','two-paired','reset-paired','two-replay']
def config(arm):
    assert arm in arms
    c=s.config()
    c.update(name=arm,parent='8ce77c90cf2a5a5dfb6197b35624456a072a9005fd841efb2ba0cbb7ca25f5af',
             banks=arm!='one-paired',route=arm!='one-paired',paired=arm!='two-replay',
             version=147,updates=128,steps=128,checkpoints=[64,128],split='paired-reversal-and-unrelated',
             dual='601aa8d995d74bfd52751aeac80ab7b355edc113b0a50153b60fb238e69fa6ea')
    c['sources'].append(s.base.digest(__file__))
    return c

def restore(model,c,t):
    mem,opt=s.setup(model,dict(c,route=True,banks=True))
    mem.load_state_dict(t['mem'])
    opt.load_state_dict(t['opt'])
    for r in mem:r.cfg=c.copy()
    if not c['route']:mem[0].routing.requires_grad_(False)
    if c['name']=='reset-paired':
        torch.manual_seed(147)
        torch.nn.init.normal_(mem[0].routing.weight,std=.002)
        opt.state.pop(mem[0].routing.weight,None)
    return mem,opt

@torch.no_grad()
def router(model,mem,groups):
    if not mem[0].cfg['route']:return {}
    x,q,y,_=s.prior.tensorize(groups[0],model.device)
    qs=torch.cat([s.prior.tensorize(g,model.device)[1] for g in groups]).unique(dim=0)
    emb=model.model.embed_tokens
    read=(s.bank.mix(mem,emb(qs),False)[:,0,:,0]+1)/2
    writes=torch.cat([s.bank.mix(mem,emb(a),True)[:,0,:,0] for a in x.split(128,1)],1)
    return dict(ids=qs.tolist(),read=read.tolist(),write=((1+writes)*.5).tolist())

def batch(data,dual,c,i):
    epoch,j=divmod(i-1,16)
    order=list(range(32))
    random.Random(147+epoch).shuffle(order)
    ix=order[2*j:2*j+2]
    groups=[]
    for t in ix:
        group=dual['train'][t]
        if not c['paired']:
            # Match the answer and question exactly. Restore filler in the other segment.
            size=c['segment']
            blank=data['2']['pool'][0][0]['ctx'][0][size:]
            early=next(p[0]['ctx'][0][:size] for p in data['2']['pool'] if p[0]['ctx'][0][:size]==p[0]['ctx'][1][:size])
            left=(t%2==0)
            group=[dict(q=a['q'],y=a['y'],ctx=[x[:size]+blank if (k==0)==left else early+x[size:] for x in a['ctx']]) for k,a in enumerate(group)]
        groups.append(group)
    if i%2==0:
        rng=random.Random(147000+i)
        groups[i//2%2]=rng.choice(data[str(rng.randrange(2,8))]['pool'])
    return groups

def fit(model,c,t,data,dual,path,commit,start):
    path.mkdir(exist_ok=True,parents=True)
    mem,opt=restore(model,c,t)
    del t
    ck=path/'latest.pt'
    def score(g):return s.evaluate(model,mem,c,g,True)
    def probe():
        d=data['2']['dual']
        return dict(dual=score(d),router=router(model,mem,dual['train']+dual['unseen']))
    steps=[]
    before=probe()
    print(c['name'],'initial',s.hits(before['dual']),flush=True)
    if ck.exists():
        tmp=torch.load(ck,map_location=model.device,weights_only=True)
        assert tmp['contract']==c
        mem.load_state_dict(tmp['mem'])
        opt.load_state_dict(tmp['opt'])
        steps=tmp['steps']
    for i in range(len(steps)+1,c['updates']+1):
        row=s.train_step(model,mem,opt,c,batch(data,dual,c,i),224+i)
        grad=mem[0].routing.weight.grad
        row['router_grad']=None if grad is None else grad.norm().item()
        steps.append(row)
        if i==1 or i%16==0:print(c['name'],i,row['nll'],row['change'],row['router_grad'],flush=True)
        if i in c['checkpoints']:
            tmp=path/'temp.pt'
            torch.save(dict(contract=c,mem=mem.state_dict(),opt=opt.state_dict(),steps=steps),tmp)
            tmp.replace(ck)
            commit()
    out=probe()
    for k,v in dual.items():out[k]=score(v)
    for n in ('2','7'):
        out['single'+n]=score(data[n]['both'])
    out['long']=score(data['7']['dual'])
    if c['route']:
        for mode in ('flip','uniform'):
            mem[0].cfg['ablation']=mode
            out[mode]=score(data['2']['dual'])
        mem[0].cfg.pop('ablation')
    saved=torch.load(ck,map_location=model.device,weights_only=True)
    mem.load_state_dict(saved['mem'])
    opt.load_state_dict(saved['opt'])
    assert score(data['2']['dual'][:1])==out['dual'][:4] and opt.state
    obj=dict(contract=c,before=before,steps=steps,out=out,sha=s.base.digest(ck),seconds=time.monotonic()-start)
    (path/'result.json').write_text(json.dumps(obj,allow_nan=False))
    commit()
    return obj

@app.function(image=image,cpu=3,memory=24576,gpu='A100-40GB',timeout=950,volumes=s.old.core.volumes,retries=0,max_containers=4,single_use_containers=True)
def train(c):
    start=time.monotonic()
    assert c==config(c['name']) and s.base.digest(parent)==c['parent']
    assert s.base.digest('/dual147.json')==c['dual'] and s.base.digest('/address145.json')==s.old.SHA
    for f,h in s.files.items():assert s.base.digest('/q3/'+f)==h
    torch.backends.cuda.matmul.allow_tf32=False
    model=s.Qwen3ForCausalLM.from_pretrained('/q3',dtype=torch.float32,attn_implementation='sdpa').cuda()
    t=torch.load(parent,map_location='cpu',weights_only=True)
    assert len(t['steps'])==224 and t['contract']==s.config()
    return fit(model,c,t,json.loads(Path('/address145.json').read_text()),json.loads(Path('/dual147.json').read_text()),
               Path('/artifacts/output')/NAME/c['name'],s.base.artifacts.commit,start)
