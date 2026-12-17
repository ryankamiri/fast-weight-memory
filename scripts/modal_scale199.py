"""Broader mixed training with paired layout control, exact direct-first and combined generation."""
from scripts import modal_confirm198 as diag
from scripts.modal_confirm198 import curr,first,prev,a,s,h,m,torch,json,time,digest,Path,modal,F,Adapter,forward
from scripts.modal_identity196 import train
NAME='taal-199-scale-position'
ROOT=a.ROOT.parent/NAME
T=diag.T.parent/'199_scale'
app=modal.App(NAME,include_source=False)
image=first.image.add_local_file(T/'data.json','/data199.json')
def check(c):
    curr.check(c['parent'])
    assert c['parent']['arm']=='mixed' and c['parent']['arch']=='address'
    assert c['arm'] in ('fixed','varied') and c['name']=='broader-'+c['arm']
    assert c['source']==digest(__file__) and c['app']==NAME and len(c['pilot'])==64
    assert c['steps']==384 and c['interval']==128

@torch.no_grad()
def score(model,mem,r,adapter,head,tests):
    vocab=mem[0].copy_path.vocab
    results={}
    for k,rows in tests.items():
        out=[]
        for i in range(0,len(rows),4):
            rep,base,y=forward(model,mem,r,adapter,rows[i:i+4],True)
            aux=32*(F.normalize(F.linear(rep,head),dim=-1)@vocab.T)
            z=base+aux
            gold=y[:,0,None]
            pred=z[:,0].argmax(-1)
            direct=aux[:,0].argmax(-1)
            raw=z[:,0]
            rank=1+(raw>raw.gather(1,gold)).sum(-1)
            eos=z[:,1].argmax(-1)
            # Second prediction counts only on a successful first word.
            out.extend(torch.stack([pred,torch.where(pred==y[:,0],eos,-1),rank,direct,torch.where(direct==y[:,0],eos,-1),base[:,0].argmax(-1)],1).tolist())
        results[k]=out
        print('scored',k,len(out),flush=True)
    return results

def work(model,c,ds,ck,pilot,p,commit):
    ref=c['parent']['ref']
    mem,r=first.setup(model,ref,ck)
    assert digest(pilot)==c['pilot']
    state=torch.load(pilot,map_location='cpu',weights_only=True)
    assert state['contract']==c['parent']
    adapter=Adapter(mem[0].copy_path.vocab,mem[0].w,'address')
    adapter.load_state_dict(state['adapter'])
    head=torch.nn.Parameter(state['head'].to(model.device).clone())
    assert torch.equal(state['head'],state['stop'])
    opt=torch.optim.AdamW([head])
    opt.add_param_group(dict(params=list(adapter.parameters())))
    opt.load_state_dict(state['opt'])
    offset=int(opt.state[head]['step'])
    assert opt.state[head]['exp_avg'].norm()>0
    print('restored',c['arm'],offset,flush=True)
    tests=ds['tests']
    core={k:tests[k] for k in ['original','dev','held','solo','mixed']}
    milestones={}
    if c['arm']=='fixed':milestones['0']=score(model,mem,r,adapter,head,core)
    stream=ds['streams'][c['arm']]
    assert len(stream)==c['steps']
    logs=[]
    saves={}
    for end in [c['interval'],c['steps']]:
        logs+=train(model,mem,r,adapter,head,opt,stream[len(logs):end],c['parent']['objective'])
        assert len(logs)==end and int(opt.state[head]['step'])==offset+end
        assert not torch.equal(state['head'],head.detach().cpu())
        dest=p/('step'+str(offset+end)+'.pt')
        torch.save(dict(contract=c,adapter=adapter.state_dict(),head=head.detach(),stop=head.detach(),opt=opt.state_dict(),logs=logs),dest)
        copy=torch.load(dest,map_location='cpu',weights_only=True)
        assert torch.equal(copy['head'],head.detach().cpu()) and copy['logs']==logs
        saves[str(end)]=digest(dest)
        commit()
        panels=tests if end==c['steps'] else {k:core[k] for k in ('original','dev')}
        milestones[str(end)]=score(model,mem,r,adapter,head,panels)
    assert digest(ck)==ref['sha'] and digest(pilot)==c['pilot']
    return dict(contract=c,offset=offset,logs=logs,milestones=milestones,saves=saves)

@app.function(image=image,**dict(m.opts,max_containers=2,timeout=1200))
def run(c):
    check(c)
    start=time.monotonic()
    s.base.artifacts.reload()
    assert digest('/data199.json')==c['data']
    ds=json.loads(Path('/data199.json').read_bytes())
    ref=c['parent']['ref']
    p=ROOT/c['name']
    p.mkdir(parents=True,exist_ok=False)
    obj=work(a.b.load(ref['origin']['origin']['recipe']),c,ds,prev.ROOT/ref['origin']['name']/'step576.pt',curr.ROOT/c['parent']['name']/'pilot.pt',p,s.base.artifacts.commit)
    obj['seconds']=time.monotonic()-start
    (p/'result.json').write_text(json.dumps(obj,allow_nan=False))
    s.base.artifacts.commit()
    return obj
