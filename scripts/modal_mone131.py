"""Matched continuations of 130 single-fact state, or independent replication."""
from scripts import modal_mone130 as prev
from scripts.modal_mone130 import base,source,setup,score,update,volumes
import time,torch,json,numpy as np,modal
from pathlib import Path
DIR=prev.DIR.parent/'131_mone_transfer'
NAME='taal-mone131-transfer'
app=modal.App(NAME,include_source=False)
image=source.add_local_file(DIR/'panels.npz','/p131.npz')
LIMIT=1230
ARMS=dict(M='direct',N='lower',O='replay',P='both-keys',Q='narrow',R='replicate',S='matched-fresh')
def config(a):
    c=prev.config('L',617 if a=='R' else 717)
    c.update(name=a+'-'+ARMS[a],arm=a,warmup=25,updates=512 if a=='R' else 768,
        data='01291ce210334dbbef9ffabafa6947a5f55629442da109c242b4c613aa3c0b74',
        parent=None if a in 'RS' else '3310ff4b442873a52080a910025665956e00819a9da0775f6c0dde8738d8af8c',
        single=a=='R',lr=.001 if a in 'MRS' else .0003)
    c['sources'].append(base.digest(Path(__file__)))
    return c
def batch(a,i,data):
    k='train'
    if a=='R':k='single_train'
    if a=='Q':k='small_train'
    if a=='O' and i%4==0:k='single_train' if i%8 else 'btrain'
    if a=='P' and i<=192:k='single_train' if i%2 else 'btrain'
    t=data[k]
    ix=(i-1)*8%len(t)
    return t[ix:ix+8]

def fit(model,data,c,out,commit,start,parent=None,pause=None):
    mem,opt=setup(model,c)
    out.mkdir(parents=True,exist_ok=True)
    path=out/'latest.pt'
    def restore():
        ck=torch.load(path,map_location=model.device,weights_only=True)
        assert ck['contract']==c
        mem.load_state_dict(ck['mem'])
        opt.load_state_dict(ck['opt'])
        torch.set_rng_state(ck['rng'].cpu())
        if model.device.type=='cuda':torch.cuda.set_rng_state(ck['gpu'].cpu())
        assert opt.state and all(s['step'].item()==len(ck['steps'])+ck['prior'] for s in opt.state.values())
        return ck['steps'],ck['probes'],ck['prior']
    prior=0
    if path.exists():steps,probes,prior=restore()
    else:
        if c['parent']:
            assert base.digest(parent)==c['parent']
            ck=torch.load(parent,map_location=model.device,weights_only=True)
            assert ck['contract']['arm']=='L' and len(ck['steps'])==ck['contract']['updates']
            mem.load_state_dict(ck['mem'])
            opt.load_state_dict(ck['opt'])
            prior=len(ck['steps'])
            assert all(s['step'].item()==prior for s in opt.state.values())
            torch.set_rng_state(ck['rng'].cpu())
            if model.device.type=='cuda':torch.cuda.set_rng_state(ck['gpu'].cpu())
            for g,lr in zip(opt.param_groups,[c['lr'],c['lr_proj']]):g['peak']=lr
            del ck
        steps=[]
        probes=[dict(step=0,**{k:score(model,mem,data[k],c) for k in ('held','fresh','freshB')})]
    for i in range(len(steps)+1,c['updates']+1):
        row=update(model,mem,opt,batch(c['arm'],i,data),i,c)
        row['elapsed']=time.monotonic()-start
        steps.append(row)
        if i in (1,25) or i%96==0:
            probe=score(model,mem,data['held'][:16],c)
            probes.append(dict(step=i,held=probe,fresh=score(model,mem,data['fresh'][:16],c)))
            print(c['name'],i,row['nll'],row['change'],probe['hits'],probe['both'],round(row['elapsed']),flush=True)
        stop=i==pause or row['elapsed']>LIMIT-105
        if i%256==0 or i==c['updates'] or stop:
            tmp=out/'next.pt'
            torch.save(dict(contract=c,steps=steps,probes=probes,prior=prior,mem=mem.state_dict(),opt=opt.state_dict(),rng=torch.get_rng_state(),
                gpu=torch.cuda.get_rng_state() if model.device.type=="cuda" else None),tmp)
            tmp.replace(path)
            (out/'updates.json').write_text(json.dumps(steps,allow_nan=False))
            commit()
            if stop and i==pause:return
            if stop:break
    before=score(model,mem,data['held'][:4],c)
    assert restore()[0]==steps and score(model,mem,data['held'][:4],c)==before
    scores={k:score(model,mem,data[k],c) for k in ('held','layout','exposed','fresh','freshB','small_held')}
    scores['off']=score(model,mem,data['held'],c,True)
    scores['no_write_A']=score(model,mem,data['fresh'],c,True)
    obj=dict(contract=c,steps=steps,probes=probes,sha=base.digest(path),scores=scores,seconds=time.monotonic()-start)
    (out/'result.json').write_text(json.dumps(obj,allow_nan=False))
    commit()
    return obj
def host(c):
    assert base.digest('/p131.npz')==c['data']
    weights=Path('/weights/mone128/model.safetensors')
    assert base.digest(weights)==base.contract('random')['model']
    folder=Path('/tmp/qwen129')
    folder.mkdir(exist_ok=True)
    (folder/'model.safetensors').symlink_to(weights)
    (folder/'config.json').write_text(base.CONFIG)
    model=base.Qwen2ForCausalLM.from_pretrained(folder,dtype=torch.bfloat16,attn_implementation='sdpa').cuda()
    data={k:torch.tensor(v,dtype=torch.long,device='cuda') for k,v in np.load('/p131.npz').items()}
    return model,data


@app.function(image=image,cpu=3,memory=24576,gpu='A100-40GB',timeout=LIMIT,
    volumes=volumes,retries=0,max_containers=8,single_use_containers=True)
def train(c):
    start=time.monotonic()
    assert c==config(c['arm'])
    model,data=host(c)
    return fit(model,data,c,Path('/artifacts/output')/NAME/c['name'],base.artifacts.commit,start,Path('/artifacts/output/taal-mone130-read/L-single-delta-717/latest.pt'))
