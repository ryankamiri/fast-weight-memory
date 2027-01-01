"""Controlled two-hop curriculum and native versus chained readout."""
from scripts import modal_paths166 as p
from jaxtyping import Float, Int
from scripts.modal_paths166 import DIR,w,s,h,m,u,digest,time,torch,F,modal,Path,json,lock
NAME='taal-166-ownership'
ROOT=w.ROOT.parent/NAME
app=modal.App(NAME,include_source=False)
image=h.image.add_local_file(DIR/'stories-data.json','/stories166.json')


def check(c):
    assert c['app']==NAME and c['source']==digest(__file__) and c['helper']==digest(p.__file__)
    assert c['variant'] in ('direct','parts','frozen','full')
    assert c['name']=='ownership-'+c['variant'] and c['training']['runseed']==16001
    assert c['steps']==(192 if c['variant'] in ('direct','parts') else 0)


def restore(model,c,tok,small):
    t=c['training']
    mem,opt,cfg=lock.o.setup(model,t,True)
    if not small:
        path=lock.o.ROOT/t['name']/'step320.pt'
        assert digest(path)==c['sha'] and t['source']==digest(lock.o.__file__)
        hist,_=h.restore(path,t,mem,opt)
        assert len(hist)==320
        with torch.no_grad():
            for k,r,z in c['canary']:
                assert p.evaluate(model,mem,cfg,p.states(model,mem,cfg,t,r),r,k,tok)==z
    return mem,opt,cfg


def fit(model,mem,opt,cfg,c,rows,pth,commit):
    logs=[]
    checks={}
    order=torch.randperm(len(rows),generator=torch.Generator().manual_seed(166)).tolist()
    for i,j in enumerate(order[:c['steps']]):
        r=rows[j]
        target=r['target']*3+(r['supervision'] if c['variant']=='parts' else 2)
        q=r['qs'][target]
        for group in opt.param_groups:
            group['lr']=group['peak']*(.12 if i<128 else .06)
        l=w.update(model,mem,opt,cfg,dict(c['training'],family='fresh'),dict(ctx=r['ctx'],**q))
        logs.append(dict(step=i+1,family=j,question=target,kind=q['kind'],lr=opt.param_groups[0]['lr'],**l))
        if i in [0,1] or (i+1)%32==0:print('TRAIN',c['name'],logs[-1],flush=True)
        if i+1 in [c['steps']//2,c['steps']]:
            assert any(l['delta']>0 for l in logs)
            sha=h.save(pth,c,mem,opt,logs,checks.copy())
            commit()
            restored,_=h.restore(pth/f'step{i+1}.pt',c,mem,opt)
            assert restored==logs
            checks[str(i+1)]=sha
    opt.zero_grad(set_to_none=True)
    return logs,checks


@torch.no_grad()
def evaluate(model,mem,cfg,c,rows,tok):
    out=[]
    for group in rows:
        for r in group:
            if mem is not None:
                x: Int[torch.Tensor, "B T"] = h.tensor(model,[r['ctx']])
                cp=mem[0].copy_path
                fast=m.offsets(model,cp,x,c['training'])
                slow=m.offsets(model,cp,x,dict(decay=1.))
                _,banks=w.state(model,mem,cfg,dict(c['training'],path='neural'),x,h.tensor(model,[r['qs'][0]['q']]))
            for q in r['qs']:
                st=None
                if mem is not None:
                    emb: Float[torch.Tensor, "B S D_model"] = model.model.embed_tokens(
                        h.tensor(model, [q["q"]])
                    )
                    g=mem[0].gate_time(F.rms_norm(emb,(emb.shape[-1],),eps=1e-6).mean(1)).sigmoid()[:,:,None,None]
                    st=(fast*g+(1-g)*slow,banks)
                y,stop=m.generate(model,mem,cfg,r['ctx'],q['q'],'full' if mem is None else 'native',st,10)
                out.append(dict(family=r['family'],edit=r['edit'],ix=q['ix'],ids=y,text=tok.decode(y),stop=stop))
        print(c['name'],len(out),flush=True)
    return out


@app.function(image=image,**dict(m.opts,timeout=1730,max_containers=4))
def run(c):
    start=time.monotonic()
    check(c)
    src=Path('/stories166.json')
    assert digest(src)==c['data']
    data=json.loads(src.read_text())
    tok=s.old.Tokenizer.from_file('/q3tok.json')
    model=u.load_model().eval().requires_grad_(False)
    pth=ROOT/c['name']
    pth.mkdir(parents=True,exist_ok=False)
    mem=cfg=None
    logs,checks=[],{}
    if c['variant']!='full':
        mem,opt,cfg=restore(model,c,tok,False)
        print('PARENT OPTIMIZER RESTORED',c['name'],len(opt.state),flush=True)
        if c['steps']:
            logs,checks=fit(model,mem,opt,cfg,c,data['train'],pth,s.base.artifacts.commit)
    ans=evaluate(model,mem,cfg,c,data['test'],tok)
    obj=dict(contract=c,answers=ans,logs=logs,checks=checks,seconds=time.monotonic()-start)
    (pth/'result.json').write_text(json.dumps(obj,allow_nan=False))
    s.base.artifacts.commit()
    return obj
