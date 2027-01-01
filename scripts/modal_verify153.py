"""Fixed transfer panel, conditionally weighted copy controls."""
from pathlib import Path
import json,modal,time,torch
from scripts import modal_timescale152 as g
from scripts.modal_timescale152 import u,s
from scripts import modal_fresh150 as f
DIR=g.DIR.parent/'153_verify'
NAME='taal-153-verify'
app=modal.App(NAME,include_source=False)
image=g.image.add_local_file(f.DIR/'fresh.json','/fresh.json')
arms=['adaptive','slow','reverse','copy','full','last128']
hashes={'adaptive':'463d06a540c2824d721cb59287e3caa1c6aa4cbe1582afec82132d55e983e84b',
        'slow':'d7540852a03a04fc9bd1d952c5dbb967787adedcc4f7deb116435ff14111351a'}
def config(name):
    assert name in arms
    parent='slow' if name=='slow' else 'adaptive'
    return dict(name=name,source=s.base.digest(__file__),parent=parent,sha=hashes[parent],
                panels=u.sha,fresh=f.config('full')['data'])
@torch.no_grad()
def evaluate(model,mem,recipe,c,tok,data,mode):
    results={}
    ids=lambda x:torch.tensor([x],device=model.device)
    for task,rows in data.items():
        out=[]
        for row in rows:
            x,q=row['ctx'],row['q']
            st=gate=None
            if mem is None:
                if mode=='last128':x=x[-(128-len(q)):]
                branch='full'
            else:
                branch='copy' if mode=='copy' else 'native'
                if mode=='copy':
                    t=ids(x)
                    recent=g.b.offsets(model,mem[0].copy_path,t,c)
                    stable=g.b.offsets(model,mem[0].copy_path,t,dict(decay=1.))
                    h=model.model.embed_tokens(ids(q))
                    gate=mem[0].gate_time(g.F.rms_norm(h,(h.shape[-1],),eps=1e-6).mean(1)).sigmoid()
                    st=gate.item()*recent+(1-gate.item())*stable,None
                else:st,gate=g.state(model,mem,recipe,c,ids(x),ids(q))
            gen,stop=u.generate(model,mem,recipe,x,q,branch,st)
            a=s.prior.grade(tok,task,row,gen)
            a.update(stop=stop,gate=gate.item() if gate is not None else None)
            out.append(a)
        results[task]=out
        print(mode,task,len(out),sum(x['hit'] for x in out),sum(x['exact'] for x in out),flush=True)
    return results

@app.function(image=image,cpu=3,memory=24576,gpu='A100-40GB',timeout=1350,volumes=s.old.core.volumes,retries=0,max_containers=6,single_use_containers=True)
def train(c):
    start=time.monotonic()
    mode=c['name']
    assert c==config(mode) and s.base.digest('/panels148.json')==u.sha and s.base.digest('/fresh.json')==c['fresh']
    model=u.load_model()
    mem=recipe=cfg=None
    if mode not in ('full','last128'):
        path=Path('/artifacts/output')/g.NAME/c['parent']/'latest.pt'
        assert s.base.digest(path)==c['sha']
        t=torch.load(path,map_location='cpu',weights_only=True)
        cfg=t['contract']
        assert cfg==g.config(c['parent'])
        recipe=u.w.config('one-paired')
        mem,opt=s.setup(model,dict(recipe,route=True,banks=True))
        for r in mem:r.cfg=recipe.copy()
        g.add(model,mem,opt,cfg)
        mem.load_state_dict(t['mem'])
        if mode=='reverse':mem[0].gate_time.weight.data.neg_()
    panels=json.loads(Path('/panels148.json').read_text())
    data={k:panels[k][16:32] for k in u.ruler+u.babi+['qa1-2k']}
    if mode in ('adaptive','slow','copy'):
        for k,v in json.loads(Path('/fresh.json').read_text()).items():
            if k.endswith('4k'):data[k]=v
    answers=evaluate(model,mem,recipe,cfg,s.old.Tokenizer.from_file('/q3tok.json'),data,mode)
    obj=dict(contract=c,answers=answers,seconds=time.monotonic()-start)
    p=Path('/artifacts/output')/NAME/mode
    p.mkdir(parents=True,exist_ok=True)
    (p/'result.json').write_text(json.dumps(obj,allow_nan=False))
    s.base.artifacts.commit()
    return obj
