"""One-time check on unused numeric examples after inspection of development contrasts."""
from scripts import modal_paths166 as p, modal_arch166 as a
from scripts.modal_paths166 import DIR,w,s,h,m,u,digest,time,torch,modal,Path,json
NAME='taal-166-reserve'
ROOT=w.ROOT.parent/NAME
app=modal.App(NAME,include_source=False)
image=h.image.add_local_file(DIR/'reserve-data.json','/reserve166.json')

def check(c):
    assert c['source']==digest(__file__) and c['app']==NAME
    p.check(c['hybrid'])
    a.check(c['control'])
    seed=c['hybrid']['training']['runseed']
    assert seed in (15901,15902,15903) and c['name']=='reserve-'+str(seed)
    for key in ('control','train-copy','train-neural'):
        assert c[key]['training']['order']==c['hybrid']['training']['order']

def restore(model,c,tok,small=False):
    bundle={k:p.parent(model,c[k],tok,small) for k in ('hybrid','train-copy','train-neural')}
    cc=c['control']
    mem,opt,cfg=a.setup(model,cc)
    if not small:
        cp=a.ROOT/cc['name']/'step384.pt'
        assert digest(cp)==c['stopsha']
        logs,_=h.restore(cp,cc,mem,opt)
        assert len(logs)==384
        for k,r,z in c['canary']:assert a.predict(model,mem,cfg,cc,r,tok,k)==z
    bundle['control']=mem,cfg
    return bundle

@torch.no_grad()
def evaluate(model,bundle,c,data,tok):
    result={}
    for k,rows in data.items():
        result[k]=[]
        for r in rows:
            mem,cfg=bundle['hybrid']
            st=p.states(model,mem,cfg,c['hybrid']['training'],r)
            outs={mode:p.evaluate(model,mem,cfg,st,r,k,tok,mode) for mode in ['native','copy','banks']}
            for mode in ['train-copy','train-neural']:
                mem,cfg=bundle[mode]
                partial=p.states(model,mem,cfg,c[mode]['training'],r)
                outs[mode]=p.evaluate(model,mem,cfg,partial,r,k,tok)
            outs['stop']=a.predict(model,*bundle['control'],c['control'],r,tok,k)
            if c['control']['training']['runseed']==15901:
                outs['full']=p.evaluate(model,None,None,None,r,k,tok,'full')
            result[k].append(outs)
        print(c['name'],k,len(rows),flush=True)
    return result

@app.function(image=image,**dict(m.opts,timeout=1230,max_containers=3))
def run(c):
    start=time.monotonic()
    check(c)
    src=Path('/reserve166.json')
    assert digest(src)==c['data']
    data=json.loads(src.read_text())
    tok=s.old.Tokenizer.from_file('/q3tok.json')
    model=u.load_model().eval().requires_grad_(False)
    bundle=restore(model,c,tok)
    ans=evaluate(model,bundle,c,data,tok)
    obj=dict(contract=c,answers=ans,seconds=time.monotonic()-start)
    path=ROOT/c['name']
    path.mkdir(parents=True,exist_ok=False)
    (path/'result.json').write_text(json.dumps(obj,allow_nan=False))
    s.base.artifacts.commit()
    return obj
