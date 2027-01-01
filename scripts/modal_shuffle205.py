"""State-only replay. Change name placement while controlling values and order."""
from scripts import modal_skills203 as base
from scripts.modal_skills203 import a,par,prev,torch,json,time,digest,Path,modal,s
import random,copy
NAME='taal-205-name-positions'
ROOT=base.ROOT.parent/NAME
app=modal.App(NAME,include_source=False)
def check(c):
    base.check(c['original'])
    assert c['source']==digest(__file__) and c['app']==NAME and c['task']==c['original']['task']=='C5'
    assert c['data']==c['original']['data'] and c['name']=='shuffled-name-positions'
def shuffle(ds):
    rows=ds['C5']['test']
    rng=random.Random(205)
    panels=[[],[],[]]
    for b in rows:
        order=list(range(8))
        while any(j in [i,7-i] for i,j in enumerate(order)):rng.shuffle(order)
        for group,(keys,values) in enumerate([(order,order),(order,range(8)),(range(8),order)]):
            obj=copy.deepcopy(b)
            for i,t in enumerate(obj['rows']):
                original=b['rows']
                source=original[keys[i]]
                value=original[values[i]]
                p=t['pos']
                obj['ctx'][p-2]=b['ctx'][source['pos']-2]
                obj['ctx'][p]=value['y'][0]
                t.update(key=source['key'],q=source['q'],y=value['y'])
            panels[group].append(obj)
    ds['C5']['test']=rows+sum(panels,[])
    return ds
def work(model,c,ds,ck,pilot,p,commit):
    src=base.ROOT/c['original']['name']/'resume.pt'
    assert digest(src)==c['resume']
    obj=torch.load(src,map_location='cpu',weights_only=True)
    assert obj['contract']==c['original'] and len(obj['logs'])==c['steps']
    obj['contract']=c
    torch.save(obj,p/'resume.pt')
    return base.work(model,c,shuffle(ds),ck,pilot,p,commit)
@app.function(image=base.image,**dict(base.m.opts,max_containers=6,timeout=1600))
def run(c):
    check(c)
    start=time.monotonic()
    s.base.artifacts.reload()
    assert digest('/skills203.json')==c['data']
    ds=json.loads(Path('/skills203.json').read_bytes())
    ref=c['parent']['parent']['parent']['ref']
    p=ROOT/c['name']
    p.mkdir(parents=True,exist_ok=True)
    obj=work(a.b.load(ref['origin']['origin']['recipe']),c,ds,prev.ROOT/ref['origin']['name']/'step576.pt',par.ROOT/'order-reversal'/'step1856.pt',p,s.base.artifacts.commit)
    obj['seconds']=time.monotonic()-start
    (p/'result.json').write_text(json.dumps(obj,allow_nan=False))
    s.base.artifacts.commit()
    return obj
