"""Word retrieval in disjoint prose. Four readers, frozen checkpoints, no training."""
import json
import time
from pathlib import Path
from scripts import modal_replication249 as prior
from scripts.modal_replication249 import rv, a, torch, s, m, modal, digest
NAME = 'taal-251-prose-transfer'
T = prior.T.parent / '251_prose'
ROOT = prior.ROOT.parent / NAME
app = modal.App(NAME,include_source=False)
image = prior.image.add_local_file(T/'panel.json','/panel251.json')
systems = ('neural','full','copy','lora')

def restore(model,ck,expected):
    assert ck['contract']==expected and len(ck['logs'])==expected['steps']
    mods,_=rv.attach(model,model.device)
    mods.load_state_dict(ck['state'],strict=True)
    mods.eval().requires_grad_(False)
    return rv.Full(model)

@app.function(image=image,**dict(m.opts,gpu='A100-40GB',max_containers=4,timeout=560,retries=0))
def run(c):
    start=time.monotonic()
    label=c['system']
    assert label in systems and c['name']==NAME
    assert digest(__file__)==c['src'] and digest(prior.__file__)==c['previous']
    assert digest('/panel251.json')==c['data']
    ds=json.loads(Path('/panel251.json').read_bytes())
    assert len(ds['panel'])==24
    base=c['base']
    prior.check(base)
    s.base.artifacts.reload()
    dest=ROOT/label
    dest.mkdir(exist_ok=True,parents=True)
    assert not (dest/'results.json').exists()
    model=a.b.load(base['baseline']['contract']['recipe'])
    if label=='lora':
        path=rv.ROOT/'lora-lo'/'lora.pt'
        checks=[(path,digest(path))]
        ck=torch.load(path,map_location='cpu',weights_only=True)
        net=restore(model,ck,c['adapter'])
        assert ck['logs'][-1]==c['final_log']
    else:
        assert base['name']=='panel-'+label
        net,checks=prior.protected(model,base)
    print(label,'verified inputs',[(path.name,sha[:12]) for path,sha in checks],flush=True)
    def report(stage,n,total):
        dt=time.monotonic()-start
        if n in (1,2) or n%12==0:print(label,'completed',n,'of 48 variants',round(dt,2),flush=True)
        if dt>535:raise TimeoutError('251 worker budget')
    out=[]
    for i,row in enumerate(ds['panel']):
        # Same inference helper as 249, with two variants per item.
        r=prior.paired(net,dict(panel=[row],shot=ds['shot']),lambda k,n,total:report(k,2*i+n,total))
        out.extend(r['predictions'])
    for path,sha in checks:assert digest(path)==sha
    result=dict(contract=c,inputs=[sha for _,sha in checks],predictions=out,seconds=time.monotonic()-start,
                peak_mb=torch.cuda.max_memory_allocated()/1e6)
    (dest/'results.json').write_text(json.dumps(result,allow_nan=False))
    s.base.artifacts.commit()
    return result

@app.local_entrypoint()
def launch():
    configs=json.loads((T/'contracts.json').read_bytes())
    assert list(configs)==list(systems) and len(configs)*(560+90)*.00076<2
    assert (T/'tested.sha').read_text().strip()==digest(T/'contracts.json')
    assert all(c['src']==digest(__file__) and c['previous']==digest(prior.__file__) and c['data']==digest(T/'panel.json') for c in configs.values())
    with (T/'launch.intent').open('x') as f:f.write(digest(T/'contracts.json'))
    running={}
    for label,c in configs.items():
        job=run.spawn(c)
        with (T/(label+'.call')).open('x') as f:f.write(job.object_id)
        print('submitted',label,job.object_id,flush=True)
        running[label]=job
    for label,job in running.items():
        result=job.get(timeout=840)
        raw=b''.join(s.base.artifacts.read_file('output/'+NAME+'/'+label+'/results.json'))
        assert json.loads(raw)==result and result['contract']==configs[label]
        assert len(result['predictions'])==24
        with (T/(label+'.json')).open('xb') as f:f.write(raw)
        print('verified',label,digest(T/(label+'.json')),result['seconds'],flush=True)
