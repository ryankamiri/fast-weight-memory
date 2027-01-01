"""Frozen F. Out-of-sample test of a fixed strength pattern, with diagnostic controls."""
from pathlib import Path
import json, time
from scripts import modal_review1217e as e
from jaxtyping import Float
from architectures.taal.qwen import memory_shapes as ms
from scripts.modal_review1217e import w, prior, a, torch, s, m, modal, digest
NAME='taal-252-frozen-write-profile'
T=prior.T.parent/'252_write_profile'
ROOT=prior.ROOT.parent/NAME
app=modal.App(NAME,include_source=False)
image=w.image.add_local_file(T/'panel.json','/panel252.json').add_local_file(T/'profile.json','/profile252.json')
NAMES=['profile-first','profile-second','boundary-screen']
def load(path):return json.loads(Path(path).read_bytes())
def sources():
    return {Path(z).name:digest(z) for z in [__file__,w.__file__,e.__file__,prior.__file__,prior.rv.__file__]}
def all_subsets(capture):
    def choose(fields):
        return lambda j,l,row:tuple(other if f in fields else src for f,other,src in zip('kve',capture[j,l],row,strict=True))
    return {x:choose(x) for x in ['k','v','e','kv','ke','ve','kve']}
def scalar_or_profile(profile: ms.StrengthProfile, ratio, layer_range=None):
    def edit(j, l, row: ms.SpanWrite) -> ms.SpanWrite:
        k: Float[torch.Tensor, "1 H S_value d_m"]
        v: Float[torch.Tensor, "1 H S_value d_m"]
        x: Float[torch.Tensor, "1 H S_value 1"]
        k,v,x=row
        z: Float[torch.Tensor, "1 H S_value 1"] = profile[l,:,:,:x.size(2)] if ratio is None else x*ratio
        if layer_range is not None and l not in layer_range:z=x
        assert x.shape==z.shape
        return k,v,z
    return edit
def trial(net, item, profile: ms.StrengthProfile, gain):
    rows=item['rows']
    def evaluate(bank):return [net.ask(bank,row['q'],cap=9) for row in rows]
    o,p,v=item['variants']
    orig,donor,_=e.run(net,net.prefill,o['ctx'],o['sp'],{})
    p0,own,_=e.run(net,net.prefill,p['ctx'],p['sp'],{})
    avg=scalar_or_profile(profile,None)
    def adjust(j, l, row: ms.SpanWrite) -> ms.SpanWrite:
        k: Float[torch.Tensor, "1 H S_value d_m"]
        v: Float[torch.Tensor, "1 H S_value d_m"]
        x: Float[torch.Tensor, "1 H S_value 1"]
        k,v,x=row
        return k,v,x*scale[j]
    scale=[]
    for j,(_,n) in enumerate(p['sp']):
        total: Float[torch.Tensor, ""] = sum(own[j,l][2].sum() for l in range(net.N))
        scale.append(profile[:,:,:,:n].sum()/total)
    matched=all_subsets(donor)
    def combine(j, l, r: ms.SpanWrite) -> ms.SpanWrite:
        k,v,_=matched['k'](j,l,r)
        return k,v,avg(j,l,r)[2]
    arms=dict(profile=avg,scalar=scalar_or_profile(profile,gain),mass=adjust,
              reverse=lambda j,l,r:(r[0],r[1],avg(j,l,r)[2].flip(2)),
              quarter=scalar_or_profile(profile,None,range(14,21)),
              shifted=scalar_or_profile(profile,None,range(15,22)),
              single=lambda j,l,r:avg(j,l,r) if j==item['i']%4 else r,
              matched=matched['e'],joint=matched['kve'])
    pos,_,states=e.run(net,net.prefill,p['ctx'],p['sp'],arms)
    assert all(torch.equal(x,y) for u,t in zip(pos,p0,strict=True) for x,y in zip(u,t,strict=True))
    out={k:evaluate(bank) for k,bank in dict(original=orig,native=pos,**states).items()}
    del states
    vf,_,states=e.run(net,net.prefill,v['ctx'],v['sp'],dict(**matched,profile=avg,k_profile=combine))
    vfout={k:evaluate(bank) for k,bank in dict(native=vf,**states).items()}
    return dict(i=item['i'],pos=out,vf=vfout,factors=[float(x) for x in scale])
def boundary(net,item):
    b=item['variants'][0]
    assert b['sp'][0][0]%512==0
    row=item['rows'][0]
    exact=e.reader(net)
    real,donor,_=e.run(net,lambda x:prior.prefix_state(net,x,'real',[]),b['ctx'],b['sp'],{})
    native,_,states=e.run(net,net.prefill,b['ctx'],b['sp'],all_subsets(donor))
    return {k:dict(greedy=net.ask(s,row['q'],cap=9),teacher=exact(s,row['q'],row['y'])) for k,s in dict(native=native,real=real,**states).items()}
def screen(net,items,report,record):
    means=[]
    for i,item in enumerate(items):
        strengths=[]
        for b in item['variants']:
            _,cap,_=e.run(net,net.prefill,b['ctx'],b['sp'],{})
            ls=range(14,21) if net.N==28 else range(net.N)
            strengths.append(float(torch.stack([cap[0,l][2][0,:,0,0].mean() for l in ls]).mean()))
        means.append(strengths)
        report('strengths',i+1)
    av: Float[torch.Tensor, "N_variants"] = torch.tensor(means,dtype=torch.float64).mean(0)
    table=dict(means=means,order=av.argsort(descending=True).tolist())
    record(table)
    pred=[]
    for i,item in enumerate(items):
        q=item['rows'][0]['q']
        pred.append([net.ask(net.prefill(b['ctx']),q,cap=9) for b in item['variants']])
        report('questions',i+1)
    return dict(ranking=table,pred=pred)
@app.function(image=image,**dict(m.opts,gpu='A100-40GB',max_containers=3,timeout=770,retries=0))
def run(config):
    begin=time.monotonic()
    part=config['part']
    assert part in NAMES and config['name']==NAME and sources()==config['sources']
    assert digest('/panel252.json')==config['panel'] and digest('/profile252.json')==config['profile']
    ds=load('/panel252.json')
    source=load('/profile252.json')
    base=config['base']
    prior.check(base)
    s.base.artifacts.reload()
    dest=ROOT/part
    dest.mkdir(parents=True,exist_ok=False)
    net,checks=prior.protected(a.b.load(base['baseline']['contract']['recipe']),base)
    assert net.N==28 and net.r['chunk']==512 and net.r['banks']==1
    profile: ms.StrengthProfile = torch.tensor(
        source["strength"], device=net.dev, dtype=torch.float32
    )
    assert profile.shape==(28,1,4,8,1)
    print(part,'verified',[(p.name,h[:12]) for p,h in checks],flush=True)
    def report(message,i):
        elapsed=time.monotonic()-begin
        if i in (1,2) or i%4==0: print(part,message,i,round(elapsed,2),flush=True)
        if elapsed>748:raise TimeoutError('study 252 planning cap')
    def save(order):
        (dest/'ranking.json').write_text(json.dumps(order,allow_nan=False))
        s.base.artifacts.commit()
    out=[]
    with torch.no_grad():
        if part==NAMES[2]:
            for i,item in enumerate(ds['edge']):
                out.append(boundary(net,item))
                report('boundary',i+1)
            payload=dict(edge=out,screen=screen(net,ds['screen'],report,save))
        else:
            off=16*NAMES.index(part)
            for i,item in enumerate(ds['items'][off:off+16]):
                out.append(trial(net,item,profile,source['gain']))
                report('passages',i+1)
            payload=dict(items=out)
    for p,h in checks:assert digest(p)==h
    result=dict(contract=config,checks=[h for p,h in checks],seconds=time.monotonic()-begin,peak_mb=torch.cuda.max_memory_allocated()/1e6,**payload)
    (dest/'results.json').write_text(json.dumps(result,allow_nan=False))
    s.base.artifacts.commit()
    return result
@app.local_entrypoint()
def launch():
    configs=load(T/'contracts.json')
    assert (T/'tested.sha').read_text().strip()==digest(T/'contracts.json')
    assert list(configs)==NAMES and 3*(770+90)*.00076<2.
    for name,c in configs.items():
        assert c['part']==name and c['sources']==sources() and c['panel']==digest(T/'panel.json')
        assert c['profile']==digest(T/'profile.json') and c['plan']==digest(T/'PLAN.md')
    with (T/'launch.intent').open('x') as f:f.write(digest(T/'contracts.json'))
    jobs={}
    for name,c in configs.items():
        jobs[name]=run.spawn(c)
        with (T/(name+'.call')).open('x') as f:f.write(jobs[name].object_id)
        print('submitted',name,jobs[name].object_id,flush=True)
    failed=[]
    for name,j in jobs.items():
        try:
            out=j.get(timeout=1050)
            path='output/'+NAME+'/'+name+'/'
            def read(fname):return b''.join(s.base.artifacts.read_file(path+fname))
            raw=read('results.json')
            assert json.loads(raw)==out and out['contract']==configs[name]
            if name==NAMES[2]:
                assert len(out['edge'])==32 and len(out['screen']['pred'])==16
                ranking=read('ranking.json')
                assert json.loads(ranking)==out['screen']['ranking']
                (T/'ranking.json').write_bytes(ranking)
            else:assert len(out['items'])==16
            with (T/(name+'.json')).open('xb') as f:f.write(raw)
            print('verified',name,digest(T/(name+'.json')),out['seconds'],flush=True)
        except Exception as reason:
            failed.append(name)
            print('failed',name,repr(reason),flush=True)
    assert not failed,failed
