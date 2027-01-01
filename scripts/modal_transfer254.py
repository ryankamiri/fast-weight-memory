"""Test strength and key substitution with both frozen recipients on the same passages."""
from scripts import modal_matched254 as g
from scripts.modal_matched254 import D,ROOT,torch,modal,a,s,m,u,time,json,digest
app=modal.App('taal-254-cross-checkpoint-patches',include_source=False)
@torch.no_grad()
def exchange(old,new,b):
    states=[]
    captures=[]
    for net in (old,new):
        h,c,_=u.encode(net,b,{})
        states.append(h)
        captures.append(c)
    report={}
    for i,net in enumerate([old,new]):
        donor=captures[1-i]
        def change(fields):
            def edit(j,l,row):
                return tuple(y if k in fields else x for k,x,y in zip('kve',row,donor[j,l]))
            return edit
        _,_,arms=u.encode(net,b,{k:change(k) for k in ['e','k','ke']}|{'self':change('')})
        pred={k:u.reads(net,h,b) for k,h in dict(native=states[i],**arms).items()}
        assert pred.pop('self')==pred['native']
        report[['parent','child'][i]]=pred
    return report
@app.function(image=g.image,**dict(m.opts,gpu='A100-40GB',max_containers=2,timeout=1120,retries=0))
def run(c):
    start=time.monotonic()
    assert c['src']==digest(__file__)
    job=c['job']
    ds,ck,src,recipe=g.inputs(job)
    child=ROOT/job['name']/'resume.pt'
    rv=u.prior.rv
    old=rv.Neural(a.b.load(recipe),dict(job,fresh=False),ck,src)
    new=rv.Neural(a.b.load(recipe),dict(parent=job,pilot=c['sha'],fresh=False),ck,child)
    assert old.model is not new.model
    p=ROOT/c['name']
    p.mkdir(parents=True,exist_ok=False)
    report={}
    for j in range(24):
        for k,panel in ds['final'].items():
            b=panel[j]
            if j<8:
                r=exchange(old,new,b)
            elif j%2==c['split']:
                r={'parent':{'native':u.reads(old,old.prefill(b['ctx']),b)}}
            else:continue
            report.setdefault(k,{})[str(j)]=r
        print(c['name'],'layout',j,time.monotonic()-start,flush=True)
    assert digest(src)==job['pilot'] and digest(child)==c['sha'] and digest(ck)==g.origin(job)['sha']
    return g.save(p,dict(contract=c,out=report),start)
@app.local_entrypoint()
def main():
    assert digest(__file__)==(D/'transfer.tested').read_text()
    jobs=u.load(D/'jobs.json')
    results=[u.load(D/(c['name']+'.json')) for c in jobs]
    assert all(r['contract']==c and len(r['logs'])==864 and digest(D/(c['name']+'.json')) in (D/'launch.log').read_text() for r,c in zip(results,jobs))
    assert (sum(r['seconds']+100 for r in results)+2440)*.00076<8
    def rank(i):
        z=results[i]['checks']['864']
        assert len(z)==96
        return (sum(x[0]==x[1] for x in z[16:]),sum(x[0]==x[1] for x in z[:16]),-i)
    best=max([1,2],key=rank)
    print('selection',best+1,[rank(i) for i in range(3)],flush=True)
    calls=[dict(job=jobs[i],name='transfer-'+jobs[i]['name'],split=j,src=digest(__file__),sha=results[i]['sha']) for j,i in enumerate([0,best])]
    g.launch(run,calls,'transfer')
