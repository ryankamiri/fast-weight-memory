"""Reverse expansion, count competitors and transfer write addresses back to F."""
from scripts import modal_address255 as z
from scripts.modal_address255 import D,ROOT,torch,modal,a,s,m,u,time,json,digest,ask,bind
app=modal.App('taal-255-reverse-and-transfer',include_source=False)
@torch.no_grad()
def evaluate(nets,w,p,arm):
    if arm=='C1':
        return {d:{name:ask(nets['wide'],b,q,t) for name,t,q in [('wide',w,w),('write12',12,w),('read12',w,12),('both12',12,12)]} for d,b in p.items()}
    if arm=='C2':
        return {d:{label:ask(nets[label],b,t,t) for label,t in [('wide',w),('control',12)]} for d,b in p.items()}
    result={}
    for d,b in p.items():
        recipient=nets['parent']
        edits={}
        for label,net in nets.items():
            with bind(net,w if label=='wide' else 12):
                _,cap,_=u.encode(net,b,{})
            def swap(j,l,row,cap=cap):
                return cap[j,l][0],row[1],row[2]
            edits[label]=swap
        h,_,arms=u.encode(recipient,b,edits)
        out={k:u.reads(recipient,v,b) for k,v in dict(native=h,**arms).items()}
        assert out.pop('parent')==out['native']
        result[d]=out
    return result
image=z.image.add_local_file(D/'crowd.json','/crowd255.json')
@app.function(image=image,**dict(m.opts,gpu='A100-40GB',max_containers=3,timeout=1060,retries=0))
def run(c):
    start=time.monotonic()
    assert c['src']==digest(__file__) and digest('/crowd255.json')==c['crowd']
    ds,ck,src,recipe=z.inputs(c['wide']['job'])
    arm=c['arm']
    p=ROOT/c['name'];p.mkdir(parents=True,exist_ok=False)
    nets={}
    hashes={src:c['wide']['job']['pilot'],ck:z.origin(c['wide']['job'])['sha']}
    for label in ['wide','control','parent'][:int(arm[1])]:
        if label=='parent':
            con=dict(c['wide']['job'],fresh=False)
            path=src
        else:
            job=c[label]['job']
            path=ROOT/job['name']/'resume.pt'
            hashes[path]=c[label]['sha']
            con=dict(fresh=False,parent=job,pilot=hashes[path])
        nets[label]=u.prior.rv.Neural(a.b.load(recipe),con,ck,path)
    assert len(set(id(net.model) for net in nets.values()))==len(nets)
    rows=u.load('/crowd255.json') if arm=='C2' else ds['C']
    out=[]
    for i,b in enumerate(rows):
        out.append(evaluate(nets,z.widths[c['wide']['job']['arm']],b,arm))
        print(arm,i,round(time.monotonic()-start,1),flush=True)
    assert all(digest(f)==h for f,h in hashes.items())
    return z.save(p,dict(contract=c,out=out),start)
@app.local_entrypoint()
def main():
    assert digest(__file__)==(D/'C.tested').read_text() and (D/'phaseB.md').exists()
    sec=0
    for phase in 'AB':
        arms=[]
        for job in u.load(D/(phase+'.intent')):
            f=D/(job['name']+'.json')
            obj=u.load(f)
            assert obj['contract']==job and digest(f) in (D/(phase+'.log')).read_text()
            sec+=100+obj['seconds']
            arms.append(obj)
    assert (sec+3*1160)*.00076<12
    def rank(i):
        v=arms[i]['checks']['864']
        assert len(v)==96
        return sum(x[0]==x[1] for x in v[16:]),sum(x[0]==x[1] for x in v[:16]),-i
    top=max([1,2,3],key=rank)
    print('selected',top+1,[rank(i) for i in range(4)],flush=True)
    def child(i):return dict(job=arms[i]['contract'],sha=arms[i]['sha'])
    jobs=[dict(arm=k,name=k+'-'+name,wide=child(top),control=child(0),src=digest(__file__),crowd=digest(D/'crowd.json')) for k,name in zip(['C1','C2','C3'],['reverse-expansion','competing-facts','address-transplant'])]
    z.launch(run,jobs,'C')
