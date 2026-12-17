"""Review follow-up. Second pass with shifted write boundaries. Same worker as 1217c with another input file."""
from scripts import modal_review1217 as rv
from scripts.modal_review1217 import modal,m,torch,json,time,Path,digest,s,origin,prev
NAME='review-1217d'
app=modal.App(NAME,include_source=False)
image=rv.image.add_local_file(rv.T/'cases3.json','/review2.json')
class Kept(rv.Neural):
    """Every layer outside `keep` is put back to its learned initial state before any question."""
    keep=None
    def prefill(self,ctx,*a,**k):
        st=super().prefill(ctx,*a,**k)
        if self.keep is None:return st
        out=[]
        for i,w in enumerate(st):
            out.append(w if i in self.keep else tuple(x.expand_as(y).clone() for x,y in zip(self.init(self.mem[i]),w)))
        return out
def work(c,model,ds,paths):
    sys=Kept(model,c['contract'],paths['ck'],paths['pilot']); out={}
    for tag,keep in c['keeps'].items():
        sys.keep=None if keep is None else set(keep)
        out[tag]=rv.sweep(sys,ds,c['panels'],c.get('limit'),every=48); print('kept',tag,flush=True)
    return dict(answers=out,attr={p:rv.attribution(sys,ds[p.split('/')[0]][p.split('/')[1]],8) for p in c.get('attrpanels',[])})
@app.function(image=image,**dict(m.opts,gpu='A100-40GB',max_containers=2,timeout=5400))
def run(c):
    start=time.monotonic(); s.base.artifacts.reload()
    assert c['source']==digest(__file__) and c['data2']==digest('/review2.json')
    ds=json.loads(Path('/review.json').read_bytes()); ds.update(json.loads(Path('/review2.json').read_bytes()))
    con=c['contract']; par=con['parent']; src=rv.ROOT.parent/par['app']/par['name']; ref=origin(con)
    model=rv.a.b.load(ref['origin']['origin']['recipe'])
    out=work(c,model,ds,dict(ck=prev.ROOT/ref['origin']['name']/'step576.pt',pilot=src/'resume.pt'))
    folder=rv.ROOT/c['name']; folder.mkdir(parents=True,exist_ok=True)
    res=dict(contract={k:v for k,v in c.items() if k!='contract'},seconds=time.monotonic()-start,gpu=torch.cuda.get_device_name(),peak=torch.cuda.max_memory_allocated()/1e6,**out)
    (folder/'result.json').write_text(json.dumps(res)); s.base.artifacts.commit(); return res
