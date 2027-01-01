"""Read-only check of state and logit response at the final checkpoints."""
from scripts import modal_mone139 as s
from scripts.modal_mone139 import torch,modal,Path,time,base,json
NAME='taal-mone139-response'
app=modal.App(NAME,include_source=False)

@torch.no_grad()
def measure(model,mem,x,c,bf):
    n=c['segment']
    assert ((x[::2,:-1]!=x[1::2,:-1]).sum(1)==1).all()
    records=[]
    for b in x.split(8):
        with torch.autocast(model.device.type,dtype=torch.bfloat16,enabled=bf):
            states=s.m.encode(model,mem,b[:,:2*n],n)
            z=s.m.segment(model,mem,b[:,2*n:-1],states)[:,0]
        norms=[]
        for layer,(weights,_) in zip(mem,states):
            w=torch.stack(weights,1)
            init=layer.initial
            null=s.F.normalize(s.F.normalize(init,dim=-2),dim=-2)
            norm=init.norm()
            def size(v):return v.flatten(1).norm(dim=1)/norm
            norms.append(torch.stack((size(w[::2]-init),size(w[::2]-null),size(w[::2]-w[1::2])),1))
        g=z[::2]-z[1::2]
        r=torch.stack(norms).median(0).values
        y=b[:,-1].view(-1,2)
        vals=g.gather(1,y)
        for i,q in enumerate(r):
            records.append(dict(total=q[0].item(),write=q[1].item(),difference=q[2].item(),logit=g[i].abs().max().item(),
                signed=(vals[i,0]-vals[i,1]).item(),pred=z[i*2:i*2+2].argmax(1).tolist()))
    return records

@app.function(image=s.image,cpu=3,memory=24576,gpu='A100-40GB',timeout=150,
    volumes=s.volumes,retries=0,max_containers=1,single_use_containers=True)
def collect(spec):
    start=time.monotonic()
    assert base.digest(Path(__file__))==spec['source']
    model,data=s.host(s.config('A'))
    out={}
    for a in 'ABCD':
        c=s.config(a)
        mem,opt=s.setup(model,c)
        if a=='A':
            out['initial']=measure(model,mem,data['common'],c,True)
        path=Path('/artifacts/output')/s.NAME/c['name']/'latest.pt'
        assert base.digest(path)==spec[a]
        ck=torch.load(path,map_location='cuda',weights_only=True)
        assert ck['contract']==c and len(ck['steps'])==512
        mem.load_state_dict(ck['mem'])
        out[a]=measure(model,mem,data['common'],c,True)
        print(a,len(out[a]),round(time.monotonic()-start),flush=True)
        del mem,ck,opt
    return dict(spec=spec,records=out,seconds=time.monotonic()-start)
