"""Report 120. Native writes remain enabled across the exchange boundary."""
import time
from pathlib import Path
import modal
import torch
from scripts.legacy.qwen_pilots import modal_j_continual as prior
p,prev=prior.p,prior.prev
NAME="taal-workshop-controls-120"
app=modal.App(NAME,include_source=False)

@torch.no_grad()
def cross(model,mem,batch,boundary=216):
    x,y = batch
    # Change a single value. Include both question branches.
    rows=[]
    for i in range(0,len(x),2):
        matches = ((x[i: i+1]!=x[::2]).sum(1)==1).nonzero().flatten()
        for k in matches.tolist():
            j=2*k
            if j<=i:
                continue
            for q in (0,1):
                ids=[i+q,j+q]
                z={}
                for a,b in ((False,False),(True,False),(False,True),(True,True)):
                    for m in mem.values():
                        m.swap_state=a
                        m.exchange_at=boundary
                    z[str(int(a))+str(int(b))]=p.logits(model,mem,x[ids],exchange_at=boundary,swap_cache=b)
                torch.testing.assert_close(z["11"],z["00"].flip(0),atol=1e-3,rtol=1e-3)
                assert torch.equal(z["11"].argmax(1),z["00"].argmax(1).flip(0))
                rows.append(dict(indices=ids,targets=y[ids].tolist(),
                                 pred={k:v.argmax(1).tolist() for k,v in z.items()},
                                 scores={k:v[:,y[ids]].tolist() for k,v in z.items()}))
                if len(rows)==2:
                    print("verified both donor routes",rows[-1],flush=True)
    for m in mem.values():
        m.swap_state=False
        del m.exchange_at
    assert rows
    return rows



def paths(model,mem,batch):
    result={}
    for mode in ['intact','direct','virtual','neither',*mem.keys()]:
        for key,m in mem.items():
            m.kv=mode not in ('direct','neither',key)
            m.additive=mode not in ('virtual','neither',key)
        result[mode]=p.evaluate(model,mem,batch)
        print(mode,result[mode]['both'],flush=True)
    for m in mem.values():
        m.kv=m.additive=True
    return result

@app.function(image=p.image,cpu=2,memory=16384,gpu="A100-40GB",volumes={"/artifacts":p.artifacts},
              timeout=600,retries=0,max_containers=2,single_use_containers=True)
def run(c):
    start=time.monotonic()
    b=p.base
    b.verify_inference_checkpoint(b.PARENT,p.HOST)
    tok=b.Tokenizer.from_file(str(b.PARENT/"tokenizer.json"))
    template=Path("/pilot-template.json")
    assert c in prior.contracts(tok,template,p.source_fingerprint(p.ROOT))
    name=c["name"]
    data=prev.panel(tok,template,c["graph"])
    original=prev.old.panel(tok,template,1)
    parent=dict(prev.old.settings("J",1,717,6),source=prev.SOURCE,data=p.digest(original))
    path=Path("/artifacts")/prev.PARENT
    assert p.file_sha256(path)==prev.SHA
    model=b.load_model(str(b.PARENT),b.diagnostic_config(b.PARENT,128),dtype=torch.float32)
    verified=b.verify_backbone(model,b.PARENT)
    assert verified["verified_equal"]
    model.cuda()
    mem,opt=prev.init(model,prev.contract("A1",818,c["source"],c["data"]),path,parent)
    out=Path("/artifacts/output")/NAME/name
    out.mkdir(parents=True,exist_ok=True)
    panels=p.tensors(data,next(model.parameters()).device)
    if c["checkpoint"]!=prev.SHA:
        endpoint="A1-original-s818/step-1008.pt" if "replay" in name else name.split("-",1)[1]+"/latest.pt"
        path=Path("/artifacts/output")/prev.NAME/endpoint
        assert p.file_sha256(path)==c["checkpoint"]
        ck=torch.load(path,map_location="cpu",weights_only=True)
        mem.load_state_dict(ck["memory"])
        mem.eval()

    assert name.startswith('cross-') and c['checkpoint'] in prior.ENDPOINTS.values()
    state=dict(contract=c,paths=paths(model,mem,panels['held']))
    state['intervention']=cross(model,mem,panels['held'])
    normal=state['paths']['intact']['pred']
    state['batch_disagreements']=sum(row['pred']['00'][j]!=normal[i]
        for row in state['intervention'] for j,i in enumerate(row['indices']))
    assert b.verify_backbone(model,b.PARENT)==verified and p.file_sha256(path)==c["checkpoint"]
    state.update(seconds=time.monotonic()-start,backbone=verified,peak=torch.cuda.max_memory_allocated())
    p.atomic_json(out/"result.json",state)
    p.artifacts.commit()
    return state
