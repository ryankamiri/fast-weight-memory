"""Frozen RULER CoNAM. Follow two independent queries on the same stored state."""
import hashlib
from scripts import modal_first259 as base
from jaxtyping import Float, Int
from scripts.modal_first259 import a, s, m, torch, json, time, digest, Path, modal, origin, prev

NAME = 'conam-262-frozen-conflicting-length'
T = base.T.parent/'262_conflicting_length'
ROOT = base.ROOT.parent/NAME
app = modal.App(NAME, include_source=False)
image = base.image.add_local_file(T/'cases.json','/cases262.json')

def identity(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True).encode()).hexdigest()

def check(c):
    assert c['source']==digest(__file__) and c['app']==NAME and c['bench']=='R'
    assert c['steps']==0 and c['offset']==17408 and not c['fresh']
    assert c['pilot']=='f25f02e3e8252817cadcca4068077cc410a5b9d59c811cc5f7d5a9752aca6394'
    assert c['reader']==digest(base.frozen.__file__) and c['components']==digest(base.__file__)
    assert c['data']==digest('/cases262.json' if Path('/cases262.json').exists() else T/'cases.json')
    assert c['n']==328 and c['questions']==584 and c['cap']==9

def measure(net, banks, row, cap):
    # Free generation has no access to reference tokens or the length of the target.
    pred = net.ask(banks,row['q'],cap)
    y = row['y']
    p = row['p']
    assert y[-1]==net.eos and 0<p<len(y)
    direct: Float[torch.Tensor, "S_logits vocab_size"]
    lm: Float[torch.Tensor, "S_logits vocab_size"]
    content: Float[torch.Tensor, "S_logits"]
    bias: Float[torch.Tensor, "S_logits"]
    direct,lm,content,bias=net.components(banks,row['q'],y[:-1])
    scores: Float[torch.Tensor, "S_logits vocab_size"] = direct+lm
    scores[0]=direct[0]
    scores=base.mask(scores,net.eos)
    margins: Float[torch.Tensor, "S_logits"] = 16*(content+bias)
    assert torch.isfinite(scores).all() and torch.isfinite(margins).all()
    raw: Int[torch.Tensor, "S_logits"] = scores.argmax(-1)
    forced: Int[torch.Tensor, "S_logits"] = torch.where(margins>0,net.eos,raw)
    # Supply exactly the common prefix. Never reveal the extra token for this measurement.
    v: Float[torch.Tensor, "S_prefix+1"]
    b: Float[torch.Tensor, "S_prefix+1"]
    _,_,v,b=net.components(banks,row['q'],y[:p])
    boundary=float(16*(v[-1]+b[-1]))
    assert torch.isfinite(v+b).all()
    return dict(pred=pred,forced=forced.tolist(),raw=raw.tolist(),margin=margins.tolist(),
                boundary=boundary,read=float(v[-1]),bias=float(b[-1]),id=identity(row))

@torch.no_grad()
def work(model,c,ds,ck,pilot):
    net=base.Reader(model,c,ck,pilot)
    assert net.r['path']=='neural' and net.r['inject']=='kv' and not net.r['width']
    assert net.r['chunk']==512 and not any(p.requires_grad for p in model.parameters())
    assert len(ds)==c['n'] and sum(len(b['rows']) for b in ds)==c['questions']
    out=[]
    for i,block in enumerate(ds):
        banks=net.prefill(block['ctx'])
        versions=[v._version for pair in banks for v in pair]
        results=[measure(net,banks,row,c['cap']) for row in block['rows']]
        assert versions==[v._version for pair in banks for v in pair]
        out.append(dict(id=identity(block),rows=results))
        if i==0 or (i+1)%32==0 or i+1==len(ds):
            print('evaluated',c['name'],i+1,'/',len(ds),block['panel'],flush=True)
        del banks
    assert digest(pilot)==c['pilot'] and digest(ck)==origin(c)['sha']
    return dict(contract=c,out=out,sha=c['pilot'],device=str(model.device),
                layers=net.N,dtype=str(next(net.model.parameters()).dtype),chunk=net.r['chunk'])

@app.function(image=image,**dict(m.opts,gpu='A100',max_containers=1,timeout=600,retries=0,scaledown_window=5))
def run(c):
    check(c)
    start=time.monotonic()
    s.base.artifacts.reload()
    path=ROOT/c['name']/'result.json'
    if path.exists():
        assert json.loads(path.read_bytes())['contract']==c
        return digest(path)
    ref,par=origin(c),c['parent']
    print('loading',c['name'],c['offset'],torch.cuda.get_device_name(),flush=True)
    result=work(a.b.load(ref['origin']['origin']['recipe']),c,json.loads(Path('/cases262.json').read_bytes()),
                prev.ROOT/ref['origin']['name']/'step576.pt',ROOT.parent/par['app']/par['name']/'resume.pt')
    result.update(seconds=time.monotonic()-start,gpu=torch.cuda.get_device_name())
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(result,allow_nan=False))
    s.base.artifacts.commit()
    print('verified',c['name'],result['seconds'],digest(path),flush=True)
    return digest(path)

@app.local_entrypoint()
def launch():
    plan=T/'contract.json'
    assert digest(plan)==(T/'contract.tested').read_text().strip()
    c=json.loads(plan.read_bytes())
    check(c)
    receipt=T/'run.call'
    if receipt.exists():
        call=modal.FunctionCall.from_id(receipt.read_text().strip())
    else:
        call=run.spawn(c)
        receipt.write_text(call.object_id)
    print('submitted',c['name'],call.object_id,flush=True)
    sha=call.get(timeout=725)
    volume=modal.Volume.from_name('taal-runs')
    raw=b''.join(volume.read_file('output/'+NAME+'/'+c['name']+'/result.json'))
    dest=T/'result.json'
    assert not dest.exists() or dest.read_bytes()==raw
    assert json.loads(raw)['contract']==c and hashlib.sha256(raw).hexdigest()==sha
    dest.write_bytes(raw)
    (T/'result.sha256').write_text(sha)
    print('downloaded',c['name'],sha,flush=True)
