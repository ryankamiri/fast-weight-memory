"""Paired 2 x 2 inner write objective and fast MLP study."""
from contextlib import ExitStack
from unittest.mock import patch
from scripts import modal_icml170 as base
from jaxtyping import Float, Int
from scripts.modal_icml170 import Path, digest, modal, m, torch, time, s, json, F

NAME = 'taal-171-write-factorial'
ROOT = base.ROOT.parent / NAME
app = modal.App(NAME, include_source=False)

def check(c):
    assert c['source'] == digest(__file__) and c['base'] == digest(base.__file__)
    base.check(dict(c, source=c['base']))
    assert c['arm'] == c['path'] == 'hybrid' and c['width'] == 128
    assert c['loss'] in ('mse','dot') and c['mlp'] in ('silu','swiglu')
    assert c['steps'] == 192 and c['app'] == NAME

# SiLU uses W1, W2. SwiGLU adds a parallel input projection.
# Initial weights broadcast across passages, then writes create a batch axis.
InWeight = Float[torch.Tensor, "*batch H d_m d_f"]
OutWeight = Float[torch.Tensor, "*batch H d_f d_m"]
Weights = tuple[InWeight, OutWeight] | tuple[InWeight, InWeight, OutWeight]


def read(q: Float[torch.Tensor, "B H S d_m"], weights: Weights) -> Float[torch.Tensor, "B H S d_m"]:
    h: Float[torch.Tensor, "B H S d_f"] = F.silu(q @ weights[0])
    if len(weights) == 3:
        h = h * (q @ weights[1])
    return h @ weights[-1]

def update(
    weights: Weights,
    momentum: Weights | tuple[float, ...],
    k: Float[torch.Tensor, "B H C d_m"],
    v: Float[torch.Tensor, "B H C d_m"],
    eta: Float[torch.Tensor, "B H C 1"],
    beta: Float[torch.Tensor, "B H 1 1"],
    loss,
) -> tuple[Weights, Weights]:
    # Negative gradient for -dot or half squared error (d/2 times MSE).
    a: Float[torch.Tensor, "*batch H d_m d_f"]
    c: Float[torch.Tensor, "*batch H d_f d_m"]
    a, c = weights[0], weights[-1]
    u: Float[torch.Tensor, "B H C d_f"] = k @ a
    sig: Float[torch.Tensor, "B H C d_f"] = u.sigmoid()
    h: Float[torch.Tensor, "B H C d_f"] = u * sig
    gated = len(weights) == 3
    g: Float[torch.Tensor, "B H C d_f"] | float = k @ weights[1] if gated else 1.
    f: Float[torch.Tensor, "B H C d_f"] = h * g
    y: Float[torch.Tensor, "B H C d_m"] = (v - f @ c if loss == 'mse' else v) * eta / k.size(-2)
    dh: Float[torch.Tensor, "B H C d_f"] = y @ c.transpose(-1,-2)
    kt: Float[torch.Tensor, "B H d_m C"] = k.transpose(-1,-2)
    changes: list[Float[torch.Tensor, "B H d_in d_out"]] = [kt @ (dh * g * sig * (1 + u * (1 - sig)))]
    if gated:
        changes.append(kt @ (dh * h))
    changes.append(f.transpose(-1,-2) @ y)
    velocity: Weights = tuple(beta * prev + delta for prev,delta in zip(momentum,changes))
    return tuple(F.normalize(t + dv,dim=-2) for t,dv in zip(weights,velocity)), velocity

def work(model,c,rows,panels,tok,p,commit):
    original = base.setup
    calls = [0]
    def setup(model,c):
        mem,opt,ct = original(model,c)
        for layer in mem:
            if c['mlp'] == 'silu':
                old: Float[torch.Tensor, "3 H d_m d_m"] = layer.initial
                layer.initial: Float[torch.Tensor, "2 H d_m d_m"] = torch.nn.Parameter(
                    old.detach()[[0, 2]].clone()
                )
                for group in opt.param_groups:
                    group['params'] = [layer.initial if t is old else t for t in group['params']]
        return mem,opt,ct
    def step(*args):
        calls[0] += 1
        assert len(args[0]) == (2 if c['mlp']=='silu' else 3)
        return update(*args,c['loss'])
    with ExitStack() as stack:
        stack.enter_context(patch.object(s.bank.m,'read',read))
        stack.enter_context(patch.object(s.bank.m,'step',step))
        stack.enter_context(patch.object(base,'setup',setup))
        mem,ct,logs,checks = base.fit(model,c,rows,p,commit)
        assert calls[0] > 0
        profile = dict(trained=sum(t.numel() for t in mem.parameters() if t.requires_grad),train_calls=calls[0])
        out = {}
        with torch.no_grad():
            for key,examples in panels.items():
                scores = []
                for r in examples:
                    x: Int[torch.Tensor, "1 T"]
                    q: Int[torch.Tensor, "1 S_query"]
                    x,q = [base.h.tensor(model,[r[f]]) for f in ('ctx','q')]
                    mat,banks,cache = base.encode(model,mem,ct,c,x,q)
                    profile['retained'] = list(map(base.bytesof,(mat,banks,cache)))
                    z = base.predict(model,mem,ct,c,r,tok,(mat,banks,cache))
                    if key.startswith('niah_multikey_2'):
                        z['no_neural'] = base.predict(model,mem,ct,c,r,tok,(mat,None,cache))
                        z['no_copy'] = base.predict(model,mem,ct,c,r,tok,(None,banks,cache))
                    scores.append(z)
                out[key] = scores
                print(c['name'],key,len(scores),sum(z['hit'] for z in scores),flush=True)
    return dict(contract=c,logs=logs,checks=checks,answers=out,profile=profile)
@app.function(image=base.image,**dict(m.opts,max_containers=4,timeout=1800))
def run(c):
    check(c)
    start=time.monotonic()
    assert digest('/data170.json')==c['data'] and digest('/inputs159.json')==c['training']
    ds=json.loads(Path('/data170.json').read_text())
    raw=json.loads(Path('/inputs159.json').read_text())
    rows=base.training(c,ds,raw) if c['steps'] else []
    panels={k:ds[k] for k in c['panels']}
    tok=s.old.Tokenizer.from_file('/q3tok.json')
    p=ROOT/c['name']
    p.mkdir(parents=True,exist_ok=False)
    o=work(base.load(c),c,rows,panels,tok,p,s.base.artifacts.commit)
    o['seconds']=time.monotonic()-start
    (p/'result.json').write_text(json.dumps(o,allow_nan=False))
    s.base.artifacts.commit()
    return o
