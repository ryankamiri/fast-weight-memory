"""Report 119. Single-parent, matched-budget J pilots."""
import json
import random
import time
from pathlib import Path
import modal
from jaxtyping import Float
import torch
import torch.nn.functional as F
from scripts.legacy.qwen_pilots import modal_j_forks as prev

p, g = prev.p, prev.g
NAME = "taal-j-continual-119"
app = modal.App(NAME, include_source=False)
DIR = p.ROOT / "experiment_results/taal/119_j_continual"
ARMS = ["original-nll", "matched-nll", "matched-consistency", "uniform-replay", "selective-replay"]
ENDPOINTS = {
    "A1-original-s818": "7a43681f4776eecf2bcd43db84cb05a6ce26df61fca600c98ebb341c581de274",
    "A3-rewired-s818": "6e4362b8b284b1b95cadda314b56bc87278df6331ad67b596dc0dffee86b7929",
}
TIMEOUT = 750


def grouped(rows):
    # Each pair occurs with each key assignment and fact order.
    result = []
    for i in range(0, len(rows), 8):
        edge = {}
        for j in range(i, i + 8, 2):
            for k in (j, j + 1):
                edge[rows[k][1], k % 2, (k // 2) % 2] = k
        assert len(edge) == 8
        result.append(edge)
    return result


def matched(rows, seed=818):
    # For each common word, visit every pair of its three partners once.
    edges = grouped(rows)
    values = sorted(set(y for _, y in rows))
    batches = []
    rng = random.Random(seed)
    for _ in range(8):
        block = []
        for v in values:
            neighbors = [e for e in edges if (v, 0, 0) in e]
            assert len(neighbors) == 3
            for i in range(3):
                for q in (0, 1):
                    indices = [e[v, q, order] for order in (0, 1)
                               for e in (neighbors[i], neighbors[i-1])]
                    block.append(indices + [j ^ 1 for j in indices])
        rng.shuffle(block)
        batches.extend(block)
    assert len(batches) == 384 and sorted(sum(batches, [])) == sorted(list(range(96))*32)
    return batches


def update(model, mem, opt, batch, weight):
    x, y = batch
    opt.zero_grad(set_to_none=True)
    assert torch.equal(y[:4:2], y[1:4:2])
    nll = 0.
    js = 0.
    for i in (0, 4):
        z = p.logits(model, mem, x[i:i+4])
        ce = F.cross_entropy(z, y[i:i+4])/2
        loss = ce
        if i == 0:
            a, b = z.log_softmax(-1).reshape(2, 2, -1).unbind(1)
            mix = torch.logaddexp(a, b) - 0.6931471805599453
            js = ((a.exp()*(a-mix) + b.exp()*(b-mix)).sum(-1)/2).mean()
            loss = loss + weight*js
        loss.backward()
        nll += ce.item()
    norm: Float[torch.Tensor, ""] = torch.nn.utils.clip_grad_norm_(
        mem.parameters(), 1.0, error_if_nonfinite=True
    )
    before = [m.a.detach().clone() for m in mem.values()]
    opt.step()
    delta = [(v-m.a).detach().abs().max().item() for v,m in zip(before,mem.values())]
    assert max(delta)>0
    return dict(nll=nll, js=js.item(), grad=norm.item(), delta=delta)


def replay_step(step, scores, selective):
    # Alternate a new pair with an old pair, then withdraw all old examples.
    if step >= 288 or step % 2 == 0:
        return 8 + ((step//2 if step < 288 else step) % 4)
    rng = random.Random(818 + step)
    return rng.choices(range(8), weights=[1+s if selective else 1 for s in scores])[0]


def fit(model, mem, opt, data, panels, c, out, commit, limit=384, origin=816):
    arm = c["name"]
    order = prev.schedule(818)
    batches = matched(data["train"])
    x,y = panels["train"]
    state = dict(contract=c,steps=[],probes=[],errors=[0]*8)
    last = out/"latest.pt"
    if last.exists():
        ck = torch.load(last, weights_only=True, map_location="cpu")
        state = ck["state"]
        assert state["contract"] == c
        mem.load_state_dict(ck["memory"])
        opt.load_state_dict(ck["optimizer"])
        torch.set_rng_state(ck["cpu_rng"])
        if ck["cuda_rng"] is not None:
            torch.cuda.set_rng_state(ck["cuda_rng"])
    for i in range(len(state["steps"]),limit):
        mem.train()
        edge = order[i]
        if "replay" in arm and i >= 192:
            edge = replay_step(i,state["errors"],arm.startswith("selective"))
        if arm.startswith("matched"):
            ids = batches[i]
            metrics = update(model,mem,opt,(x[ids],y[ids]),float(arm.endswith("consistency")))
        else:
            ids = list(range(8*edge,8*edge+8))
            metrics = p.update(model,mem,opt,(x[ids],y[ids]))
        state["steps"].append(dict(metrics,indices=ids))
        n = i+1
        if n in (1,193,limit) or n%48==0:
            assert all(int(v["step"])==origin+n for v in opt.state.values())
            result = prev.measure(model,mem,panels) if n==limit else dict(train=p.evaluate(model,mem.eval(),panels["train"]))
            state["probes"].append(dict(result,step=n))
            tr = result["train"]
            state["errors"] = [sum(a!=b for a,b in zip(tr["pred"][j:j+8],tr["target"][j:j+8])) for j in range(0,64,8)]
            g.save(last,mem,opt,state)
            if n in (192,288,384):
                g.save(out/f"step-{origin+n}.pt",mem,opt,state)
            p.atomic_json(out/"progress.json",state)
            commit()
            print(c["name"],"updated",n,metrics,flush=True)
    return state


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
                    z[str(int(a))+str(int(b))]=p.logits(model,mem,x[ids],boundary,swap_cache=b)
                torch.testing.assert_close(z["11"],z["00"].flip(0),atol=1e-3,rtol=1e-3)
                assert torch.equal(z["11"].argmax(1),z["00"].argmax(1).flip(0))
                rows.append(dict(indices=ids,targets=y[ids].tolist(),
                                 pred={k:v.argmax(1).tolist() for k,v in z.items()},
                                 scores={k:v[:,y[ids]].tolist() for k,v in z.items()}))
                if len(rows)==2:
                    print("verified both donor routes",rows[-1],flush=True)
    for m in mem.values():
        m.swap_state=False
    assert rows
    return rows


@torch.no_grad()
def credit(model,mem,panels,boundary=216,chunks=(32,48,96)):
    result={}
    features={}
    for split in ("train","held"):
        x,y=panels[split]
        obs=[]
        def collect(module,args):
            obs.append(args[0][:,[i+7 for i in chunks]].detach().double())
        hook=next(iter(mem.values())).register_forward_pre_hook(collect)
        records={}
        for pos,mode in [(0,"native")]+[(i,t) for i in chunks for t in ("zero","hold")]:
            for m in mem.values():
                m.write_interventions={pos:mode}
            z=torch.cat([p.logits(model,mem,u,boundary) for u in x.split(8)])
            assert z.isfinite().all()
            if mode=="native":
                hook.remove()
                features[split]=torch.cat(obs)
                assert torch.equal(features[split][::2],features[split][1::2])
            records[f"{pos}-{mode}"]=dict(pred=z.argmax(1).tolist(),nll=F.cross_entropy(z,y,reduction="none").tolist())
            print("credit",split,pos,mode,records[f"{pos}-{mode}"]["nll"][0],flush=True)
        result[split]=dict(target=y.tolist(),records=records)
    # Predict the net NLL advantage averaged over both future questions.
    for m in mem.values():
        m.write_interventions={}
    for j,pos in enumerate(chunks):
        def utility(split):
            r=result[split]["records"]
            return (torch.tensor(r[f"{pos}-hold"]["nll"],dtype=torch.double)-
                    torch.tensor(r["0-native"]["nll"],dtype=torch.double)).view(-1,2).mean(1)
        train,held=utility("train"),utility("held")
        a,b=[F.normalize(features[s][::2,j].cpu(),dim=1) for s in ("train","held")]
        pred=train.mean()+b@a.T@torch.linalg.solve(a@a.T+.01*torch.eye(len(a)),train-train.mean())
        result[str(pos)]=dict(pred=pred.tolist(),actual=held.tolist(),constant=train.mean().item())
    return result


REPLAY_SHA="f54f4349821b7894724bc195285dc7f5e659144f8cdc8167ec77833d4bcde60e"


def contracts(tok,template,source):
    hashes={i:p.digest(prev.panel(tok,template,i)) for i in (1,2)}
    jobs=[]
    for name in ARMS:
        jobs.append(dict(name=name,source=source,data=hashes[1],graph=1,
                         checkpoint=REPLAY_SHA if "replay" in name else prev.SHA))
    for j,(run,sha) in enumerate(ENDPOINTS.items(),1):
        for kind in ("cross","credit"):
            jobs.append(dict(name=kind+"-"+run,source=source,data=hashes[j],graph=j,checkpoint=sha))
    return jobs


@app.function(image=p.image,cpu=2,memory=16384,gpu="A100-40GB",volumes={"/artifacts":p.artifacts},
              timeout=TIMEOUT,retries=0,max_containers=9,single_use_containers=True)
def run(c):
    start=time.monotonic()
    b=p.base
    b.verify_inference_checkpoint(b.PARENT,p.HOST)
    tok=b.Tokenizer.from_file(str(b.PARENT/"tokenizer.json"))
    template=Path("/pilot-template.json")
    assert c in contracts(tok,template,p.source_fingerprint(p.ROOT))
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
        if "replay" in name:
            opt.load_state_dict(ck["optimizer"])
            torch.set_rng_state(ck["cpu_rng"])
            torch.cuda.set_rng_state(ck["cuda_rng"])
            assert len(ck["state"]["steps"])==192
            tr=ck["state"]["probes"][-1]["train"]
            state=dict(contract=c,steps=ck["state"]["steps"],probes=ck["state"]["probes"],
                       errors=[sum(a!=b for a,b in zip(tr["pred"][j:j+8],tr["target"][j:j+8])) for j in range(0,64,8)])
            if not (out/"latest.pt").exists():
                g.save(out/"latest.pt",mem,opt,state)
    if name in ARMS:
        state=fit(model,mem,opt,data,panels,c,out,p.artifacts.commit)
    else:
        normal=p.evaluate(model,mem,panels["held"])
        print(name,"intact",normal["both"],flush=True)
        state=dict(contract=c,normal=normal,frozen=p.evaluate(model,mem,panels["held"],True))
        state["intervention"]=cross(model,mem,panels["held"]) if name.startswith("cross") else credit(model,mem,panels)
    assert b.verify_backbone(model,b.PARENT)==verified and p.file_sha256(path)==c["checkpoint"]
    state.update(seconds=time.monotonic()-start,backbone=verified,peak=torch.cuda.max_memory_allocated())
    p.atomic_json(out/"result.json",state)
    p.artifacts.commit()
    return state
