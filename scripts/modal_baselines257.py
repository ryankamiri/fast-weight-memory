"""Study 257. Matched fresh training with no access to historical checkpoints."""
import json
import time
from dataclasses import replace
from pathlib import Path

import modal
from jaxtyping import Bool, Float, Int
import torch
from torch import nn
from torch.nn import functional as F

from architectures.taal.gated_delta import GatedDeltaAdapter
from architectures.taal.layer import TaalLayer, TaalLayerConfig
from architectures.titans.configuration import NeuralMemoryConfig
from architectures.taal.qwen import mone
from scripts import replicate_fit249 as conam
from scripts import modal_training244 as base
from scripts.modal_stress220 import attach, a, s, h, m, digest

NAME = 'conam-257-matched-retrieval'
ROOT = base.ROOT.parent / NAME
T = base.T.parent / '257_baselines'
app = modal.App(NAME, include_source=False)
image = base.image
for benchmark in ('word', 'story'):
    image = image.add_local_file(T / (benchmark + '.json'), '/' + benchmark + '257.json')
ARMS = ('conam', 'gateddelta', 'mone', 'titans')
RATES = {'low': 1., 'high': 2.}


def read_mone(
    model, mem, ids: Int[torch.Tensor, "B S"], states: list[mone.FastWeights], last
) -> Float[torch.Tensor, "B S_logits vocab_size"]:
    """Teacher-forced version of mone.forward_segment, with shared read-only states."""
    n,t = ids.shape
    x: Float[torch.Tensor, "B S D_model"] = model.model.embed_tokens(ids)
    pos: Int[torch.Tensor, "S"] = torch.arange(t, device=x.device)
    rope: tuple[Float[torch.Tensor, "1 S d_head"], Float[torch.Tensor, "1 S d_head"]] = (
        model.model.rotary_emb(x, pos[None])
    )
    mask: Bool[torch.Tensor, "S 2*S"] = (pos[:,None] >= pos[None,:]).repeat(1,2)
    for block, bank, weights in zip(model.model.layers, mem, states, strict=True):
        att = block.self_attn
        u: Float[torch.Tensor, "B S D_model"] = block.input_layernorm(x)
        def heads(z: Float[torch.Tensor, "B S D_proj"]) -> Float[torch.Tensor, "B h S d_head"]:
            return z.view(n,t,-1,att.head_dim).transpose(1,2)
        raw: Float[torch.Tensor, "B S D_q"] = att.q_proj(u)
        q: Float[torch.Tensor, "B h_q S d_head"]
        k: Float[torch.Tensor, "B h_kv S d_head"]
        q,k = mone.apply_rotary_pos_emb(att.q_norm(heads(raw)), att.k_norm(heads(att.k_proj(u))), *rope)
        v: Float[torch.Tensor, "B h_kv S d_head"] = heads(att.v_proj(u))
        retrieved: Float[torch.Tensor, "B S D_model"] = bank.retrieve(u, raw, weights)
        mk: Float[torch.Tensor, "B h_kv S d_head"] = att.k_norm(heads(att.k_proj(retrieved)))
        _,mk = mone.apply_rotary_pos_emb(mk,mk,*rope)
        mv: Float[torch.Tensor, "B h_kv S d_head"] = heads(att.v_proj(retrieved))
        copies = q.size(1)//k.size(1)
        key: Float[torch.Tensor, "B h_q 2*S d_head"] = torch.cat((k,mk),2).repeat_interleave(copies,1)
        val: Float[torch.Tensor, "B h_q 2*S d_head"] = torch.cat((v,mv),2).repeat_interleave(copies,1)
        y: Float[torch.Tensor, "B h_q S d_head"] = F.scaled_dot_product_attention(
            q, key, val, attn_mask=mask, scale=att.scaling
        )
        x = x + att.o_proj(y.transpose(1,2).flatten(2))
        x = x + block.mlp(block.post_attention_layernorm(x))
    return model.lm_head(model.model.norm(x[:,-last:])).float()


def read_residual(
    layer,
    u: Float[torch.Tensor, "B S D_model"],
    state: Float[torch.Tensor, "#B D_memory D_memory"] | dict[str, Float[torch.Tensor, "#B *param"]],
) -> Float[torch.Tensor, "B S D_model"]:
    # Discard all passage histories apart from the final matrix / fast weights.
    if isinstance(layer,GatedDeltaAdapter):
        q: Float[torch.Tensor, "B S D_memory"] = layer.query_conv(layer.query_projection(u))[0]
        q = F.normalize(F.silu(q).float(),dim=-1)
        r: Float[torch.Tensor, "B S D_memory"] = (q / layer.memory_dim**.5) @ state
        corr: Float[torch.Tensor, "B S D_model"] = layer.output_projection(
            layer.output_norm(r) * F.silu(layer.output_gate(u))
        )
    else:
        nm = layer.neural_memory
        z: Float[torch.Tensor, "B S D_memory"] = layer.memory_projection_in(u)
        if nm.config.pre_rmsnorm:
            z = F.rms_norm(z,(nm.config.dim,),eps=nm.config.normalization_eps)
        q = nm.query_conv(nm.query_projection(z))[0]
        q = F.normalize(nm.activation(q),dim=-1,eps=1e-6)
        r = nm.memory_mlp(q.float(),weights=state).predicted_values
        corr = layer.memory_projection_out(r)
    return layer.residual_gate.tanh()*corr


def residual_pass(model, mem, ids: Int[torch.Tensor, "B S"], states, writing, last=1):
    hidden: Float[torch.Tensor, "B S D_model"] = model.model.embed_tokens(ids)
    size = ids.size(1)
    pos: Int[torch.Tensor, "S"] = torch.arange(size,device=ids.device)
    rope: tuple[Float[torch.Tensor, "1 S d_head"], Float[torch.Tensor, "1 S d_head"]] = (
        model.model.rotary_emb(hidden, pos[None])
    )
    new = []
    for block,layer,state in zip(model.model.layers,mem,states,strict=True):
        u: Float[torch.Tensor, "B S D_model"] = block.input_layernorm(hidden)
        if writing:
            if isinstance(layer,TaalLayer):
                # Commit the last partial block too, including on short training stories.
                nm = layer.neural_memory
                nm.config = replace(nm.config,chunk_size=size)
            mixed: Float[torch.Tensor, "B S D_model"]
            mixed,st = layer(u,state=state,prepend_memory_tokens=False)
            if isinstance(layer,TaalLayer):
                assert st.pending_count==0
            new.append(st)
            correction: Float[torch.Tensor, "B S D_model"] = mixed-u
        else:
            correction = read_residual(layer,u,state)
        hidden = block(hidden+correction,position_embeddings=rope,use_cache=False)
        if isinstance(hidden,tuple):
            hidden = hidden[0]
    if writing:
        return new
    return model.lm_head(model.model.norm(hidden[:,-last:])).float()


def build(model,c):
    name = c['arm']
    mult = RATES[c['rate']]
    if name=='conam':
        recipe = dict(baseline={'contract':{'recipe':c['recipe']}},seed=c['seed'],rates=[.0005,.000025,.0005])
        net = conam.build(model,recipe)
    else:
        model.eval().requires_grad_(False)
        torch.manual_seed(c['seed'])
        dim = model.config.hidden_size
        width = min(256,dim)
        if name=='mone':
            mem = mone.build(model,c['seed'])
        elif name=='titans':
            cfg = TaalLayerConfig(dim,NeuralMemoryConfig(dim=width,chunk_size=512,
                pre_rmsnorm=True,read_layernorm=True),num_persistent_tokens=0)
            mem = nn.ModuleList(TaalLayer(cfg) for _ in model.model.layers).to(model.device)
        else:
            assert name=='gateddelta'
            mem = nn.ModuleList(GatedDeltaAdapter(dim,width) for _ in model.model.layers).to(model.device)
            # Set an initial e-folding length around 1024 tokens at zero input.
            with torch.no_grad():
                for l in mem:
                    l.dt_bias.fill_(torch.expm1(torch.tensor(1./8192.)).log().item())
        mods,handles = attach(model,model.device)
        groups = []
        for tag,ps,lr in [('core',[p for k,p in mem.named_parameters() if '.lora.' not in k and p.numel()],.0005),
                          ('memory-lora',[p for k,p in mem.named_parameters() if '.lora.' in k],.000025),
                          ('qwen-lora',list(mods.parameters()),.000015)]:
            if ps:
                groups.append(dict(params=ps,name=tag,peak=lr,lr=lr))
        params = [t for g in groups for t in g['params']]
        opt = torch.optim.AdamW(groups)
        def write(bs):
            assert len(bs)==1
            ids: Int[torch.Tensor, "B T"] = h.tensor(model,[bs[0]['ctx']])
            if name=='mone':
                return [st[0] for st in mone.encode(model,mem,ids,512)],None
            states = [None]*len(mem)
            for z in ids.split(512,dim=1):
                states = residual_pass(model,mem,z,states,True)
            return [st.matrix if name=='gateddelta' else st.weights for st in states],None

        def predict(
            b, prior: Int[torch.Tensor, "R S_prefix"] | None = None, encoded=None
        ) -> tuple[
            Float[torch.Tensor, "R S_logits vocab_size"],
            Int[torch.Tensor, "R S_target"],
            Bool[torch.Tensor, "R S_target"],
            None,
        ]:
            st = write([b])[0] if encoded is None else encoded
            rows = b['rows']
            q: Int[torch.Tensor, "R S_query"] = h.tensor(model,[row['q'] for row in rows])
            length = max(len(row['y']) for row in rows)
            y: Int[torch.Tensor, "R S_target"] = h.tensor(
                model, [row["y"] + [-100] * (length - len(row["y"])) for row in rows]
            )
            if prior is None:
                prior = y[:,:-1].clamp_min(0)
            ids: Int[torch.Tensor, "R S"] = torch.cat((q,prior),dim=1)
            last = prior.size(1)+1
            if name=='mone':
                z: Float[torch.Tensor, "R S_logits vocab_size"] = read_mone(model,mem,ids,st,last)
            else:
                z = residual_pass(model,mem,ids,st,False,last)
            return z,y,y!=-100,None
        net = opt,params,handles,write,predict,mem
    for g in net[0].param_groups:
        g['peak'] *= mult
    assert len(set(map(id,net[1])))==len(net[1])
    return net


def objective(predict, b, eos) -> tuple[Float[torch.Tensor, ""], Float[torch.Tensor, ""]]:
    z: Float[torch.Tensor, "R S_target vocab_size"]
    y: Int[torch.Tensor, "R S_target"]
    mask: Bool[torch.Tensor, "R S_target"]
    stop: Float[torch.Tensor, "R S_target"] | None
    z,y,mask,stop = predict(b)
    valid: Bool[torch.Tensor, "R S_target"] = mask & (y!=eos)
    ce: Float[torch.Tensor, ""] = F.cross_entropy(z[valid],y[valid])
    if stop is None:
        loss: Float[torch.Tensor, ""] = F.cross_entropy(z[mask],y[mask])
    else:
        loss = ce+F.binary_cross_entropy_with_logits(stop[mask],(y[mask]==eos).float())
        loss = loss+.5*(F.softplus(1-stop[mask&(y==eos)])+F.softplus(1+stop.masked_fill(~valid,-torch.inf).max(1).values)).mean()
    return loss,ce.detach()


def tensors(state):
    if torch.is_tensor(state):
        yield state
    else:
        for part in (state.values() if isinstance(state,dict) else state):
            yield from tensors(part)


@torch.no_grad()
def evaluate(net,rows,eos,cap):
    write,predict = net[3:5]
    result = []
    for b in rows:
        state = write([b])[0]
        data = list(tensors(state))
        before = [t._version for t in data]
        hits = []
        for row in b['rows']:
            prompt = dict(rows=[dict(q=row['q'],y=[eos])])
            pred = []
            for _ in range(cap):
                prior: Int[torch.Tensor, "1 S_prefix"] = torch.tensor(
                    [pred], dtype=torch.long, device=data[0].device
                )
                z: Float[torch.Tensor, "vocab_size"] = predict(prompt,prior,state)[0][0,-1]
                assert torch.isfinite(z).all()
                pred.append(int(z.argmax()))
                if pred[-1] in (151643,eos):
                    break
            hits.append(pred)
        assert before==[t._version for t in data]
        result.append(dict(pred=hits,retained_bytes=sum(t.numel()*t.element_size() for t in data)))
    return result


def work(model,c,ds,p,commit,interrupt=None):
    start = time.monotonic()
    net = build(model,c)
    opt,params,handles,write,predict,mem = net
    eos = c['recipe']['eos']
    logs = []
    device = model.device
    path = p/'resume.pt'
    if path.exists():
        stored = torch.load(path,map_location='cpu',weights_only=True)
        assert stored['contract']==c
        with torch.no_grad():
            for dst,src in zip(params,stored['params'],strict=True):
                dst.copy_(src)
        opt.load_state_dict(stored['opt'])
        logs = stored['logs']
        torch.set_rng_state(stored['cpu'])
        if device.type=='cuda':
            torch.cuda.set_rng_state(stored['cuda'])
        assert max(int(t['step']) for t in opt.state.values())==len(logs)
        del stored
    groups = {g['name']:sum(p.numel() for p in g['params']) for g in opt.param_groups}
    print('initialized',c['name'],groups,len(logs),flush=True)
    for i in range(len(logs),c['steps']):
        b = ds['train'][i]
        for g in opt.param_groups:
            warm = min(1.,(i+1)/12) if g['name'] in ('decoder','core','memory-lora') else 1.
            g['lr'] = g['peak']*warm
        opt.zero_grad(set_to_none=True)
        loss,ce = objective(predict,b,eos)
        loss.backward()
        norm: Float[torch.Tensor, ""] = torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        # Confirm an actual memory parameter changes, not just a Qwen LoRA tensor.
        core = next(g['params'] for g in opt.param_groups if g['name']=='core')
        watch = next(t for t in core if t.grad is not None and t.grad.abs().max().item()>0)
        before: Float[torch.Tensor, "*param"] = watch.detach().clone()
        opt.step()
        movement = (watch.detach()-before).abs().max().item()
        assert torch.isfinite(loss) and movement>0
        logs.append([loss.item(),ce.item(),norm.item(),movement,len(b['ctx']),len(b['rows'])])
        del loss,ce,before
        if i<2 or (i+1)%48==0:
            print('updated',c['name'],i+1,logs[-1],round(time.monotonic()-start,2),flush=True)
        if (i+1)%144==0 or i+1 in (interrupt,c['steps']):
            torch.save(dict(contract=c,logs=logs,params=[v.detach() for v in params],opt=opt.state_dict(),
                cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state() if device.type=='cuda' else None),p/'tmp.pt')
            (p/'tmp.pt').replace(path)
            commit()
            if i+1==interrupt:
                for handle in handles:
                    handle.remove()
                return None
    result = dict(contract=c,groups=groups,logs=logs,sha=digest(path))
    for panel in ('tiny','dev','probe'):
        print('scoring',c['name'],panel,len(ds[panel]),flush=True)
        result[panel] = evaluate(net,ds[panel],eos,9 if c['bench']=='word' else 32)
    for handle in handles:
        handle.remove()
    return result


def hashes():
    return {f.__name__:digest(f.__file__) for f in [conam,mone,base,a,s]}


def check(c):
    assert c['name']=='-'.join([c['bench'],c['arm'],c['rate']])
    assert c['arm'] in ARMS and c['rate'] in RATES and c['bench'] in ('word','story')
    assert c['steps']==576 and c['seed']==17201 and c['app']==NAME
    assert c['source']==digest(__file__) and c['dependencies']==hashes()
    assert c['recipe']['host']=='q3' and c['recipe']['eos']==151645
    path = Path('/'+c['bench']+'257.json')
    assert c['data']==digest(path if path.exists() else T/(c['bench']+'.json'))


@app.function(image=image,**dict(m.opts,gpu='A100-80GB',max_containers=16,timeout=2100))
def run(c):
    start = time.monotonic()
    check(c)
    s.base.artifacts.reload()
    ds = json.loads(Path('/'+c['bench']+'257.json').read_bytes())
    assert len(ds['train'])==c['steps']
    p = ROOT/c['name']
    p.mkdir(parents=True,exist_ok=True)
    path = p/'result.json'
    if path.exists():
        cached = json.loads(path.read_bytes())
        assert cached['contract']==c
        return cached
    obj = work(a.b.load(c['recipe']),c,ds,p,s.base.artifacts.commit)
    obj['seconds'] = time.monotonic()-start
    obj['device'] = torch.cuda.get_device_name()
    obj['peak'] = torch.cuda.max_memory_allocated()
    path.write_text(json.dumps(obj,allow_nan=False))
    s.base.artifacts.commit()
    print('finished',c['name'],obj['seconds'],flush=True)
    return obj
