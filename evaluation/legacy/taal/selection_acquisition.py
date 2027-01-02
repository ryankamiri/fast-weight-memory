"""Matched end-to-end acquisition and diagnostic feature capture."""
import math
from jaxtyping import Float, Int
import torch
import torch.nn.functional as F
from architectures.taal.layer import TaalLayer
from evaluation.legacy.taal.independent_reader import prediction_metrics, kernel_matrix


def initialize_arm(model, arm, seed=42):
    if arm not in ('fresh','b16'): raise ValueError(arm)
    torch.manual_seed(seed)
    if arm=='fresh':
        for block in model.model.layers:
            old=block.taal
            block.taal=TaalLayer(old.config).to(device=old.residual_gate.device,dtype=old.residual_gate.dtype)
            with torch.no_grad(): block.taal.residual_gate.fill_(math.atanh(.05))
    for name,p in model.named_parameters(): p.requires_grad_('.taal.' in name)
    return [p for p in model.parameters() if p.requires_grad]


def logits_for(model, contexts, items) -> Float[torch.Tensor, "B vocab_size"]:
    device=next(model.parameters()).device
    ids: Int[torch.Tensor, "B S"] = torch.tensor(
        [contexts[i]["questions"][j]["prompt_input_ids"] for i, j in items], device=device
    )
    return model(ids,state=None,use_cache=False,logits_to_keep=1).logits[:,-1]


def update(model,optimizer,parameters,contexts,items):
    model.train(); optimizer.zero_grad(set_to_none=True)
    total=0.
    for start in range(0,len(items),4):
        batch=items[start:start+4]
        logits: Float[torch.Tensor, "B vocab_size"] = logits_for(model,contexts,batch)
        target: Int[torch.Tensor, "B"] = torch.tensor(
            [contexts[i]["questions"][j]["answer_id"] for i, j in batch], device=logits.device
        )
        loss: Float[torch.Tensor, ""] = F.cross_entropy(logits.float(),target)
        if not torch.isfinite(loss): raise FloatingPointError('Nonfinite loss')
        (loss*len(batch)/len(items)).backward()
        total+=float(loss.detach())*len(batch)/len(items)
    norm: Float[torch.Tensor, ""] = torch.nn.utils.clip_grad_norm_(parameters,1.,error_if_nonfinite=True)
    optimizer.step()
    return {'answer_nll':total,'preclip_gradient_norm':float(norm)}


def evaluate(model,contexts,split):
    model.eval(); idx=[i for i,c in enumerate(contexts) if c['split']==split]
    items=[(i,j) for i in idx for j in (0,1)]
    labels: Int[torch.Tensor, "N 2"] = torch.tensor([c["labels"] for c in contexts])
    pred: Int[torch.Tensor, "N 2"] = torch.full_like(labels, -1)
    losses=[]; margins=[]; tokens=[]
    with torch.no_grad():
        for start in range(0,len(items),4):
            batch=items[start:start+4]; logits: Float[torch.Tensor, "B vocab_size"] = logits_for(model,contexts,batch).float()
            target: Int[torch.Tensor, "B"] = torch.tensor(
                [contexts[i]["questions"][j]["answer_id"] for i, j in batch], device=logits.device
            )
            other: Int[torch.Tensor, "B"] = torch.tensor(
                [contexts[i]["questions"][1 - j]["answer_id"] for i, j in batch], device=logits.device
            )
            losses.extend(F.cross_entropy(logits,target,reduction='none').cpu().tolist())
            margins.extend((logits.gather(1,target[:,None])-logits.gather(1,other[:,None])).flatten().cpu().tolist())
            for (i,j),token in zip(batch,logits.argmax(-1).cpu().tolist()):
                mapping={q['answer_id']:contexts[i]['labels'][k] for k,q in enumerate(contexts[i]['questions'])}
                pred[i,j]=mapping.get(token,-1)
                tokens.append({'id':contexts[i]['id'],'query':j,'predicted_token':token,'target_token':contexts[i]['questions'][j]['answer_id']})
    return prediction_metrics(pred,labels,contexts,idx)|{'answer_nll':sum(losses)/len(losses),'target_margin':sum(margins)/len(margins),'tokens':tokens}


class NativeFeatures:
    """Observe the answer-driving read, actual gated projection and incoming hidden state."""
    def __init__(self,model): self.model=model; self.handles=[]; self.features={}
    def __enter__(self):
        for layer,block in enumerate(self.model.model.layers):
            def pre(module,args,layer=layer):
                self.features.setdefault('hidden',{})[layer]=args[0][:,-1].detach().cpu()
            def post(module, args, out: Float[torch.Tensor, "B S D"], layer=layer, adapter=block.taal):
                self.features.setdefault('read',{})[layer]=args[0][:,-1].detach().cpu()
                self.features.setdefault('injection',{})[layer]=(out[:,-1]*adapter.residual_gate.tanh()).detach().cpu()
            self.handles.append(block.taal.register_forward_pre_hook(pre))
            self.handles.append(block.taal.memory_projection_out.register_forward_hook(post))
        return self
    def __exit__(self,*exc):
        for h in self.handles:h.remove()
    def stacked(self):
        return {k:torch.stack([v[l] for l in sorted(v)],1) for k,v in self.features.items()}


def fit_query_reader(gram: Float[torch.Tensor, "2*N 2*N"], contexts):
    """One output head given the actual query-conditioned vector, no oracle selector."""
    labels: Int[torch.Tensor, "N 2"] = torch.tensor([c["labels"] for c in contexts])
    flat: Int[torch.Tensor, "2*N"] = labels.flatten()
    splits={s:[i for i,c in enumerate(contexts) if c['split']==s] for s in ('train','val','test')}
    train=[2*i+j for i in splits['train'] for j in (0,1)]
    distance: Float[torch.Tensor, "N_train N_train"] = (
        gram.diag()[train, None] + gram.diag()[None, train] - 2 * gram[train][:, train]
    ).clamp_min(0)
    pos: Float[torch.Tensor, "N_positive"] = distance[distance > 1e-10]
    base = float(pos.median()) if len(pos) else 1.0
    y: Float[torch.Tensor, "N_train 8"] = F.one_hot(flat[train], 8).double()
    prior: Float[torch.Tensor, "8"] = y.mean(0)
    def fit(
        kernel: Float[torch.Tensor, "2*N 2*N"], alpha, targets: Float[torch.Tensor, "N_train 8"] = y
    ) -> Float[torch.Tensor, "N 2 8"]:
        coef: Float[torch.Tensor, "N_train 8"] = torch.linalg.solve(
            kernel[train][:, train] + alpha * torch.eye(len(train), dtype=torch.float64),
            targets - targets.mean(0),
        )
        return (kernel[:,train]@coef+targets.mean(0)).reshape(-1,2,8)
    candidates=[]
    for kind,widths in [('linear',[1.]),('rbf',[base*.5,base,base*2])]:
        for width in widths:
            kernel: Float[torch.Tensor, "2*N 2*N"] = kernel_matrix(gram,kind,width)
            for alpha in (1e-4,1e-3,.01,.1,1.,10.):
                pred: Int[torch.Tensor, "N 2"] = fit(kernel,alpha).argmax(-1)
                m=prediction_metrics(pred,labels,contexts,splits['val'])
                candidates.append((m['complete_families'],m['both_keys'],m['correct'],int(kind=='linear'),alpha,kind,width))
    best=max(candidates); alpha,kind,width=best[4:]; kernel=kernel_matrix(gram,kind,width)
    pred=fit(kernel,alpha).argmax(-1)
    shuffled: Float[torch.Tensor, "N_train 8"] = y[
        torch.randperm(len(y), generator=torch.Generator().manual_seed(73))
    ]
    return {'selected':{'kind':kind,'width':width,'alpha':alpha},
            'splits':{s:prediction_metrics(pred,labels,contexts,idx) for s,idx in splits.items()},
            'shuffled_labels':prediction_metrics(fit(kernel,alpha,shuffled).argmax(-1),labels,contexts,splits['test']),
            'test_by_key':{str(k):prediction_metrics(pred,labels,contexts,[i for i in splits['test'] if contexts[i]['key_set']==k]) for k in sorted({contexts[i]['key_set'] for i in splits['test']})}}
