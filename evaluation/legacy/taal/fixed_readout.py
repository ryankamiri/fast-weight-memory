"""Train native query/read components against immutable prefix snapshots."""
import copy
from dataclasses import replace
import hashlib
from types import MethodType
from jaxtyping import Bool, Float, Int, Shaped
import torch
import torch.nn.functional as F
from architectures.taal.qwen.state import TaalModelState
from evaluation.taal.state_audit import map_neural_state

READ_NAMES=('memory_projection_in.weight','memory_projection_out.weight','residual_gate',
            'neural_memory.query_projection.weight','neural_memory.query_conv.weight')


def configure_reader(model):
    selected=[]
    for name,p in model.named_parameters():
        allowed='.taal.' in name and name.split('.taal.')[1] in READ_NAMES
        p.requires_grad_(allowed)
        if allowed:selected.append(name)
    if len(selected)!=len(model.model.layers)*len(READ_NAMES):raise ValueError('Unexpected read parameters')
    model.eval()
    return selected


class FixedReads:
    def __init__(self,model):self.model,self.originals=model,{}
    def __enter__(self):
        def forward(
            memory,
            inputs: Float[torch.Tensor, "B S D"],
            state=None,
            write_mask: Bool[torch.Tensor, "B S"] | None = None,
        ):
            if state is None or state.pending_count:raise ValueError('Completed snapshot required')
            if memory.config.pre_rmsnorm:
                inputs=F.rms_norm(inputs.float(),(inputs.shape[-1],),eps=memory.config.normalization_eps).to(inputs.dtype)
            q: Float[torch.Tensor, "B S D"]
            history: Float[torch.Tensor, "B D S_history"]
            q,history=memory.query_conv(memory.query_projection(inputs),state.query_conv_history)
            q=F.normalize(memory.activation(q),dim=-1,eps=1e-6)
            output: Float[torch.Tensor, "B S D"] = memory.memory_mlp(
                q.float(), weights=state.weights
            ).predicted_values.to(inputs.dtype)
            return output,replace(state,query_conv_history=history)
        for i,block in enumerate(self.model.model.layers):
            memory=block.taal.neural_memory;self.originals[i]=memory.forward
            memory.forward=MethodType(forward,memory)
        return self
    def __exit__(self,*args):
        for i,original in self.originals.items():self.model.model.layers[i].taal.neural_memory.forward=original


def cpu_snapshot(state):
    result=copy.deepcopy(state)
    def cpu(x: Shaped[torch.Tensor, "*axes"]) -> Shaped[torch.Tensor, "*axes"]:
        return x.detach().cpu().clone()
    result.memory_states={l:map_neural_state(s,cpu) for l,s in state.memory_states.items()}
    cache=result.past_key_values
    for layer in cache.layers:
        for name,v in vars(layer).items():
            if torch.is_tensor(v):setattr(layer,name,cpu(v))
    if cache.persistent_positions is not None:cache.persistent_positions=cpu(cache.persistent_positions)
    return result


def pack_states(states,device,weight_donors=None):
    first=states[0];cache=copy.deepcopy(first.past_key_values)
    if len({s.tokens_seen for s in states})!=1:raise ValueError('Unequal prefix lengths')
    for layer_idx,layer in enumerate(cache.layers):
        for name,v in vars(layer).items():
            if torch.is_tensor(v):
                if name in ('keys','values'):v=torch.cat([getattr(s.past_key_values.layers[layer_idx],name) for s in states],0)
                setattr(layer,name,v.to(device).clone())
    if cache.persistent_positions is not None:cache.persistent_positions=cache.persistent_positions.to(device).clone()
    memories={}
    for l in first.memory_states:
        items=[s.memory_states[l] for s in states]
        def join_field(name) -> (
            dict[str, Float[torch.Tensor, "B *param"]]
            | Float[torch.Tensor, "B D"]
            | Float[torch.Tensor, "B D S_history"]
            | None
        ):
            vals=[getattr(s,name) for s in items]
            if vals[0] is None:return None
            if isinstance(vals[0],dict):return {k:torch.cat([x[k] for x in vals],0).to(device).clone() for k in vals[0]}
            return torch.cat(vals,0).to(device).clone()
        memories[l]=replace(items[0],**{name:join_field(name) for name in ('weights','momentum','pending_gradient','pending_input_sum','query_conv_history','key_conv_history','value_conv_history')})
        if weight_donors is not None:
            memories[l].weights={k:torch.cat([s.memory_states[l].weights[k] for s in weight_donors],0).to(device).clone() for k in memories[l].weights}
    return TaalModelState(past_key_values=cache,tokens_seen=first.tokens_seen,memory_states=memories)


def bank_digest(bank):
    h=hashlib.sha256()
    def visit(obj):
        if torch.is_tensor(obj):
            h.update(str((tuple(obj.shape),obj.dtype)).encode());h.update(obj.detach().cpu().contiguous().numpy().tobytes())
        elif isinstance(obj,dict):
            for k,v in sorted(obj.items(),key=lambda item:str(item[0])):h.update(str(k).encode());visit(v)
        elif isinstance(obj,(list,tuple)):
            for x in obj:visit(x)
        elif hasattr(obj,'__dict__'):visit(vars(obj))
        else:h.update(str(obj).encode())
    visit(bank)
    return h.hexdigest()


def query_logits(model, bank, contexts, items, scale=1.0, swap=False) -> Float[torch.Tensor, "B vocab_size"]:
    device=next(model.parameters()).device
    states=[bank[i] for i,j in items]
    donors=None
    if swap:
        lookup={(c['family'],c['assignment_index'],tuple(c['fact_order'])):i for i,c in enumerate(contexts)}
        donors=[bank[lookup[(contexts[i]['family'],1-contexts[i]['assignment_index'],tuple(contexts[i]['fact_order']))]] for i,j in items]
    state=pack_states(states,device,donors)
    suffixes=[contexts[i]['questions'][j]['prompt_input_ids'][len(contexts[i]['prefix_ids']):] for i,j in items]
    ids: Int[torch.Tensor, "B S"] = torch.tensor(suffixes,device=device)
    with FixedReads(model):
        out=model(ids,state=state,use_cache=True,prepend_memory_tokens=False,logits_to_keep=1,memory_read_scale=float(scale))
    for l,previous in state.memory_states.items():
        after=out.state.memory_states[l]
        if after.weights is not previous.weights or after.momentum is not previous.momentum or after.pending_count!=previous.pending_count:
            raise ValueError('Fixed writer state changed')
    return out.logits[:,-1]
