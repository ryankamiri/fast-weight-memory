"""Oracle record selector through native M(q), with immutable prefix states."""
from contextlib import ExitStack
from types import MethodType
from jaxtyping import Float, Int
import torch
from evaluation.legacy.taal.fixed_readout import configure_reader,pack_states,FixedReads


def configure(model,arm):
    if arm not in ('natural','explicit'):raise ValueError(arm)
    names=configure_reader(model)
    if arm=='explicit':
        for name,p in model.named_parameters():
            p.requires_grad_('.taal.' in name and name.split('.taal.')[1] in ('memory_projection_out.weight','residual_gate'))
        torch.manual_seed(42)
        model.selector_queries=torch.nn.ParameterList([
            torch.nn.Parameter(torch.randn(2,b.taal.config.memory.dim,device=b.taal.residual_gate.device)*.02)
            for b in model.model.layers])
    return [n for n,p in model.named_parameters() if p.requires_grad]


class SelectorConvs:
    def __init__(self, model, selectors: Int[torch.Tensor, "B"]):
        self.model, self.selectors, self.originals = model, selectors, {}
    def __enter__(self):
        for l,b in enumerate(self.model.model.layers):
            conv=b.taal.neural_memory.query_conv;self.originals[l]=conv.forward
            def make(layer):
                def forward(
                    conv,
                    inputs: Float[torch.Tensor, "B S D"],
                    history: Float[torch.Tensor, "B D S_history"] | None = None,
                ) -> tuple[Float[torch.Tensor, "B S D"], Float[torch.Tensor, "B D S_history"] | None]:
                    q: Float[torch.Tensor, "B D"] = self.model.selector_queries[layer][self.selectors]
                    return q[:,None,:].expand(-1,inputs.shape[1],-1),history
                return forward
            conv.forward=MethodType(make(l),conv)
        return self
    def __exit__(self,*args):
        for l,forward in self.originals.items():self.model.model.layers[l].taal.neural_memory.query_conv.forward=forward


def logits(model, bank, contexts, items, arm, flip=False, scale=1.0) -> Float[torch.Tensor, "B vocab_size"]:
    device=next(model.parameters()).device
    state=pack_states([bank[i] for i,j in items],device)
    ids: Int[torch.Tensor, "B S"] = torch.tensor(
        [contexts[i]["questions"][j]["prompt_input_ids"][len(contexts[i]["prefix_ids"]) :] for i, j in items],
        device=device,
    )
    with ExitStack() as stack:
        stack.enter_context(FixedReads(model))
        if arm=='explicit':
            selectors: Int[torch.Tensor, "B"] = torch.tensor([j^int(flip) for i,j in items],device=device)
            stack.enter_context(SelectorConvs(model,selectors))
        elif flip:raise ValueError('Natural arm has no oracle selector')
        out=model(ids,state=state,use_cache=True,prepend_memory_tokens=False,logits_to_keep=1,memory_read_scale=scale)
    for l,before in state.memory_states.items():
        after=out.state.memory_states[l]
        if after.weights is not before.weights or after.momentum is not before.momentum or after.pending_count!=before.pending_count:
            raise ValueError('Fixed writer changed')
    return out.logits[:,-1]
