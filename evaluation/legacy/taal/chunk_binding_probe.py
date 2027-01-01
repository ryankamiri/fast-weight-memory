"""C8 evaluation-only storage probes and fixed-writer paired read interventions."""
from types import MethodType
from jaxtyping import Bool, Float, Int
import torch
import torch.nn.functional as F


def copied(weights: dict[str, Float[torch.Tensor, "B *param"]]) -> dict[str, Float[torch.Tensor, "B *param"]]:
    return {name: tensor.detach().clone() for name, tensor in weights.items()}


def difference(x: Float[torch.Tensor, "2 *axes"]):
    a: Float[torch.Tensor, "P"]
    b: Float[torch.Tensor, "P"]
    a, b = x[0].float().flatten(), x[1].float().flatten()
    return {'relative_l2': float((a-b).norm() / ((a.norm()+b.norm())/2).clamp_min(1e-12)),
            'cosine': float(F.cosine_similarity(a[None], b[None])[0]),
            'norms': [float(a.norm()), float(b.norm())]}


class ChunkBindingProbe:
    """Two sessions share facts and differ only in the question. No C1 conversion."""
    modes = ('native', 'self', 'query-swap', 'read-swap', 'write-key', 'wrong-write-key', 'zero-read')

    def __init__(self, model, rows, mode='native', reference=None):
        if model.training or model.config.memory_chunk_size != 8:
            raise ValueError('Probe requires eval with native C8')
        if mode not in self.modes or len(rows) != 2:
            raise ValueError('Probe requires one paired question batch')
        self.model, self.rows, self.mode, self.reference = model, rows, mode, reference
        self.prefix = model.config.num_persistent_tokens
        self.query = rows[0]['metadata']['query_start_token'] + self.prefix
        self.length = len(rows[0]['prompt_input_ids']) + self.prefix
        self.facts = [s[0]+self.prefix for s in rows[0]['metadata']['fact_token_spans']]
        if any(s[1]-s[0] != 1 for s in rows[0]['metadata']['fact_token_spans']):
            raise ValueError('This pilot requires one-token values')
        if rows[0]['metadata']['fact_order'] != rows[1]['metadata']['fact_order']:
            raise ValueError('Fact order mismatch')
        q = self.query-self.prefix
        if rows[0]['prompt_input_ids'][:q] != rows[1]['prompt_input_ids'][:q]:
            raise ValueError('Pair must have identical fact history')
        if len(rows[1]['prompt_input_ids'])+self.prefix != self.length or self.query % 8:
            raise ValueError('Requires equal lengths and query at a native chunk boundary')
        if mode != 'native' and reference is None:
            raise ValueError('Interventions require native reference writes')
        self.events, self.snapshots, self.fact_vectors, self.reads, self.queries, self.injections = {}, {}, {}, {}, {}, {}
        self.counts, self.text_counts, self.originals, self.handles = {}, {}, {}, []
        self.writer_checks = 0

    def wrap(self, layer, original):
        def process(
            memory,
            state,
            queries: Float[torch.Tensor, "B C D"],
            keys: Float[torch.Tensor, "B C D"],
            values: Float[torch.Tensor, "B C D"],
            inputs: Float[torch.Tensor, "B C D"],
            write_mask: Bool[torch.Tensor, "B C"],
            output_dtype,
            controls=None,
        ):
            start = self.counts[layer]
            end = start + queries.shape[1]
            if end > self.length:
                raise ValueError('Unexpected extra memory tokens')
            before: dict[str, Float[torch.Tensor, "B *param"]] = state.weights
            if self.mode == 'native':
                if start == (min(self.facts)//8)*8:
                    self.snapshots[layer]['pre-first-write'] = copied(before)
                if start == self.query:
                    self.snapshots[layer]['before-query'] = copied(before)
                for i, pos in enumerate(self.facts):
                    if start <= pos < end:
                        self.fact_vectors[layer][i] = (keys[:,pos-start].detach().clone(), values[:,pos-start].detach().clone())
            event = None
            if start >= self.query and self.reference is not None:
                event = self.reference.events[layer][start]
                keys, values, inputs, write_mask = event['keys'], event['values'], event['inputs'], event['mask']
                if self.mode == 'query-swap':
                    queries = event['queries'].flip(0)
            output: Float[torch.Tensor, "B C D"]
            output, after = original(state, queries, keys, values, inputs, write_mask, output_dtype, controls)
            if event is not None:
                for kind in ('weights', 'momentum', 'pending_gradient'):
                    actual = getattr(after, kind)
                    expected = event[kind]
                    if (actual is None) != (expected is None):
                        raise ValueError('Writer pending-state mismatch')
                    if actual is not None:
                        for name in actual:
                            if not torch.equal(actual[name], expected[name]):
                                raise ValueError(f'Writer replay changed {kind} at layer{layer}, position{start}')
                if after.pending_count != event['pending_count']:
                    raise ValueError('Chunk phase changed')
                if after.pending_input_sum is not None and not torch.equal(after.pending_input_sum,event['pending_input_sum']):
                    raise ValueError('Pending controls changed')
                self.writer_checks += 1
                if self.mode == 'read-swap':
                    output = event['read'].flip(0).clone()
                elif self.mode == 'zero-read':
                    output = torch.zeros_like(output)
                elif self.mode in ('write-key', 'wrong-write-key') and end == self.length:
                    # Last prompt position predicts the answer. This is an oracle-address probe,
                    # not a natural question and not a trained rescue claim.
                    selected = []
                    for batch, row in enumerate(self.rows):
                        fact_index = row['metadata']['query_index']
                        if self.mode == 'wrong-write-key': fact_index = 1-fact_index
                        selected.append(self.reference.fact_vectors[layer][fact_index][0][batch])
                    oracle: Float[torch.Tensor, "B 1 D"] = torch.stack(selected)[:,None]
                    boundary = state.pending_count+queries.shape[1] == 8
                    read_weights = after.weights if boundary else before
                    replacement: Float[torch.Tensor, "B 1 D"] = memory.memory_mlp(
                        oracle.float(), weights=read_weights
                    ).predicted_values
                    output = output.clone()
                    output[:,-1:] = replacement.to(output_dtype)
            if self.mode == 'native':
                for index, pos in enumerate(self.facts):
                    if end == ((pos//8)+1)*8:
                        self.snapshots[layer][f'after-fact-{index+1}-chunk'] = copied(after.weights)
                if end == self.length:
                    self.snapshots[layer]['answer-driving-state'] = copied(after.weights)
                if start >= self.query:
                    self.events[layer][start] = {
                        'queries':queries.detach().clone(), 'keys':keys.detach().clone(),
                        'values':values.detach().clone(), 'inputs':inputs.detach().clone(), 'mask':write_mask.clone(),
                        'read':output.detach().clone(), 'weights':copied(after.weights), 'momentum':copied(after.momentum),
                        'pending_gradient':None if after.pending_gradient is None else copied(after.pending_gradient),
                        'pending_input_sum':None if after.pending_input_sum is None else after.pending_input_sum.clone(),
                        'pending_count':after.pending_count}
            if start >= self.query:
                self.queries[layer].append(queries.detach().clone())
                self.reads[layer].append(output.detach().clone())
            self.counts[layer] = end
            return output, after
        return process

    def hook(self, layer):
        def capture(adapter, args, output):
            hidden: Float[torch.Tensor, "B S D_model"] = args[0]
            start = self.text_counts[layer]
            end = start + hidden.shape[1]
            query_text = self.query-self.prefix
            if end > query_text:
                offset = max(0, query_text-start)
                self.injections[layer].append((output[0][:,offset:]-hidden[:,offset:]).detach().clone())
            self.text_counts[layer] = end
        return capture

    def __enter__(self):
        for layer, block in enumerate(self.model.model.layers):
            memory = block.taal.neural_memory
            self.originals[layer] = memory._process_chunk
            self.counts[layer] = self.text_counts[layer] = 0
            self.events[layer],self.snapshots[layer],self.fact_vectors[layer] = {},{},{}
            self.queries[layer],self.reads[layer],self.injections[layer] = [],[],[]
            memory._process_chunk = MethodType(self.wrap(layer, memory._process_chunk), memory)
            self.handles.append(block.taal.register_forward_hook(self.hook(layer)))
        return self

    def __exit__(self, error_type, error, traceback):
        for layer, original in self.originals.items():
            self.model.model.layers[layer].taal.neural_memory._process_chunk = original
        for handle in self.handles:handle.remove()
        if error_type is None and any(n != self.length for n in self.counts.values()):
            raise ValueError('Incomplete capture')

    def metrics(self):
        result = []
        for layer in self.queries:
            record = {'layer':layer}
            for name, values in [('query',self.queries),('read',self.reads),('injection',self.injections)]:
                tensor: Float[torch.Tensor, "B S D_feature"] = torch.cat(values[layer],dim=1)
                record[name] = {'whole_query':difference(tensor), 'answer_driver':difference(tensor[:,-1])}
            if self.mode == 'native':
                memory = self.model.model.layers[layer].taal.neural_memory
                keys: Float[torch.Tensor, "B 2 D"] = torch.stack(
                    [self.fact_vectors[layer][i][0] for i in (0, 1)], dim=1
                )
                values: Float[torch.Tensor, "B 2 D"] = torch.stack(
                    [self.fact_vectors[layer][i][1] for i in (0, 1)], dim=1
                )
                record['fact_key_difference'] = difference(keys[0])
                record['fact_value_difference'] = difference(values[0])
                record['storage'] = {}
                for label, weights in self.snapshots[layer].items():
                    prediction: Float[torch.Tensor, "B 2 D"] = memory.memory_mlp(
                        keys.float(), weights=weights
                    ).predicted_values
                    record['storage'][label] = {
                        'own_mse':((prediction-values)**2).mean(-1).tolist(),
                        'swapped_value_mse':((prediction-values.flip(1))**2).mean(-1).tolist(),
                        'value_energy':values.square().mean(-1).tolist(),
                        'read_difference':difference(prediction[0])}
            result.append(record)
        return result


def run_pair(model, tokenizer, rows, deadline=None, modes=None):
    import time
    device = next(model.parameters()).device
    ids: Int[torch.Tensor, "B S"] = torch.tensor([r['prompt_input_ids'] for r in rows],device=device)
    targets = [r['input_ids'][len(r['prompt_input_ids'])] for r in rows]
    result = {'example_ids':[r['example_id'] for r in rows], 'fact_positions_by_key':rows[0]['metadata']['fact_token_spans'], 'conditions':{}, 'layers':{}}
    reference = None
    baseline_logits = None
    with torch.inference_mode():
        for mode in (ChunkBindingProbe.modes if modes is None else modes):
            if deadline is not None and time.time()>deadline:raise TimeoutError('Probe budget reached')
            probe = ChunkBindingProbe(model,rows,mode,reference)
            with probe:
                logits: Float[torch.Tensor, "B vocab_size"] = model.prefill(ids).logits[:,-1].float()
            if not torch.isfinite(logits).all():raise ValueError('Nonfinite logits')
            if mode == 'native':
                baseline_logits: Float[torch.Tensor, "B vocab_size"]
                reference,baseline_logits = probe,logits.clone()
            if mode == 'self':
                torch.testing.assert_close(logits,baseline_logits,atol=1e-5,rtol=1e-5)
            predicted = logits.argmax(-1).tolist()
            result['conditions'][mode] = {
                'predicted_ids':predicted,'answers':[tokenizer.decode([t]) for t in predicted],
                'correct':[predicted[i]==targets[i] for i in (0,1)],
                'target_minus_competitor_logit':[float(logits[i,targets[i]]-logits[i,targets[1-i]]) for i in (0,1)],
                'target_probability':[float(logits[i].softmax(-1)[targets[i]]) for i in (0,1)],
                'writer_checks':probe.writer_checks,
                'max_logit_delta_from_native':float((logits-baseline_logits).abs().max())}
            result['layers'][mode] = probe.metrics()
    return result
