"""Independent fast-weight reader with disjoint association-pair splits."""
import json
import math
from types import MethodType
import torch
from jaxtyping import Bool, Float, Int
import torch.nn.functional as F

VALUES=('bronze','candle','coral','star','green','castle','cedar','maple')


def pair_splits():
    # Regular graphs give each value equal frequency within every split.
    return {'train':sorted({tuple(sorted((i,(i+d)%8))) for i in range(8) for d in (1,2)}),
            'val':[(i,i+4) for i in range(4)],
            'test':sorted({tuple(sorted((i,(i+3)%8))) for i in range(8)})}


def build_dataset(tokenizer, key_sets=None):
    contexts=[]
    family_id=0
    filler='The passage describes a quiet room. A person sits beside the table and opens a book. Nothing else happens. '
    fill_ids=tokenizer.encode(filler*100,add_special_tokens=False)
    prefix='Special magic words are hidden within the following text. Memorize which word belongs to each record.\n'
    specs=[]
    for split,pairs in pair_splits().items():
        for pair in pairs:
            names=key_sets[split] if key_sets is not None else [len(specs)]
            for name in names:specs.append((split,pair,name))
    for split,pair,name in specs:
        keys=[f'RECORDPROBE{name:02d}{suffix}' for suffix in ('A','B')]
        family=f'reader-{split}-{family_id:02d}'
        for assignment_index in (0,1):
            labels=list(pair if assignment_index==0 else pair[::-1])
            values=[VALUES[i] for i in labels]
            for order_index,order in enumerate(((0,1),(1,0))):
                facts=''.join(f'One of the special magic words for {keys[i]} is: {values[i]}.\n' for i in order)
                starts=[len(prefix)+facts.index(': '+v)+2 for v in values]
                questions=[]
                for query in (0,1):
                    question=f'\nWhat is the special magic word for {keys[query]} mentioned in the provided text? The special magic word for {keys[query]} mentioned in the provided text is'
                    for count in range(150,191):
                        body=prefix+facts+tokenizer.decode(fill_ids[:count])
                        enc=tokenizer(body+question,add_special_tokens=False,return_offsets_mapping=True)
                        offsets,ids=enc['offset_mapping'],enc['input_ids']
                        spans=[[j for j,(a,b) in enumerate(offsets) if a<start+len(value) and b>start]
                               for start,value in zip(starts,values)]
                        q=next(j for j,(a,b) in enumerate(offsets) if b>len(body))
                        gap=q-max(s[-1]+1 for s in spans)
                        if 160<=gap<=168 and (q+8)%8==0:break
                    else:raise ValueError('Cannot align evicted context to C8')
                    if any(len(s)!=1 for s in spans):raise ValueError('Expected single-token values')
                    answer=tokenizer.encode(' '+values[query],add_special_tokens=False)
                    if len(answer)!=1:raise ValueError('Expected single-token answer')
                    questions.append({'prompt_input_ids':ids,'answer_id':answer[0], 'answer':values[query],
                                      'query_start_token':q,'query_index':query,'gap':gap})
                q=questions[0]['query_start_token']
                if questions[1]['query_start_token']!=q or questions[0]['prompt_input_ids'][:q]!=questions[1]['prompt_input_ids'][:q]:
                    raise ValueError('Query pair histories differ')
                contexts.append({'id':f'{family}-a{assignment_index}-o{order_index}', 'family':family,'split':split,
                    'key_names':keys,'value_pair':list(pair),'assignment_index':assignment_index,'fact_order':list(order),
                    'labels':labels,'prefix_ids':questions[0]['prompt_input_ids'][:q],
                    'fact_spans':[[s[0],s[-1]+1] for s in spans], 'questions':questions})
        family_id+=1
    if key_sets is None:validate_design(contexts)
    return contexts


def validate_design(contexts):
    sets={s:{tuple(c['value_pair']) for c in contexts if c['split']==s} for s in ('train','val','test')}
    assert len(contexts)==112 and len({c['id'] for c in contexts})==112
    assert [len(sets[s]) for s in ('train','val','test')]==[16,4,8]
    assert not(sets['train']&sets['val'] or sets['train']&sets['test'] or sets['val']&sets['test'])
    for split in sets:
        rows=[c for c in contexts if c['split']==split]
        keys=[k for c in rows for k in c['key_names']]
        other={k for c in contexts if c['split']!=split for k in c['key_names']}
        assert not set(keys)&other
        for slot in (0,1):assert len({sum(c['labels'][slot]==v for c in rows) for v in range(8)})==1
        for family in {c['family'] for c in rows}:
            family_rows=[c for c in rows if c['family']==family]
            assert len(family_rows)==4
            assert len({(c['assignment_index'],tuple(c['fact_order'])) for c in family_rows})==4


class WeightCapture:
    def __init__(self,model,near_end):
        if model.config.memory_chunk_size!=8 or model.config.num_persistent_tokens!=8:
            raise ValueError('Native C8/P8 required')
        self.model,self.near_end=model,near_end
        self.counts,self.originals,self.near={}, {}, {}

    def __enter__(self):
        for layer,block in enumerate(self.model.model.layers):
            memory=block.taal.neural_memory
            self.counts[layer]=0
            original=memory._process_chunk
            self.originals[layer]=original
            def wrap(original,layer):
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
                    out: Float[torch.Tensor, "B C D"]
                    out,after=original(state,queries,keys,values,inputs,write_mask,output_dtype,controls)
                    self.counts[layer]+=queries.shape[1]
                    if self.counts[layer]==self.near_end:
                        self.near[layer]=torch.cat([v.detach().flatten(1).cpu() for k,v in sorted(after.weights.items())],dim=1)
                    return out,after
                return process
            memory._process_chunk=MethodType(wrap(original,layer),memory)
        return self

    def __exit__(self,error_type,error,traceback):
        for layer,original in self.originals.items():self.model.model.layers[layer].taal.neural_memory._process_chunk=original
        if error_type is None and len(self.near)!=len(self.originals):raise ValueError('Missing near-fact snapshot')


def capture_features(model, contexts) -> dict[str, Float[torch.Tensor, "N L P"]]:
    near_ends={math.ceil((max(b for a,b in c['fact_spans'])+8)/8)*8 for c in contexts}
    lengths={len(c['prefix_ids']) for c in contexts}
    if len(near_ends)!=1 or len(lengths)!=1:raise ValueError('Group equal lengths and commit boundaries')
    ids: Int[torch.Tensor, "N S_prefix"] = torch.tensor(
        [c["prefix_ids"] for c in contexts], device=next(model.parameters()).device
    )
    with torch.inference_mode(),WeightCapture(model,next(iter(near_ends))) as capture:
        out=model.prefill(ids)
    late: dict[str, Float[torch.Tensor, "N P"]] = {}
    for layer,state in out.state.memory_states.items():
        if state.pending_count!=0:raise ValueError('Question must follow a completed memory chunk')
        late[layer]=torch.cat([v.detach().flatten(1).cpu() for k,v in sorted(state.weights.items())],dim=1)
    return {'near':torch.stack([capture.near[l] for l in sorted(capture.near)],dim=1),
            'late':torch.stack([late[l] for l in sorted(late)],dim=1)}


def state_gram(
    features: Float[torch.Tensor, "N L P"], train_indices, device="cpu"
) -> tuple[Float[torch.Tensor, "N N"], list[float]]:
    """Train-only per-coordinate centering and one RMS scale per layer."""
    n,layers,width=features.shape
    gram: Float[torch.Tensor, "N N"] = torch.zeros(n,n,dtype=torch.float64,device=device)
    scales=[]
    for layer in range(layers):
        x: Float[torch.Tensor, "N P"] = features[:,layer].to(device=device,dtype=torch.float64)
        mean: Float[torch.Tensor, "P"] = x[train_indices].mean(0)
        x=x-mean
        scale: Float[torch.Tensor, ""] = x[train_indices].square().mean().sqrt().clamp_min(1e-12)
        scales.append(float(scale))
        x=x/scale
        gram+=x@x.T/(layers*width)
    return gram.cpu(),scales


def kernel_matrix(gram: Float[torch.Tensor, "N N"], kind, width=1.0) -> Float[torch.Tensor, "N N"]:
    if kind=='linear':return gram
    distance: Float[torch.Tensor, "N N"] = (gram.diag()[:,None]+gram.diag()[None,:]-2*gram).clamp_min(0)
    return torch.exp(-distance/(2*width))


def scores_from_kernel(
    kernel: Float[torch.Tensor, "N N"], train_indices, labels: Int[torch.Tensor, "N 2"], alpha
) -> Float[torch.Tensor, "N 2 8"]:
    tr: Int[torch.Tensor, "N_train"] = torch.tensor(train_indices,dtype=torch.long)
    y: Float[torch.Tensor, "N_train 16"] = F.one_hot(labels[tr],8).double().flatten(1)
    prior: Float[torch.Tensor, "16"] = y.mean(0)
    coef: Float[torch.Tensor, "N_train 16"] = torch.linalg.solve(
        kernel[tr][:, tr] + alpha * torch.eye(len(tr), dtype=torch.float64), y - prior
    )
    return (kernel[:,tr]@coef+prior).reshape(-1,2,8)


def metrics(scores: Float[torch.Tensor, "N 2 8"], labels: Int[torch.Tensor, "N 2"], contexts, indices):
    indices=list(indices)
    pred: Int[torch.Tensor, "N_eval 2"] = scores[indices].argmax(-1)
    full: Int[torch.Tensor, "N 2"] = torch.full_like(labels,-1)
    full[indices]=pred
    return prediction_metrics(full,labels,contexts,indices)


def prediction_metrics(
    predictions: Int[torch.Tensor, "N 2"], labels: Int[torch.Tensor, "N 2"], contexts, indices
):
    indices=list(indices)
    pred: Int[torch.Tensor, "N_eval 2"] = predictions[indices]
    truth: Int[torch.Tensor, "N_eval 2"] = labels[indices]
    good: Bool[torch.Tensor, "N_eval 2"] = pred==truth
    families={contexts[i]['family'] for i in indices}
    complete=0
    for family in families:
        positions=[j for j,i in enumerate(indices) if contexts[i]['family']==family]
        complete+=int(good[positions].all())
    return {'correct':int(good.sum()),'questions':2*len(indices),'both_keys':int(good.all(-1).sum()),
            'contexts':len(indices),'complete_families':complete,'families':len(families),
            'predictions':pred.tolist()}


def fit_reader(gram: Float[torch.Tensor, "N N"], labels: Int[torch.Tensor, "N 2"], contexts):
    train=[i for i,c in enumerate(contexts) if c['split']=='train']
    val=[i for i,c in enumerate(contexts) if c['split']=='val']
    test=[i for i,c in enumerate(contexts) if c['split']=='test']
    train_distance: Float[torch.Tensor, "N_train N_train"] = (
        gram.diag()[train, None] + gram.diag()[None, train] - 2 * gram[train][:, train]
    ).clamp_min(0)
    positive: Float[torch.Tensor, "N_positive"] = train_distance[train_distance>1e-10]
    base=float(positive.median()) if len(positive) else 1.
    candidates=[]
    for kind,widths in [('linear',[1.]),('rbf',[base*.5,base,base*2])]:
        for width in widths:
            kernel: Float[torch.Tensor, "N N"] = kernel_matrix(gram,kind,width)
            for alpha in (1e-4,1e-3,.01,.1,1.,10.):
                scores: Float[torch.Tensor, "N 2 8"] = scores_from_kernel(kernel,train,labels,alpha)
                # Selection never reads held-out labels or held-out scores.
                measure=metrics(scores,labels,contexts,val)
                candidates.append((measure['complete_families'],measure['both_keys'],measure['correct'],
                                   int(kind=='linear'),alpha,kind,width))
    best=max(candidates)
    alpha,kind,width=best[4:]
    kernel=kernel_matrix(gram,kind,width)
    scores=scores_from_kernel(kernel,train,labels,alpha)
    report={'selected':{'kind':kind,'width':width,'alpha':alpha},'validation_candidates':len(candidates),
            'splits':{s:metrics(scores,labels,contexts,idx) for s,idx in [('train',train),('val',val),('test',test)]}}
    shuffled: Int[torch.Tensor, "N 2"] = labels.clone()
    permutation: Int[torch.Tensor, "N_train"] = torch.randperm(
        len(train), generator=torch.Generator().manual_seed(73)
    )
    shuffled[train]=labels[torch.tensor(train)[permutation]]
    control: Float[torch.Tensor, "N 2 8"] = scores_from_kernel(kernel,train,shuffled,alpha)
    report['shuffled_train_labels']=metrics(control,labels,contexts,test)
    lookup={(c['family'],c['assignment_index'],tuple(c['fact_order'])):i for i,c in enumerate(contexts)}
    donors=[lookup[(contexts[i]['family'],1-contexts[i]['assignment_index'],tuple(contexts[i]['fact_order']))] for i in test]
    donor_scores: Float[torch.Tensor, "N_test 2 8"] = scores[donors]
    report['matched_opposite_state']={'original_answer_correct':int((donor_scores.argmax(-1)==labels[test]).sum()),
                                     'donor_answer_correct':int((donor_scores.argmax(-1)==labels[donors]).sum()),
                                     'questions':2*len(test)}
    return report
