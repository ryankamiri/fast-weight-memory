"""Read-only teacher-forced digit probabilities and outer-gradient credit diagnostics."""
import math
import time

from jaxtyping import Float
import torch
from torch.nn import functional as F

from scripts.retrieval_backward_parity import optimizer_trial
from scripts.ruler_gradient_distance import tensor_fingerprint, verify_optimizer


def select_examples(train, val, tokenizer, window=128):
    """Choose deterministic seen/held-out evicted rows and visible controls, never test."""
    def visibility(row):
        digits = tokenizer.encode(row['answer'], add_special_tokens=False)
        if len(digits) != 7 or any(tokenizer.decode([token]) != digit for token, digit in zip(digits, row['answer'])):
            raise ValueError('Expected seven individual digit tokens')
        ids = row['prompt_input_ids']
        spans = [(i, i + 7) for i in range(len(ids) - 6) if ids[i:i + 7] == digits]
        if len(spans) != 1:
            raise ValueError('Expected one unambiguous answer-value span')
        start, end = spans[0]
        return 'visible' if start >= len(ids) - window else 'evicted' if end <= len(ids) - window else 'partial'
    selected = []
    for split, rows, kind, count in [('train', train, 'evicted', 4), ('val', val, 'evicted', 4), ('val', val, 'visible', 2)]:
        chosen = [row for row in rows if visibility(row) == kind][:count]
        if len(chosen) != count:
            raise ValueError('Insufficient examples for ' + split + '/' + kind)
        selected.extend({'split': split, 'visibility': kind, 'row': row} for row in chosen)
    return selected


def token_statistics(logits, targets, digit_ids):
    """Nine positions: whitespace, seven digits, EOS; logits shape [9, vocabulary]."""
    if logits.ndim != 2 or logits.shape[0] != 9 or targets.shape != (9,) or len(set(digit_ids)) != 10:
        raise ValueError('Expected nine answer positions and ten distinct digit tokens')
    if not torch.isfinite(logits).all():
        raise ValueError('Nonfinite answer logits')
    logp = logits.float().log_softmax(-1)
    digit_logmass = torch.logsumexp(logp[:, digit_ids], dim=-1)
    result = []
    for i, target in enumerate(targets.tolist()):
        gold = logp[i, target]
        probability = float(gold.exp().detach())
        result.append({'position': i, 'kind': 'whitespace' if i == 0 else 'eos' if i == 8 else 'digit',
                       'digit_position': i if 1 <= i <= 7 else None, 'gold_token_id': target,
                       'argmax_token_id': int(logits[i].argmax()), 'gold_nll': float(-gold.detach()),
                       'gold_probability': probability,
                       'gold_rank': 1 + int((logits[i] > logits[i, target]).sum()),
                       'digit_probability_mass': float(digit_logmass[i].exp().detach()),
                       'gold_given_digit_probability': float((gold-digit_logmass[i]).exp().detach()) if target in digit_ids else None,
                       'gold_logit_ce_gradient': probability - 1.0,
                       'gradient_normalization': 'Unreduced CE; digit-mean gradient divides by seven'})
    return result


def parameter_group(name):
    if '.taal.' not in name:
        raise ValueError('Only memory adapter parameters may receive gradient analysis')
    branch = name.split('.taal.', 1)[1]
    if 'memory_mlp' in branch:
        return 'fast_mlp_initial_weights'
    for key in ('query', 'key', 'value'):
        if key + '_projection' in branch or key + '_conv' in branch:
            return key
    if any(key in branch for key in ('forget_projection', 'momentum_projection', 'write_strength_projection')):
        return 'write_forget_momentum_controls'
    if 'residual_gate' in branch:
        return 'residual_read_gate'
    if 'memory_projection_out' in branch:
        return 'read_output_projection'
    if 'memory_projection_in' in branch:
        return 'input_projection'
    return 'other_adapter'


def grouped_norms(values):
    squared = {}
    for name, value in values.items():
        key = parameter_group(name)
        squared[key] = squared.get(key, 0.0) + float(value.double().square().sum())
    total = sum(squared.values())
    return {'norm': math.sqrt(total), 'groups': {key: {'norm': math.sqrt(value), 'squared_norm_share': value / total if total else 0.0} for key, value in squared.items()}}


def inspect_model(model, tokenizer, selected, config=None, trainer_state=None, deadline=None):
    """No model/optimizer mutation; two digit-only Adam simulations on CPU copies."""
    digit_ids = [tokenizer.encode(str(i), add_special_tokens=False) for i in range(10)]
    if any(len(ids) != 1 for ids in digit_ids):
        raise ValueError('Digit tokenizer differs')
    digit_ids = [ids[0] for ids in digit_ids]
    parameters = verify_optimizer(model, config, trainer_state) if trainer_state is not None else None
    before = tensor_fingerprint(model.state_dict())
    moment_values = {f'{i}/{k}': v for i, state in trainer_state['optimizer']['state'].items() for k, v in state.items() if isinstance(v, torch.Tensor)} if trainer_state is not None else {}
    moments_before = tensor_fingerprint(moment_values)
    was_training = model.training
    device = next(model.parameters()).device
    result = {'complete': False, 'examples': [], 'training_updates': 0}
    try:
        model.eval()
        for index, item in enumerate(selected):
            if deadline is not None and time.time() >= deadline:
                result['stop_reason'] = 'Diagnostic deadline reached'
                break
            row = item['row']; prompt = row['prompt_input_ids']; ids = row['input_ids']
            targets = torch.tensor(ids[len(prompt):], device=device)
            expected = tokenizer.encode(' ' + row['answer'], add_special_tokens=False) + [tokenizer.eos_token_id]
            if targets.tolist() != expected or len(expected) != 9 or expected[1:8] != tokenizer.encode(row['answer'], add_special_tokens=False):
                raise ValueError('Answer alignment differs from whitespace/digits/EOS contract')
            gradient_case = parameters is not None and index < 2 and item['split'] == 'train' and item['visibility'] == 'evicted'
            model.train(gradient_case)
            with torch.set_grad_enabled(gradient_case):
                output = model(torch.tensor([ids], device=device), logits_to_keep=10, state=None, use_cache=False)
                logits = output.logits[0, :-1].float()
                record = {'example_id': row['example_id'], 'split': item['split'], 'visibility': item['visibility'],
                          'tokens': token_statistics(logits, targets, digit_ids)}
                if gradient_case:
                    loss: Float[torch.Tensor, ""] = F.cross_entropy(logits[1:8], targets[1:8])
                    values = torch.autograd.grad(loss, tuple(parameters.values()), allow_unused=True)
                    # Preserve None semantics: Adam may otherwise update an unused parameter's old moments.
                    if any(value is None for value in values):
                        raise ValueError('Unused parameter: cannot simulate saved Adam faithfully')
                    raw = {name: value.detach().float().cpu() for name, value in zip(parameters, values)}
                    if not all(torch.isfinite(value).all() for value in raw.values()):
                        raise ValueError('Nonfinite digit gradients')
                    clipped, delta, norm = optimizer_trial(parameters, raw, trainer_state['optimizer'])
                    record['digit_gradient'] = {'digit_mean_nll': float(loss.detach()), 'preclip': grouped_norms(raw),
                        'postclip': grouped_norms(clipped), 'clip_multiplier': min(1., 1./(norm+1e-6)),
                        'saved_adam_copy_delta': grouped_norms(delta),
                        'scope': 'Hypothetical B1 digit-mean-only step, not actual B4 answer-plus-EOS training update'}
                result['examples'].append(record)
                del output, logits
        result['complete'] = len(result['examples']) == len(selected)
    finally:
        model.train(was_training)
        result['model_preserved'] = tensor_fingerprint(model.state_dict()) == before
        result['optimizer_preserved'] = tensor_fingerprint(moment_values) == moments_before
        result['gradient_buffers_untouched'] = all(p.grad is None for p in model.parameters())
        if not all(result[k] for k in ('model_preserved', 'optimizer_preserved', 'gradient_buffers_untouched')):
            raise ValueError('Read-only diagnostic altered source state')
    return result
