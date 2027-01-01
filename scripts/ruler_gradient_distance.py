"""Read-only outer-gradient diagnostics on one numeric family at three distances."""

import copy
import hashlib
import math
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from data.dataloader import CausalLMCollator
from evaluation.storage import atomic_json
from scripts.external_retrieval_panel_data import evidence_distance
from scripts.retrieval_backward_parity import gradient_group, optimizer_trial
from training.config import CausalLMLossConfig
from training.engine import forward_batch
from utils.precision import precision_context


def distance_rows(rows, manifest, tokenizer, requested_conditions=('visible', 'just_evicted', 'far_evicted')):
    """Move only the fact across line boundaries; require exactly equal token lengths."""
    allowed = {'visible', 'just_evicted', 'far_evicted'}
    if not requested_conditions or len(set(requested_conditions)) != len(requested_conditions) or not set(requested_conditions).issubset(allowed):
        raise ValueError('Choose unique known distance conditions')
    if (len(rows) != 4 or len({row['group_id'] for row in rows}) != 1
            or len({row['answer'] for row in rows}) != 4
            or len({len(row['answer']) for row in rows}) != 1
            or any(len(row['answer']) not in (1, 7) or not row['answer'].isdigit() for row in rows)):
        raise ValueError('Expected one complete four-assignment one- or seven-digit family')
    marker = '__NUMERIC_FACT_CONTEXT__'
    key = rows[0]['metadata']['query_key']
    prefix, suffix = (manifest['prompt_template'] + manifest['answer_prefix']).format(
        type_needle_v='numbers', context=marker, query=key).split(marker)
    filler = None
    for row in rows:
        needle = f"One of the special magic numbers for {key} is: {row['answer']}.\n"
        prompt = row['prompt']
        if not suffix or not prompt.startswith(prefix) or not prompt.endswith(suffix):
            raise ValueError('Prompt differs from frozen template')
        context = prompt[len(prefix):-len(suffix)]
        if context.count(needle) != 1:
            raise ValueError('Expected exactly one numeric fact')
        remaining = context.replace(needle, '')
        if filler is not None and remaining != filler:
            raise ValueError('Counterbalanced family changes filler or question')
        filler = remaining
    boundaries = [0] + [index + 1 for index, char in enumerate(filler) if char == '\n']
    if boundaries[-1] != len(filler):
        boundaries.append(len(filler))
    candidates = []
    for position in boundaries:
        moved, gaps = [], []
        for row in rows:
            value = row['answer']
            needle = f'One of the special magic numbers for {key} is: {value}.\n'
            prompt = prefix + filler[:position] + needle + filler[position:] + suffix
            ids = tokenizer.encode(prompt, add_special_tokens=False)
            if len(ids) != len(row['prompt_input_ids']):
                break
            result = copy.deepcopy(row)
            answer_ids = tokenizer.encode(' ' + value, add_special_tokens=False) + [tokenizer.eos_token_id]
            result.update(input=prompt, prompt=prompt, prompt_input_ids=ids,
                          input_ids=ids + answer_ids, labels=[-100] * len(ids) + answer_ids)
            distance = evidence_distance(result, tokenizer, 'ruler')
            gap = distance['evidence_end_to_query_tokens']
            result['metadata'].update(fact_token_spans=[distance['support_span']['token']],
                                      verified_gap_tokens=gap, beyond_kv128=gap > 128)
            moved.append(result)
            gaps.append(gap)
        if len(moved) == 4:
            candidates.append((gaps, moved))
    choices = {}
    for name, predicate, target in (
        ('visible', lambda gaps: max(gaps) < 128, 0),
        ('just_evicted', lambda gaps: min(gaps) > 128 and max(gaps) <= 192, 129),
        ('far_evicted', lambda gaps: min(gaps) >= 256, 10000),
    ):
        if name not in requested_conditions:
            continue
        eligible = [item for item in candidates if predicate(item[0])]
        if not eligible:
            raise ValueError('No equal-length boundary for ' + name)
        _, selected = min(eligible, key=lambda item: abs(sum(item[0]) / 4 - target))
        choices[name] = selected
    return choices


def tensor_fingerprint(values):
    digest = hashlib.sha256()
    for name, value in values.items():
        tensor = value.detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(str((tensor.dtype, tuple(tensor.shape))).encode())
        digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def norm_summary(values):
    parameters, groups_squared, layers_squared = {}, {}, {}
    for name, value in values.items():
        squared = float(value.double().square().sum())
        parameters[name] = math.sqrt(squared)
        group = gradient_group(name)
        layer = name.split('.taal.')[0]
        groups_squared[group] = groups_squared.get(group, 0.0) + squared
        layers_squared[layer] = layers_squared.get(layer, 0.0) + squared
    return {'total': math.sqrt(sum(value * value for value in parameters.values())),
            'parameters': parameters,
            'groups': {key: math.sqrt(value) for key, value in groups_squared.items()},
            'layers': {key: math.sqrt(value) for key, value in layers_squared.items()}}


def cosine(left, right):
    dot = sum(float(left[name].double().flatten().dot(right[name].double().flatten())) for name in left)
    denominator = norm_summary(left)['total'] * norm_summary(right)['total']
    return dot / denominator if denominator else None


def verify_optimizer(model, config, state):
    parameters = {name: value for name, value in model.named_parameters() if value.requires_grad}
    if list(parameters) != state['trainable_parameters'] or any('.taal.' not in name for name in parameters):
        raise ValueError('Saved trainable parameter order/scope differs')
    expected = {'lr': 3e-4, 'betas': (0.9, 0.95), 'eps': 1e-8, 'weight_decay': 0.0}
    groups = state['optimizer']['param_groups']
    if (len(groups) != 1 or len(groups[0]['params']) != len(parameters)
            or len(set(groups[0]['params'])) != len(parameters)):
        raise ValueError('Expected one matched Adam parameter group')
    if not state['optimizer']['state'] or not set(state['optimizer']['state']).issubset(groups[0]['params']):
        raise ValueError('Expected compatible nonempty saved Adam moments')
    for (name, parameter), index in zip(parameters.items(), groups[0]['params'], strict=True):
        moments = state['optimizer']['state'].get(index, {})
        if any(moments[key].shape != parameter.shape for key in ('exp_avg', 'exp_avg_sq') if key in moments):
            raise ValueError('Saved Adam moment shape differs for ' + name)
    if any(groups[0][key] != value for key, value in expected.items()):
        raise ValueError('Saved Adam recipe differs from optimizer_trial')
    if (config.training.max_grad_norm != 1.0 or config.training.gradient_accumulation_steps != 1
            or config.data.batch_size != 4 or config.optimizer.gate_max_grad_norm is not None
            or config.optimizer.gate_lr_multiplier != 1.0
            or not isinstance(config.loss, CausalLMLossConfig)
            or config.loss.reduction != 'example_mean' or config.loss.eos_weight != 1.0
            or config.loss.prompt_weight != 0.0 or config.loss.all_tokens_weight != 1.0):
        raise ValueError('Diagnostic requires the matched B4/GA1/global-clip1 answer+EOS recipe')
    if any(value.dtype != torch.float32 for value in model.parameters()):
        raise ValueError('Diagnostic requires FP32 checkpoint parameters')
    for key, value in expected.items():
        configured = (config.optimizer.beta1, config.optimizer.beta2) if key == 'betas' else getattr(config.optimizer, key)
        if configured != value:
            raise ValueError('Configured Adam recipe differs from saved optimizer')
    return parameters


def component_losses(output, batch, rows, tokenizer):
    # Equal-length B4 sequences have a whitespace token, digit and EOS at the end.
    count = len(rows[0]['input_ids']) - len(rows[0]['prompt_input_ids'])
    targets = batch['input_ids'][:, -count:]
    logits = output.logits[:, :-1].float()
    losses = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction='none').reshape_as(targets)
    masks = {name: torch.zeros_like(targets, dtype=torch.bool) for name in ('digit', 'whitespace', 'eos')}
    for B, row in enumerate(rows):
        for position, token in enumerate(targets[B].tolist()):
            text = tokenizer.decode([token])
            if token == tokenizer.eos_token_id:
                kind = 'eos'
            elif text == row['answer']:
                kind = 'digit'
            elif text.isspace():
                kind = 'whitespace'
            else:
                raise ValueError('Unexpected answer token; cannot separate digit/format')
            masks[kind][B, position] = True
    if any(not bool(mask.any(dim=1).all()) for mask in masks.values()):
        raise ValueError('Every example must expose digit, whitespace and EOS separately')
    if not torch.allclose(losses.mean(), output.loss, rtol=2e-5, atol=2e-6):
        raise ValueError('Diagnostic loss differs from canonical training loss')
    # Components retain the SAME total-token denominator, so their gradients sum.
    terms = {name: (losses * mask).mean() for name, mask in masks.items()}
    terms['combined'] = output.loss
    metrics = {name: {'mean_nll': float(losses[mask].detach().mean()),
                       'tokens': int(mask.sum()), 'objective_contribution': float(terms[name].detach()),
                       'correct': int(((logits.argmax(-1) == targets) & mask).sum())}
               for name, mask in masks.items()}
    return terms, metrics


def diagnose(model, tokenizer, config, trainer_state, conditions, output, deadline=None):
    """Autograd reads only; Adam steps operate on independent CPU parameter copies."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    parameters = verify_optimizer(model, config, trainer_state)
    if any(parameter.grad is not None for parameter in model.parameters()):
        raise ValueError('Diagnostic requires untouched parameter gradient buffers')
    before = tensor_fingerprint(model.state_dict())
    optimizer_before = tensor_fingerprint({f'{index}/{key}': value for index, item in trainer_state['optimizer']['state'].items()
                                          for key, value in item.items() if isinstance(value, torch.Tensor)})
    was_training = model.training
    device = next(model.parameters()).device
    report = {'complete': False, 'conditions': {}, 'model_before_sha256': before,
              'optimizer_moments_before_sha256': optimizer_before,
              'scope': 'One B4 numeric family, conditional teacher-forced gradients; no generation or training.',
              'confound': 'Moving the fact changes its preceding context and encoding as well as distance; this is not a pure retention intervention.'}
    report['parameter_norms'] = norm_summary({name: value.detach().cpu() for name, value in parameters.items()})
    parameter_ids = trainer_state['optimizer']['param_groups'][0]['params']
    report['saved_moments'] = {}
    for moment in ('exp_avg', 'exp_avg_sq'):
        values = {name: trainer_state['optimizer']['state'][index][moment]
                  for name, index in zip(parameters, parameter_ids, strict=True)
                  if index in trainer_state['optimizer']['state']}
        report['saved_moments'][moment] = norm_summary(values)
    steps = [float(item['step']) for item in trainer_state['optimizer']['state'].values()]
    report['saved_moment_steps'] = {'min': min(steps), 'max': max(steps)}
    started = time.perf_counter()
    try:
        model.train()
        with torch.random.fork_rng(devices=[device.index or 0] if device.type == 'cuda' else []), precision_context(device, 'fp32') as precision:
            report['precision'] = precision
            for name, rows in conditions.items():
                if deadline is not None and time.time() >= deadline:
                    raise TimeoutError('Deadline before condition ' + name)
                if len(rows) != 4 or len({len(row['input_ids']) for row in rows}) != 1:
                    raise ValueError('Expected equal-length B4 family')
                batch = {key: value.to(device) for key, value in CausalLMCollator(tokenizer.eos_token_id)(rows).items()}
                answer_count = len(rows[0]['input_ids']) - len(rows[0]['prompt_input_ids'])
                batch['logits_to_keep'] = answer_count + 1
                if device.type == 'cuda':
                    torch.cuda.synchronize(device)
                    torch.cuda.reset_peak_memory_stats(device)
                forward_started = time.perf_counter()
                result = forward_batch(model, batch, config.loss)
                terms, losses = component_losses(result, batch, rows, tokenizer)
                if device.type == 'cuda':
                    torch.cuda.synchronize(device)
                entry = {'losses': losses, 'prompt_tokens': [len(row['prompt_input_ids']) for row in rows],
                         'gaps': [row['metadata']['verified_gap_tokens'] for row in rows],
                         'forward_seconds': time.perf_counter() - forward_started, 'gradients': {}}
                raw_combined = None
                component_gradients = {}
                for term, loss in terms.items():
                    if deadline is not None and time.time() >= deadline:
                        report['partial_condition'] = name
                        report['partial_condition_details'] = entry
                        raise TimeoutError('Deadline before gradient component ' + term)
                    backward_started = time.perf_counter()
                    values = torch.autograd.grad(loss, tuple(parameters.values()), retain_graph=term != 'combined', allow_unused=True)
                    if term == 'combined' and any(value is None for value in values):
                        raise ValueError('Unused combined-objective parameter would change Adam semantics')
                    raw = {key: torch.zeros_like(parameter, device='cpu') if value is None else value.detach().float().cpu()
                           for (key, parameter), value in zip(parameters.items(), values)}
                    if not all(bool(value.isfinite().all()) for value in raw.values()):
                        raise ValueError('Non-finite gradient in ' + name + '/' + term)
                    entry['gradients'][term] = norm_summary(raw) | {'backward_seconds': time.perf_counter() - backward_started}
                    component_gradients[term] = raw
                    if term == 'combined':
                        raw_combined = raw
                entry['component_cosines'] = {
                    'digit_vs_' + term: cosine(component_gradients['digit'], component_gradients[term])
                    for term in ('whitespace', 'eos', 'combined')}
                del component_gradients
                entry['optimizer_trials'] = {}
                deltas = {}
                for mode, state in (('fresh_moments', None), ('saved_moments', trainer_state['optimizer'])):
                    if deadline is not None and time.time() >= deadline:
                        report['partial_condition'] = name
                        report['partial_condition_details'] = entry
                        raise TimeoutError('Deadline before Adam trial ' + mode)
                    trial_started = time.perf_counter()
                    clipped, delta, norm = optimizer_trial(parameters, raw_combined, state)
                    entry['optimizer_trials'][mode] = {
                        'preclip_norm': norm, 'clip_multiplier': min(1.0, 1.0 / (norm + 1e-6)),
                        'clipped_gradient': norm_summary(clipped), 'parameter_delta': norm_summary(delta),
                        'delta_gradient_cosine': cosine(delta, raw_combined),
                        'seconds': time.perf_counter() - trial_started}
                    deltas[mode] = delta
                entry['fresh_saved_delta_cosine'] = cosine(deltas['fresh_moments'], deltas['saved_moments'])
                entry['peak_allocated_bytes'] = torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else None
                report['conditions'][name] = entry
                atomic_json(output / f'{name}.json', entry)
                del result, terms, values, raw, raw_combined, clipped, delta, deltas, batch
        report['complete'] = set(report['conditions']) == set(conditions)
    except TimeoutError as error:
        report['stop_reason'] = str(error)
    finally:
        model.train(was_training)
        after = tensor_fingerprint(model.state_dict())
        moments_after = tensor_fingerprint({f'{index}/{key}': value for index, item in trainer_state['optimizer']['state'].items()
                                           for key, value in item.items() if isinstance(value, torch.Tensor)})
        report.update(model_after_sha256=after, optimizer_moments_after_sha256=moments_after,
                      seconds=time.perf_counter() - started)
        report['source_preserved'] = before == after and optimizer_before == moments_after and all(parameter.grad is None for parameter in model.parameters())
        atomic_json(output / 'summary.json', report)
        if not report['source_preserved']:
            raise ValueError('Read-only diagnostic changed source tensors or moments')
    return report
