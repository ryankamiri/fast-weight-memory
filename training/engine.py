"""Training and validation loops; fast-weight session state stays inside each call."""

from contextlib import nullcontext
from dataclasses import dataclass
import math
import os
import time
from typing import Callable

import torch

from data.retrieval import RetrievalDataset
from utils.precision import precision_context

from .config import (
    BridgeMemoryLossConfig,
    CausalLMLossConfig,
    LossConfig,
    TrainingConfig,
)
from architectures.ttcd.qwen.mlp import TTCDQwen3MLP
from architectures.taal.qwen.causal_lm import TaalQwen3ForCausalLM
from .optimization import clip_training_gradients
from .resume import UpdateBoundary
from .taal_timing import TaalKernelSampler, TaalMicrobatchTimer, print_taal_timing


@dataclass
class Progress:
    step: int = 0
    epoch: int = 0
    tokens_seen: int = 0
    examples_seen: int = 0
    supervised_tokens_seen: int = 0
    skipped_updates: int = 0
    nan_losses: int = 0
    nan_gradients: int = 0
    infinite_losses: int = 0
    infinite_gradients: int = 0

    def metrics(self):
        return {
            "train/step": self.step,
            "train/epoch": self.epoch,
            "train/tokens_seen": self.tokens_seen,
            "train/examples_seen": self.examples_seen,
            "train/supervised_tokens_seen": self.supervised_tokens_seen,
            "train/skipped_updates": self.skipped_updates,
            "train/nan_losses": self.nan_losses,
            "train/nan_gradients": self.nan_gradients,
            "train/infinite_losses": self.infinite_losses,
            "train/infinite_gradients": self.infinite_gradients,
        }


@dataclass
class Accumulation:
    batches: int = 0
    input_tokens: int = 0
    all_token_loss_sum: float = 0.0
    all_token_count: int = 0
    delayed_answer_loss_sum: float = 0.0
    delayed_answer_count: int = 0

    def add(self, output, batch, input_tokens):
        all_count = prediction_count(batch["labels"]) if "labels" in batch else 0
        delayed_count = prediction_count(batch["delayed_labels"]) if "delayed_labels" in batch else 0
        all_loss = getattr(output, "all_token_loss", None)
        delayed_loss = getattr(output, "delayed_answer_loss", None)
        # Small trainer test doubles expose only the historical scalar loss.
        if all_count and all_loss is None and delayed_count == 0:
            all_loss = output.loss
        if all_count and all_loss is None:
            raise ValueError("Model did not return all_token_loss")
        if delayed_count and delayed_loss is None:
            raise ValueError("Model did not return delayed_answer_loss")
        self.batches += 1
        self.input_tokens += input_tokens
        if all_count:
            self.all_token_loss_sum += all_loss.detach().item() * all_count
            self.all_token_count += all_count
        if delayed_count:
            self.delayed_answer_loss_sum += delayed_loss.detach().item() * delayed_count
            self.delayed_answer_count += delayed_count

    def metrics(self, prefix: str, loss_config: LossConfig) -> dict[str, float]:
        metrics = {}
        objective = 0.0
        active_terms = 0
        if self.all_token_count:
            loss = self.all_token_loss_sum / self.all_token_count
            metrics[f"{prefix}/all_token_loss"] = loss
            metrics[f"{prefix}/all_token_perplexity"] = perplexity(loss)
            objective += loss_config.all_tokens_weight * loss
            active_terms += int(loss_config.all_tokens_weight > 0)
        if self.delayed_answer_count:
            if not isinstance(loss_config, BridgeMemoryLossConfig):
                raise TypeError("Delayed-answer metrics require BridgeMemoryLossConfig")
            loss = self.delayed_answer_loss_sum / self.delayed_answer_count
            metrics[f"{prefix}/delayed_answer_loss"] = loss
            metrics[f"{prefix}/delayed_answer_perplexity"] = perplexity(loss)
            objective += loss_config.delayed_answer_weight * loss
            active_terms += int(loss_config.delayed_answer_weight > 0)
        if active_terms == 0:
            raise ValueError("Batch has no active next-token targets")
        metrics[f"{prefix}/loss"] = objective
        # This is a standard perplexity only when the objective has one mean-CE term.
        if active_terms == 1:
            metrics[f"{prefix}/perplexity"] = perplexity(objective)
        return metrics


@dataclass
class CandidateScores:
    correct: int = 0
    vocabulary_correct: int = 0
    target_log_probability_sum: float = 0.0
    reciprocal_rank_sum: float = 0.0
    count: int = 0

    def add(self, logits, candidates, targets):
        logits = logits.float()
        candidate_scores = logits.gather(1, candidates)
        choices = candidates.gather(1, candidate_scores.argmax(dim=1, keepdim=True)).squeeze(1)
        target_scores = logits.gather(1, targets[:, None]).squeeze(1)
        ranks = (logits > target_scores[:, None]).sum(dim=1) + 1
        self.correct += int((choices == targets).sum().item())
        self.vocabulary_correct += int((logits.argmax(dim=1) == targets).sum().item())
        self.target_log_probability_sum += float(
            (target_scores - torch.logsumexp(logits, dim=1)).sum().item()
        )
        self.reciprocal_rank_sum += float((1.0 / ranks.float()).sum().item())
        self.count += targets.shape[0]

    def metrics(self, prefix):
        return {
            f"{prefix}_candidate_accuracy": self.correct / self.count,
            f"{prefix}_vocabulary_top_1_accuracy": self.vocabulary_correct / self.count,
            f"{prefix}_mean_target_log_probability": self.target_log_probability_sum / self.count,
            f"{prefix}_mean_target_reciprocal_rank": self.reciprocal_rank_sum / self.count,
        }


def perplexity(loss: float) -> float:
    if math.isnan(loss):
        return math.nan
    return math.exp(loss) if loss < 700 else math.inf


def prediction_count(labels: torch.Tensor) -> int:
    # HF shifts the labels internally; position zero is never a prediction target.
    return int((labels[:, 1:] != -100).sum().item())


DIAGNOSTIC_FIELDS = {
    "candidate_token_ids", "target_token_ids", "conditions", "query_variants",
}


def move_batch(batch, device):
    return {
        name: value.to(device, non_blocking=True) if isinstance(value, torch.Tensor) else value
        for name, value in batch.items()
    }


def forward_batch(
    model,
    batch,
    loss_config: LossConfig,
    diagnostics=False,
    memory_read_scale: float | None = None,
):
    inputs = {name: value for name, value in batch.items() if name not in DIAGNOSTIC_FIELDS}
    if isinstance(model, TaalQwen3ForCausalLM) and memory_read_scale is not None:
        inputs["memory_read_scale"] = memory_read_scale
    if diagnostics and "candidate_token_ids" in batch:
        # The final input token is the answer; the preceding hidden state predicts it.
        inputs["logits_to_keep"] = 2
    if isinstance(loss_config, BridgeMemoryLossConfig):
        return model.forward_bridge_memory(
            **inputs,
            all_token_loss_weight=loss_config.all_tokens_weight,
            delayed_answer_loss_weight=loss_config.delayed_answer_weight,
            state=None,
            use_cache=False,
        )
    if not isinstance(loss_config, CausalLMLossConfig):
        raise TypeError(f"Unsupported loss config: {type(loss_config).__name__}")
    if isinstance(model, TaalQwen3ForCausalLM):
        inputs["eos_loss_weight"] = loss_config.eos_weight
    elif loss_config.eos_weight != 1.0:
        raise ValueError("EOS weighting currently requires the TaaL Qwen host")
    return model(**inputs, state=None, use_cache=False)


def build_scheduler(optimizer, config: TrainingConfig):
    warmup = config.scheduler.warmup_steps
    duration = config.scheduler.schedule_steps
    minimum = config.scheduler.final_lr / config.optimizer.lr

    def lr_multiplier(completed_steps):
        # LambdaLR configures the LR for the next optimizer update.
        step = completed_steps + 1
        if step <= warmup:
            return step / warmup
        fraction = min((step - warmup) / (duration - warmup), 1.0)
        return minimum + (1 - minimum) * 0.5 * (1 + math.cos(math.pi * fraction))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_multiplier)


@torch.no_grad()
def _validate_pass(
    model, dataloader, device: torch.device, should_stop,
    loss_config: LossConfig | None = None,
    memory_read_scale: float | None = None,
) -> dict[str, float] | None:
    loss_config = CausalLMLossConfig() if loss_config is None else loss_config
    was_training = model.training
    model.eval()
    totals = Accumulation()
    candidate_groups = {"all": CandidateScores()}
    records = 0
    try:
        for batch in dataloader:
            if should_stop():
                return None
            batch = move_batch(batch, device)
            B, S = batch["input_ids"].shape
            with precision_context(device, getattr(getattr(model, "config", None), "execution_precision", "bf16")):
                output = forward_batch(
                    model,
                    batch,
                    loss_config,
                    diagnostics=True,
                    memory_read_scale=memory_read_scale,
                )
            totals.add(output, batch, B * S)
            if "candidate_token_ids" in batch:
                answer_logits = output.logits[:, -2, :]
                candidates = batch["candidate_token_ids"]
                targets = batch["target_token_ids"]
                candidate_groups["all"].add(answer_logits, candidates, targets)
                for index, (condition, variant) in enumerate(zip(
                    batch["conditions"], batch["query_variants"],
                )):
                    name = f"{condition}_{variant}"
                    candidate_groups.setdefault(name, CandidateScores()).add(
                        answer_logits[index:index + 1],
                        candidates[index:index + 1],
                        targets[index:index + 1],
                    )
            records += B
            del output, batch
        if should_stop():
            return None  # Never select a best checkpoint from partial validation.
    finally:
        model.train(was_training)
    if totals.batches == 0:
        raise ValueError("Validation range has no records matching seq_len")
    metrics = totals.metrics("val", loss_config) | {"val/records": records}
    for name, scores in candidate_groups.items():
        if scores.count:
            metrics.update(scores.metrics(f"val/{name}"))
    return metrics


def validate(model, dataloader, device: torch.device, should_stop=lambda: False,
             read_scales=(1.0, 0.5, 0.0),
             loss_config: LossConfig | None = None) -> dict[str, float] | None:
    layers = [module for module in model.modules()
              if isinstance(module, TTCDQwen3MLP) and module.is_fast_weight_layer]
    previous = [module.fast_weight_read_scale for module in layers]
    try:
        # Standard validation/checkpoint selection always uses full-strength reads.
        for module in layers:
            module.fast_weight_read_scale = 1.0
        metrics = _validate_pass(
            model,
            dataloader,
            device,
            should_stop,
            loss_config,
            memory_read_scale=1.0,
        )
        has_memory_reads = bool(layers) or isinstance(model, TaalQwen3ForCausalLM)
        if metrics is None or not has_memory_reads:
            return metrics
        read_metric = (
            "memory_read"
            if isinstance(model, TaalQwen3ForCausalLM)
            else "fw_read"
        )

        losses = {1.0: metrics["val/loss"]}
        for scale in read_scales:
            if scale == 1.0:
                result = metrics
            else:
                for module in layers:
                    module.fast_weight_read_scale = scale
                result = _validate_pass(
                    model,
                    dataloader,
                    device,
                    should_stop,
                    loss_config,
                    memory_read_scale=scale,
                )
                if result is None:
                    return None
            losses[scale] = result["val/loss"]
            # At scale 1, result and metrics are the same dictionary. Iterate
            # over a snapshot while adding the explicit scale-suffixed view.
            for name, value in list(result.items()):
                if name != "val/records":
                    metrics[f"{name}_{read_metric}_scale_{scale:g}"] = value
        if 0.0 in losses:
            for scale, loss in losses.items():
                if scale != 0:
                    metrics[
                        f"val/{read_metric}_loss_improvement_scale_{scale:g}"
                    ] = losses[0.0] - loss
        return metrics
    finally:
        for module, scale in zip(layers, previous):
            module.fast_weight_read_scale = scale


def train_loop(
    model,
    train_loader,
    val_loader,
    optimizer,
    scheduler,
    config: TrainingConfig,
    device: torch.device,
    log: Callable[[dict], None],
    should_stop: Callable[[], bool],
    on_validation=None,
    progress: Progress | None = None,
    evaluate=None,
    boundary=None,
    on_update=None,
) -> Progress:
    """Repeat epochs until max_steps successful updates or an external stop."""
    progress = Progress() if progress is None else progress
    group = Accumulation()
    model.train()
    optimizer.zero_grad()
    trainable_parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not trainable_parameters:
        raise ValueError("Training requires at least one trainable parameter")
    group_started = time.perf_counter()
    last_validation_step = None
    timing_pending = os.environ.get("TAAL_TIMING_FIRST_BATCH") == "1"

    def evaluate_current_step():
        nonlocal last_validation_step
        if evaluate is None:
            metrics = validate(model, val_loader, device, should_stop,
                               config.validation.read_scales, config.loss)
        else:
            metrics = evaluate(model, progress, should_stop)
        if metrics is not None:
            log(progress.metrics() | metrics)
            if on_validation is not None:
                on_validation(model, progress, metrics)
            last_validation_step = progress.step

    # A walltime warning can interrupt validation after an update was committed.
    # Finish that checkpoint's probes before advancing; retrieval trace exports
    # resume completed examples, and checkpoint selection deduplicates saved steps.
    validation_due = (
        progress.step > 0
        and (progress.step % config.training.eval_every_steps == 0
             or progress.step in config.checkpoints.save_steps)
    )
    if validation_due and not should_stop():
        evaluate_current_step()

    while progress.step < config.training.max_steps and not should_stop():
        if boundary is not None:
            dataset = train_loader.dataset
            if dataset.cursor == len(dataset.rows):
                dataset.set_epoch(dataset.epoch + 1)
            progress.epoch = dataset.epoch
        else:
            train_loader.dataset.set_epoch(progress.epoch)
            progress.epoch += 1
        epoch_batches = 0

        if boundary is not None:
            # Worker seeds are unused with num_workers=0; iterator recreation must not advance RNG.
            loader_rng = train_loader.generator.get_state()
            batches = iter(train_loader)
            train_loader.generator.set_state(loader_rng)
        else:
            batches = iter(train_loader)
        for batch in batches:
            if should_stop():
                break
            epoch_batches += 1
            batch = move_batch(batch, device)
            B, S = batch["input_ids"].shape
            input_tokens = B * S
            progress.tokens_seen += input_tokens
            progress.examples_seen += B
            for name in ("labels", "delayed_labels"):
                if name in batch:
                    progress.supervised_tokens_seen += prediction_count(batch[name])

            timer = None
            sampler = None
            if timing_pending and isinstance(model, TaalQwen3ForCausalLM) and model.config.adapter_type == "memory":
                timer = TaalMicrobatchTimer(model, device, S)
                timing_pending = False
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)
                if os.environ.get("TAAL_KERNEL_SAMPLE") == "1":
                    sampler = TaalKernelSampler(
                        model, device,
                        f"output/timing/{os.environ.get('SLURM_JOB_ID', 'local')}/train-forward.json",
                    )
            with (
                timer if timer is not None else nullcontext(),
                sampler if sampler is not None else nullcontext(),
            ):
                with precision_context(device, getattr(getattr(model, "config", None), "execution_precision", "bf16")):
                    output = forward_batch(model, batch, config.loss)
                    loss = output.loss
                    if isinstance(config.loss, CausalLMLossConfig):
                        loss = config.loss.all_tokens_weight * loss
            if timer is not None:
                record = timer.forward_record()
                record["kernel_sample_instrumented"] = sampler is not None
                print_taal_timing(record)
            group.add(output, batch, input_tokens)
            # Do not retain the logits or returned fast-weight state across calls.
            del output, batch
            loss_value = loss.detach().item()
            if should_stop():
                del loss
                break
            # we have a nan in the loss
            if not math.isfinite(loss_value):
                progress.nan_losses += int(math.isnan(loss_value))
                progress.infinite_losses += int(math.isinf(loss_value))
                progress.skipped_updates += 1
                optimizer.zero_grad()
                group = Accumulation()
                del loss
                log(progress.metrics())
                group_started = time.perf_counter()
                if boundary is not None:
                    boundary.commit()
                continue

            # Match TTCD: average the microbatch gradients over this update.
            backward_started_at = time.perf_counter() if timer is not None else None
            # FP32 also covers backward matmuls; restoring TF32 immediately
            # after forward would silently weaken the precision ablation.
            backward_precision = nullcontext()
            if getattr(config.model, "execution_precision", "bf16") == "fp32":
                backward_precision = precision_context(device, "fp32")
            with backward_precision:
                (loss / config.training.gradient_accumulation_steps).backward()
            if backward_started_at is not None:
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                print_taal_timing({
                    "kind": "taal_first_microbatch_backward",
                    "backward_wall_s": round(time.perf_counter() - backward_started_at, 4),
                    "peak_allocated_gib": (
                        round(torch.cuda.max_memory_allocated(device) / 2**30, 3)
                        if device.type == "cuda" else None
                    ),
                    **timer.backward_record(),
                })
            del loss
            if should_stop():
                break
            if group.batches < config.training.gradient_accumulation_steps:
                # don't backprob yet
                continue

            clipping = clip_training_gradients(model, config)
            grad_norm = clipping.total_norm
            # we have a nan in the grad
            if not math.isfinite(grad_norm):
                progress.nan_gradients += int(math.isnan(grad_norm))
                progress.infinite_gradients += int(math.isinf(grad_norm))
                progress.skipped_updates += 1
                optimizer.zero_grad()
                group = Accumulation()
                log(progress.metrics())
                group_started = time.perf_counter()
                if boundary is not None:
                    boundary.commit()
                continue

            lr = optimizer.param_groups[0]["lr"]
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            progress.step += 1

            if progress.step % config.training.log_every_steps == 0:
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                metrics = progress.metrics() | group.metrics("train", config.loss) | {
                    "optimizer/lr": lr,
                    "optimizer/grad_norm": grad_norm,
                    "train/tokens_per_second": group.input_tokens / (time.perf_counter() - group_started),
                }
                metrics.update(clipping.metrics)
                if boundary is not None:
                    metrics["train/answer_nll"] = metrics["train/all_token_loss"]
                    metrics["train/answer_perplexity"] = metrics["train/all_token_perplexity"]
                if device.type == "cuda":
                    metrics["gpu/peak_memory_gib"] = torch.cuda.max_memory_allocated(device) / 2**30
                log(metrics)
            group = Accumulation()
            if boundary is not None:
                boundary.commit()
            if on_update is not None:
                on_update(model, progress)

            # A requested checkpoint also needs complete validation, even between
            # regular probes (for example the shared first 64 acquisition updates).
            validation_due = (
                progress.step % config.training.eval_every_steps == 0
                or progress.step in config.checkpoints.save_steps
            )
            if validation_due and not should_stop():
                evaluate_current_step()
            group_started = time.perf_counter()
            if progress.step >= config.training.max_steps:
                break

        if epoch_batches == 0 and not should_stop():
            raise ValueError("Training range has no records matching seq_len")

    # A partial accumulation group is discarded, never applied on shutdown.
    optimizer.zero_grad()
    if config.training.eval_at_end and last_validation_step != progress.step and not should_stop():
        evaluate_current_step()
    return progress


def train(
    model, train_loader, val_loader, optimizer, scheduler, config, device,
    log, should_stop, on_validation=None, progress=None, evaluate=None, on_update=None,
):
    progress = Progress() if progress is None else progress
    boundary = None
    if isinstance(train_loader.dataset, RetrievalDataset):
        boundary = UpdateBoundary(train_loader, progress)
    try:
        return train_loop(
            model, train_loader, val_loader, optimizer, scheduler, config, device,
            log, should_stop, on_validation, progress, evaluate, boundary, on_update,
        )
    finally:
        optimizer.zero_grad()
        if boundary is not None:
            # No partial gradients are saved: replay the unfinished group from its RNG/cursor.
            boundary.rewind()
