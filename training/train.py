import argparse
import hashlib
import math
from dataclasses import asdict
import os
from pathlib import Path
import signal
from threading import Event
import time

from huggingface_hub import HfApi
import torch
from transformers import AutoTokenizer, Qwen3Config
import wandb

from architectures.ttcd.qwen.causal_lm import TTCDQwen3ForCausalLM
from architectures.ttcd.qwen.configuration import TTCDQwen3Config
from architectures.taal.qwen.causal_lm import TaalQwen3ForCausalLM
from architectures.taal.qwen.configuration import TaalQwen3Config
from data.dataloader import create_dataloader
from evaluation.storage import append_result
from utils.seed import seed_everything
from .config import CausalLMDataConfig, TaalModelConfig, TrainingConfig, TTCDModelConfig, load_config
from .engine import Progress, build_scheduler, reached_validation_target, train
from .optimization import build_optimizer
from .checkpoints import ModelCheckpoints
from .resume import TrainingState
from evaluation.taal.training_trace import export_training_traces


def trainable_fingerprint(model):
    digest = hashlib.sha256()
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            digest.update(name.encode())
            digest.update(parameter.detach().cpu().contiguous().view(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def verify_loading(model, loading_info):
    allowed_missing = set()
    if isinstance(model.config, TTCDQwen3Config):
        for index in model.config.fast_weight_layers:
            mlp = model.model.layers[index].mlp
            for name in ("W_proj", "beta_proj", "teacher_conv", "student_conv"):
                value = getattr(mlp, name, None)
                if value is not None:
                    suffix = f"{name}.weight" if isinstance(value, torch.nn.Conv1d) else name
                    allowed_missing.add(f"model.layers.{index}.mlp.{suffix}")
    elif isinstance(model.config, TaalQwen3Config):
        allowed_missing = {
            name for name, _ in model.named_parameters() if ".taal." in name or ".lora_" in name
        }
    else:
        raise TypeError(f"Unsupported model type: {type(model).__name__}")
    unexpected_missing = set(loading_info.get("missing_keys", [])) - allowed_missing
    errors = {
        "missing_base_weights": sorted(unexpected_missing),
        "unexpected_keys": loading_info.get("unexpected_keys", []),
        "mismatched_keys": loading_info.get("mismatched_keys", []),
        "error_msgs": loading_info.get("error_msgs", []),
    }
    if any(errors.values()):
        raise ValueError(f"Pretrained weight loading failed verification: {errors}")
    if isinstance(model.config, TaalQwen3Config):
        missing = set(loading_info.get("missing_keys", []))
        added_gates = {
            name: parameter
            for name, parameter in model.named_parameters()
            if name in missing and name.endswith(".taal.residual_gate")
        }
        invalid_gates = [
            name for name, parameter in added_gates.items()
            if parameter.detach().item() != 0.0
        ]
        if invalid_gates:
            raise ValueError(f"New TaaL residual gates must initialize to zero: {invalid_gates}")
        if added_gates:
            print(
                f"Verified TaaL initialization: {len(added_gates)} added residual gates are zero.",
                flush=True,
            )
    print(f"Loaded Qwen weights; initialized {len(loading_info.get('missing_keys', []))} added tensors.", flush=True)


def load_model(config: TrainingConfig, resume_from=None):
    settings = config.model
    if resume_from is not None:
        return load_initial_checkpoint(config, resume_from)
    if config.training.initialize_from_checkpoint is not None:
        return load_initial_checkpoint(config)
    base = Qwen3Config.from_pretrained(settings.model_id, revision=settings.revision)
    overrides = asdict(settings)
    for name in ("model_id", "revision"):
        overrides.pop(name)
    if isinstance(settings, TTCDModelConfig):
        overrides["lr"] = overrides.pop("fast_weight_lr")
        model_config = TTCDQwen3Config.from_dict(base.to_dict() | overrides)
        model_type = TTCDQwen3ForCausalLM
    elif isinstance(settings, TaalModelConfig):
        model_config = TaalQwen3Config.from_dict(base.to_dict() | overrides)
        model_type = TaalQwen3ForCausalLM
    else:
        raise TypeError(f"Unsupported model config: {type(settings).__name__}")
    model, loading_info = model_type.from_pretrained(
        settings.model_id, revision=settings.revision, config=model_config,
        dtype=torch.float32, attn_implementation="sdpa", output_loading_info=True,
    )
    verify_loading(model, loading_info)
    model.config._name_or_path = settings.model_id
    if config.training.gradient_checkpointing:
        model.gradient_checkpointing_enable({"use_reentrant": False})
    return model


def load_initial_checkpoint(config: TrainingConfig, source=None):
    """Warm-start learned weights, with a fresh optimizer and no gate reset.

    Only the explicitly configured fresh-write clipping threshold may differ
    from the saved memory architecture. This prevents accidentally changing
    the KV window, memory cadence or normalization while continuing training.
    """
    source = Path(source or config.training.initialize_from_checkpoint)
    if not source.is_dir():
        raise FileNotFoundError(source)
    saved = TaalQwen3Config.from_pretrained(source, local_files_only=True)
    add_lora = saved.lora_rank == 0 and config.model.lora_rank > 0
    if add_lora and config.training.trainable_parameters != "taal_lora":
        raise ValueError("Adding LoRA requires the explicit taal_lora training scope")
    for name, value in asdict(config.model).items():
        if name in ("model_id", "revision", "memory_max_write_grad_norm"):
            continue
        if add_lora and name in ("lora_rank", "lora_alpha"):
            continue
        if getattr(saved, name) != value:
            raise ValueError(f"Checkpoint initialization changes {name}: {getattr(saved, name)!r} -> {value!r}")
    saved.memory_max_write_grad_norm = config.model.memory_max_write_grad_norm
    if add_lora:
        saved.lora_rank = config.model.lora_rank
        saved.lora_alpha = config.model.lora_alpha
    model, loading = TaalQwen3ForCausalLM.from_pretrained(
        source, config=saved, dtype=torch.float32, attn_implementation="sdpa",
        output_loading_info=True, local_files_only=True,
    )
    if add_lora:
        expected = {name for name, _ in model.named_parameters() if name.endswith(("lora_A", "lora_B"))}
        if set(loading.get("missing_keys", [])) != expected:
            raise ValueError("Warm LoRA load did not have exactly the new adapter keys missing")
        if any(torch.count_nonzero(p) for name, p in model.named_parameters() if name.endswith("lora_B")):
            raise ValueError("Warm LoRA must start with zero output")
        loading = dict(loading, missing_keys=[])
    errors = {name: loading.get(name) for name in (
        "missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs",
    ) if loading.get(name)}
    if errors:
        raise ValueError(f"Initial checkpoint did not load exactly: {errors}")
    if config.training.gradient_checkpointing:
        model.gradient_checkpointing_enable({"use_reentrant": False})
    model.config._name_or_path = config.model.model_id
    print(f"Loaded learned weights from {source}; gates preserved.", flush=True)
    return model


def configure_trainable_parameters(model, scope: str):
    """Select optimizer parameters without changing the serialized architecture."""
    if scope == "all":
        for parameter in model.parameters():
            parameter.requires_grad_(True)
    elif scope == "ttcd_only":
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        for index in model.config.fast_weight_layers:
            mlp = model.model.layers[index].mlp
            for name in ("W_proj", "beta_proj", "teacher_conv", "student_conv"):
                value = getattr(mlp, name, None)
                if isinstance(value, torch.nn.Parameter):
                    value.requires_grad_(True)
                elif isinstance(value, torch.nn.Module):
                    for parameter in value.parameters():
                        parameter.requires_grad_(True)
    elif scope in ("taal_only", "taal_lora"):
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        for name, parameter in model.named_parameters():
            if ".taal." in name or (scope == "taal_lora" and ".lora_" in name):
                parameter.requires_grad_(True)
    else:
        raise ValueError(f"Unsupported trainable parameter scope: {scope}")
    if scope == "taal_lora" and not any(".lora_" in name for name, _ in model.named_parameters()):
        raise ValueError("taal_lora training requires a positive lora_rank")
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not parameters:
        raise ValueError("No trainable parameters remain after applying the parameter scope")
    trainable = sum(parameter.numel() for parameter in parameters)
    total = sum(parameter.numel() for parameter in model.parameters())
    print(f"Trainable parameters: {trainable:,} / {total:,} ({100 * trainable / total:.4f}%).", flush=True)
    return parameters


@torch.no_grad()
def initialize_taal_gates(model, effective_gate: float | None) -> None:
    """Set only the gate ablation's starting value, before optimization."""
    if effective_gate is None:
        return
    raw_gate = math.atanh(effective_gate)
    for layer in model.model.layers:
        layer.taal.residual_gate.fill_(raw_gate)


def main():
    wandb_mode = os.environ.get("WANDB_MODE", "online")
    if wandb_mode not in ("online", "offline", "disabled"):
        raise ValueError("WANDB_MODE must be online, offline, or disabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="training/configs/ttcd/example.yaml")
    parser.add_argument("--resume", type=Path, help="Trusted local full training checkpoint")
    parser.add_argument("--recovery-every-steps", type=int, default=0)
    parser.add_argument("--recovery-every-seconds", type=float, default=0)
    parser.add_argument("--checkpoint-retention", choices=("snapshots", "rolling"), default="snapshots")
    parser.add_argument("--checkpoint-sync-dir", type=Path)
    parser.add_argument("--checkpoint-modal-volume", help="Commit complete checkpoints to this mounted Modal Volume")
    parser.add_argument("--probe-policy", choices=("recipe", "end-only"), default="recipe",
                        help="Suppress periodic probes without changing the resumable recipe; final eval follows eval_at_end")
    parser.add_argument("--stop-after-step", type=int, help="Pause after a retained checkpoint without changing the recipe or LR schedule")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.checkpoint_retention == "rolling" and args.recovery_every_steps == 0:
        args.recovery_every_steps = 50
    if args.stop_after_step is not None:
        if args.probe_policy != "recipe":
            raise ValueError("Segment boundary requires its recipe validation")
        if not 1 <= args.stop_after_step <= config.training.max_steps or args.stop_after_step not in config.checkpoints.save_steps:
            raise ValueError("Segment stop must name a retained checkpoint within max_steps")

    if args.recovery_every_steps < 0 or not math.isfinite(args.recovery_every_seconds) or args.recovery_every_seconds < 0:
        raise ValueError("Recovery checkpoint intervals must be finite and nonnegative")
    if (args.recovery_every_steps or args.recovery_every_seconds or args.checkpoint_modal_volume) and not config.checkpoints.save_training_state:
        raise ValueError("Recovery checkpoints require complete trainer state")
    if args.resume is not None:
        if not config.checkpoints.save_training_state:
            raise ValueError("Resume requires full checkpoint support")

        # A continuation may itself span allocations. Resume its optimizer/data/RNG
        # state, rather than reloading its original parent and restarting training.
        # TrainingState.restore still requires the identical warm-start recipe.

        if not (args.resume / "trainer_state.pt").is_file():
            raise ValueError("Resume requires trainer_state.pt; a weights-only checkpoint is a warm start")

    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise ValueError("Only one GPU is supported; distributed training is not implemented")
    if not torch.cuda.is_available():
        raise RuntimeError("This training command requires a CUDA GPU")
    
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
    torch.cuda.set_device(device)
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("This training recipe requires BF16 support")
    seed_everything(config.training.seed)

    # This pilot pins both revisions; only absent revisions need Hub lookups.
    split_data = isinstance(config.data, CausalLMDataConfig) and bool(config.data.split_files)
    local_dataset = config.data.dataset_id.endswith(".jsonl") or split_data
    if config.model.revision is None or (config.data.revision is None and not local_dataset):
        api = HfApi()
        if config.model.revision is None:
            config.model.revision = api.model_info(config.model.model_id).sha
        if config.data.revision is None and not local_dataset:
            config.data.revision = api.dataset_info(config.data.dataset_id).sha
    model = load_model(config, args.resume).to(device)
    if args.resume is None:
        initialize_taal_gates(model, config.training.initial_taal_gate)
    configure_trainable_parameters(
        model, config.training.trainable_parameters,
    )
    if split_data:
        precision = getattr(config.model, "execution_precision", "bf16")
        print(f"RETRIEVAL_INITIAL_STATE precision={precision} "
              f"trainable_sha256={trainable_fingerprint(model)} resume={args.resume}", flush=True)
    optimizer = build_optimizer(model, config)
    scheduler = build_scheduler(optimizer, config)
    train_loader = create_dataloader(
        config.data, config.data.train, config.loss,
        shuffle=True, seed=config.training.seed,
    )
    val_loader = create_dataloader(
        config.data, config.data.val, config.loss,
        shuffle=False, seed=config.training.seed,
    )

    stop = Event()

    def request_stop(signum, frame):
        if stop.is_set():
            return
        print("Stop requested. Skipping final validation and saving the final model at the next safe boundary.", flush=True)
        stop.set()

    slurm_job_id = os.environ.get("SLURM_JOB_ID")
    if slurm_job_id:
        run_name = config.wandb.name or config.wandb.project
        config.wandb.name = f"{run_name}-{slurm_job_id}"

    print(f"Training on {torch.cuda.get_device_name(device)} for up to {config.training.max_steps} optimizer updates.", flush=True)
    
    with wandb.init(**asdict(config.wandb), config=config.to_dict(), mode=wandb_mode) as run:
        # Install after W&B initialization so its setup cannot replace our
        # pre-walltime stop handler.
        signal.signal(signal.SIGINT, request_stop)
        signal.signal(signal.SIGTERM, request_stop)
        run.define_metric("train/step")
        run.define_metric("*", step_metric="train/step")

        def log(metrics):
            run.log(metrics)
            print(" | ".join(f"{key}={value:.6g}" for key, value in metrics.items()), flush=True)
            metrics_path = os.environ.get("FWM_TRAINING_METRICS")
            if metrics_path:
                path = Path(metrics_path)
                path.parent.mkdir(parents=True, exist_ok=True)
                record = {"timestamp_unix": time.time(), "metrics": metrics}
                if hasattr(train_loader.dataset, "state_dict"):
                    record["data_state"] = train_loader.dataset.state_dict()
                append_result(path, record)

        checkpoint_run_id = os.environ.get("CHECKPOINT_RUN_ID") or run.id
        training_state = None
        if config.checkpoints.save_training_state:
            training_state = TrainingState(optimizer, scheduler, train_loader)
        checkpoints = ModelCheckpoints(config, checkpoint_run_id, training_state,
                                      sync_directory=args.checkpoint_sync_dir, retention=args.checkpoint_retention,
                                      recovery_every_steps=args.recovery_every_steps,
                                      recovery_every_seconds=args.recovery_every_seconds,
                                      modal_volume=args.checkpoint_modal_volume)
        print(f"Checkpoint directory: {checkpoints.directory}", flush=True)
        progress = Progress()
        evaluate = None
        if getattr(config.validation, "probe_families", 0):
            try:
                from .legacy.retrieval_validation import RetrievalValidation
            except ModuleNotFoundError as exc:
                if not exc.name.startswith("training.legacy"):
                    raise
                raise RuntimeError("Retrieval probes require the local training/legacy archive") from exc

            tokenizer = AutoTokenizer.from_pretrained(config.model.model_id, revision=config.model.revision)
            evaluate = RetrievalValidation(config, tokenizer, checkpoints.directory)
            checkpoints.tokenizer = tokenizer
        if args.resume is not None:
            training_state.restore(args.resume, config, model, progress, checkpoints)
            if args.stop_after_step is not None and progress.step > args.stop_after_step:
                raise ValueError("Resume checkpoint has passed the requested segment boundary")
            print(f"Resumed optimizer step {progress.step}, epoch {train_loader.dataset.epoch}, cursor {train_loader.dataset.cursor}.", flush=True)
        checkpoints.directory.mkdir(parents=True, exist_ok=True)
        append_result(checkpoints.directory / "execution-policy.jsonl", {
            "timestamp_unix": time.time(), "probe_policy": args.probe_policy,
            "resume": str(args.resume) if args.resume is not None else None,
            "starting_step": progress.step,
            "recipe_eval_at_end": config.training.eval_at_end,
            "recipe_eval_every_steps": config.training.eval_every_steps,
        })
        reason = "exception"
        converged = False
        segment_complete = False
        failed = False

        def on_validation(model, progress, metrics):
            nonlocal converged, segment_complete
            checkpoints.on_validation(model, progress, metrics)
            if progress.step == args.stop_after_step:
                segment_complete = True
                print(f"Epoch audit boundary reached at optimizer step {progress.step}.", flush=True)
                stop.set()
            if reached_validation_target(metrics, config.training):
                converged = True
                print(f"Validation target reached at optimizer step {progress.step}.", flush=True)
                stop.set()

        try:
            if (args.recovery_every_steps or args.recovery_every_seconds) and args.resume is None:
                name = "current" if checkpoints.retention == "rolling" else "recovery"
                checkpoints.save(model, progress, name, reason="initial recovery")
            train(
                model, train_loader, val_loader, optimizer, scheduler, config, device, log,
                stop.is_set, on_validation=on_validation, progress=progress, evaluate=evaluate,
                on_update=checkpoints.on_update, training_state=training_state,
                before_validation=checkpoints.before_validation, probe_policy=args.probe_policy,
            )
            reason = "signal" if stop.is_set() else "completed"
        except BaseException:
            failed = True
            raise
        finally:
            if converged:
                reason = "target_reached"
            elif segment_complete:
                reason = "epoch_boundary"
            elif stop.is_set():
                reason = "signal"
            final_saved = False
            try:
                if failed and config.checkpoints.save_training_state:
                    receipt = checkpoints.save_after_failure(model, progress)
                    print(f"Failure recovery saved step {receipt['recovered_step']}; "
                          f"latest_complete_in_memory={receipt['saved_latest_in_memory']}.", flush=True)
                else:
                    checkpoints.save_final(model, progress, reason)
                    final_saved = config.checkpoints.save_final
            except Exception as error:
                if not failed and reason != "exception" and not stop.is_set():
                    raise
                print(f"Final model save failed: {error}", flush=True)
            if config.training.save_traces and not split_data and final_saved and progress.step > 0 and reason != "exception":
                export_training_traces(model, config, checkpoints.directory, progress)


if __name__ == "__main__":
    main()
