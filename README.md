# Fast-Weight Memory

**Persistent neural memory for language models with bounded context.**

Fast-Weight Memory explores how a pretrained language model can continue learning
within a conversation without retaining an ever-growing KV cache. The model uses
a sliding context window as working memory and carries a fixed-size learned state
between blocks as long-term memory.

The project currently extends dense Qwen3 models with two memory architectures:

- **TTCD** learns temporary fast weights from the difference between a
  longer-context teacher and a shorter-context student.
- **TaaL** adds a Titans-style neural-memory module to each decoder layer and
  updates that memory online from the incoming sequence.

Both architectures are built around the same goal: information that leaves the
KV cache should still be able to affect later predictions.

## How it works

```text
incoming tokens
      │
      ▼
bounded sliding-window KV cache ─── exact recent context
      │
      ▼
Qwen3 decoder + persistent memory ── compressed state across windows
      │
      ▼
next-token prediction
```

The KV cache remains the model's precise working memory. The added memory state
is bounded independently of conversation length and is updated as the sequence
is processed.

| Architecture | Memory state | Write mechanism | Read mechanism |
| --- | --- | --- | --- |
| **TTCD** | Fast MLP weights at selected decoder layers | Teacher-student hidden-state corrections are accumulated and committed in chunks | The fast-weight output is added to the student representation |
| **TaaL** | A neural-memory MLP at each decoder layer | Reconstruction surprise drives learned updates with momentum and forgetting | The current hidden state queries memory and receives a residual correction |

## Installation

The project uses [uv](https://docs.astral.sh/uv/) for dependency management.

```bash
git clone https://github.com/ryankamiri/fast-weight-memory.git
cd fast-weight-memory
uv sync --frozen
```

Authenticate with Hugging Face and Weights & Biases when training:

```bash
uv run hf auth login
uv run wandb login
```

## Training

All training recipes use the same typed entry point. The `model.architecture`
field in each YAML file selects TTCD or TaaL.

### Continual pretraining

[ProLong](https://huggingface.co/datasets/ryankamiri/prolong-qwen) provides
natural long-form sequences for ordinary next-token continual pretraining.

```bash
uv run --frozen --no-dev torchrun --standalone --nproc-per-node=1 \
  -m training.train \
  --config training/configs/ttcd/qwen3_0_6b.yaml
```

### Configuration

Architecture-specific recipes live in:

- `training/configs/ttcd/`
- `training/configs/taal/`

Each recipe configures the base model, memory geometry, dataset, loss,
optimization, validation ablations, checkpointing, and experiment tracking.
Checkpoints are written to `checkpoints/<wandb-run-id>/{best,final}`.

### Modal execution

Explorer continues to use the launchers under `training/sbatch/`. Modal runs
the same trainer and evaluation code on one A100 40 GB per active stage, with
2 physical CPUs and 32 GiB host RAM. Install the optional client and authenticate:

```bash
uv sync --frozen --group cloud
uv run --group cloud modal token new
uv run --group cloud python -m scripts.modal_setup --wandb
```

Setup uploads the existing `data/single_fact` bundle, verifies its hashes, and
creates dataset, artifact, and model-cache volumes. It starts no compute.
`--wandb` creates a named Modal secret from the local W&B login; credentials
and generated data are excluded from the source image.

Once billing is enabled, run the existing single-fact pipeline:

```bash
uv run --group cloud modal run --detach -m scripts.modal_training \
  --run-name single-fact-modal-run1 --suite single-fact \
  --hours 4 --attempts 2 --launch
```

Use `--suite fp32` for matched FP32 acquisition followed by its precision audit.
Omit `--detach` to stay attached; closing an attached client can terminate its
run. With `--detach`, the cloud coordinator owns the dependent stages, so the
laptop can disconnect after the coordinator starts. Omitting `--launch` prints
the plan without invoking the workers, though Modal still initializes the app.

Modal training saves a complete recovery checkpoint every 32 optimizer updates,
including optimizer, scheduler, RNG and data position. A restarted worker resumes
the newest valid snapshot; at most 31 unsaved updates may be repeated. Attempts
are capped, ordinary training errors stop the run, and partial training cannot
release dependent evaluations. Traces, predictions, logs and checkpoints persist
in `taal-runs`; input versions and code hashes are recorded. The example allows
up to 32 GPU-hours across four stages and their retries, plus startup/shutdown
overhead. This is a runtime bound, not a dollar spending limit.

Attached/detached restart checks use a separate CPU-only function:

```bash
uv run --group cloud modal run -m scripts.modal_lifecycle_check --name attached-check
uv run --group cloud modal run --detach -m scripts.modal_lifecycle_check \
  --name detached-check --seconds 45
```

The check deliberately fails after saving step 3 and must resume at step 4.
This tests durable restart behavior, not an actual provider preemption event.
Receipts are saved under `taal-runs:/lifecycle-checks/`. Use a new descriptive
name for a new run; an existing name belongs to its original inputs and calls.

Download a completed run without allocating compute:

```bash
uv run --group cloud modal volume get taal-runs /output/single-fact-modal-run1 output/
uv run --group cloud modal volume get taal-runs /checkpoints/single-fact-modal-run1-acquisition checkpoints/
```

## Datasets

The two training datasets answer different research questions:

| Dataset | Purpose | Objective |
| --- | --- | --- |
| [ProLong](https://huggingface.co/datasets/ryankamiri/prolong-qwen) | Train memory-augmented models on natural long-form text | Next-token prediction over the sequence |
| [Bridge memory](https://huggingface.co/datasets/ryankamiri/ttcd-bridge-memory) | Isolate recall after information leaves the KV cache | Delayed-answer prediction under visible, bridge, and no-bridge conditions |

Rebuild the Qwen-tokenized ProLong dataset with:

```bash
uv run python -m scripts.prepare_prolong \
  --repo-id ryankamiri/prolong-qwen
```

Generate a bridge-memory configuration with custom window geometry:

```bash
uv run python -m scripts.prepare_ttcd_bridge \
  --teacher-window-size 4096 \
  --student-window-size 2048 \
  --chunk-size 1024
```

This creates a Hugging Face dataset configuration named
`t4096-s2048-c1024`. The geometry controls where facts, bridge mentions, and
queries appear; the resulting records can be used by either memory architecture.

## Evaluation

### CoNAM paper

[Replay the paper results](evaluation/conam/README.md) from the local archive
of predictions, write traces and training receipts. This runs on CPU without
starting inference or contacting any cloud service.

```bash
python -m evaluation.conam.reproduce
```

### Historical LongMemEval and bridge-memory experiments

The historical evaluation suite supports:

- LongMemEval generation and grading;
- full-attention and sliding-window Qwen baselines;
- memory-on, half-strength, and memory-ablated comparisons;
- OpenAI or [Jev](https://docs.typesafe.ai/introduction) judging; and
- resumable prediction and offline judging passes.

Set the relevant judge key in `.env` using `.env.example` as a template:

```bash
OPENAI_API_KEY=...
TYPESAFE_API_KEY=...
```

Prepare LongMemEval:

```bash
uv run python -m scripts.prepare_longmemeval --variant oracle --upload
```

Example Explorer submissions:

```bash
mkdir -p logs
sbatch evaluation/legacy/sbatch/ttcd/fs_qwen_eval_full.sbatch checkpoints/FULL_RUN/best
sbatch evaluation/legacy/sbatch/ttcd/fs_qwen_eval_swa.sbatch checkpoints/SWA_RUN/best
sbatch evaluation/legacy/sbatch/ttcd/fs_qwen_eval_fw_swa.sbatch checkpoints/TTCD_RUN/best
```

Predictions and judgments are written under `output/longmemeval/`. Saved
predictions can be graded again without rerunning generation.

## Research status

This repository is an active research prototype, not a production memory system.
TTCD established useful memory-dependent computation in some settings, but did
not reliably recover completely evicted evidence. TaaL is under evaluation for
online memory updates in bounded-context models.

The central evaluation standard is stricter than aggregate language-model loss:
a memory architecture should improve later predictions over the same checkpoint
with memory reads disabled, especially after the relevant K/V state has left the
working-memory window.

## Repository layout

```text
architectures/
  shared/       Shared bounded-cache and convolution components
  ttcd/         Teacher-student fast-weight architecture
  titans/       Online neural-memory implementation
  taal/         Titans-as-a-Layer Qwen integration
training/       Typed configs, dataloaders, trainer, and Slurm launchers
evaluation/
  conam/        Offline paper metrics, verification and plots
  shared/       Benchmark runners and official scorers
  taal/         Training and trace dependencies
  legacy/       Historical experiments, configs and Slurm launchers
scripts/        Data preparation, training and evaluation runners
  legacy/       Historical experiments isolated from CoNAM inference
tests/          Architecture, state, training, and evaluation tests
throwaways/     Vibe-coded, disposable research prototypes
```

The [CoNAM code guide](scripts/README.md) traces the frozen model from passage
encoding to answer generation and locates the earlier Qwen pilots.
