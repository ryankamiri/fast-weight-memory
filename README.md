# Fast-Weight Memory

**Persistent neural memory for language models with bounded context.**

Fast-Weight Memory explores how a pretrained language model can continue learning
within a conversation without retaining an ever-growing KV cache. CoNAM processes
passages in blocks and carries a fixed-size neural memory between them.

The project extends dense Qwen3 models with three memory architectures:

- **CoNAM** learns to retrieve associations from neural weights after the
  original passage KV cache has been discarded.
- **TTCD** learns temporary fast weights from the difference between a
  longer-context teacher and a shorter-context student.
- **TaaL** adds a Titans-style neural-memory module to each decoder layer and
  updates that memory online from the incoming sequence.

All three aim to preserve information after it leaves the KV cache.

## How CoNAM works

```text
passage block → update each layer's memory → discard the block's KV cache
                         ↓
question → query the updated memory → decode the answer
```

CoNAM retains the updated weights across blocks. The older TTCD and TaaL
experiments also used sliding-window attention.

| Architecture | Memory state | Write mechanism | Read mechanism |
| --- | --- | --- | --- |
| **CoNAM** | One multi-head memory per layer | Blockwise dot-product updates with learned strengths and momentum | Query-dependent changes in memory feed attention and a vocabulary decoder |
| **TTCD** | Fast MLP weights at selected decoder layers | Teacher-student hidden-state corrections are accumulated and committed in chunks | The fast-weight output is added to the student representation |
| **TaaL** | A neural-memory MLP at each decoder layer | Reconstruction surprise drives learned updates with momentum and forgetting | The current hidden state queries memory and receives a residual correction |

## Installation

The project uses [uv](https://docs.astral.sh/uv/) for dependency management.

```bash
git clone https://github.com/ryankamiri/fast-weight-memory.git
cd fast-weight-memory
uv sync --frozen
```

## Training

### CoNAM

[Reproduce the training curricula](training/conam/README.md) for RULER-F-17408
and BABILong-ObjectSlow-2736. Each recipe fixes the data, batch order, stage
boundaries and optimizer transitions. Start with a four-update CPU example
that uses a tiny random model and synthetic inputs.

```bash
uv run --frozen python -m training.conam.train example --output checkpoints/example
```

Preview either schedule with `python -m training.conam.train ruler --plan` or
replace `ruler` with `babilong`. After preparing the [source files](data/conam/README.md)
and [pretrained weights](training/conam/README.md), one command builds missing
datasets, verifies every scheduled batch and trains the chosen specialist.

```bash
python -m training.conam.train ruler --sources datasets/inputs --stories datasets/stories --output checkpoints/ruler
```

### TTCD and earlier TaaL experiments

The original trainer loads typed configs for TTCD and TaaL. This example uses
[ProLong](https://huggingface.co/datasets/ryankamiri/prolong-qwen) for TTCD.
Configure Hugging Face and Weights & Biases as needed for this trainer.

```bash
uv run --frozen torchrun --standalone --nproc-per-node=1 \
  -m training.train --config training/configs/ttcd/example.yaml
```

Historical recipes and site-specific Slurm jobs are kept locally.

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
data/conam/     Frozen dataset reconstruction and source hashes
training/       CoNAM curricula, trainer and portable Slurm launcher
evaluation/
  conam/        Offline paper metrics, verification and plots
  shared/       Benchmark runners and official scorers
  taal/         Training and trace dependencies
  legacy/       Historical experiments, configs and Slurm launchers
tests/          Architecture, state, training, and evaluation tests
```
