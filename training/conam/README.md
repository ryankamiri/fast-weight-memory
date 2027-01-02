# Reproducing CoNAM training

Run these commands from the repository root in the locked environment
(`uv sync --frozen`, then `source .venv/bin/activate`). No research scripts,
cluster services or experiment tracking accounts are required.

## Inspect the stages or try the trainer locally

```bash
python -m training.conam.train ruler --plan
python -m training.conam.train babilong --plan
python -m training.conam.train example --output checkpoints/example
```

The first two commands print the stages, update counts and optimizer resets
without reading any external assets. The example trains a tiny random Qwen3
model on synthetic data for four CPU updates. Each training run writes its
recipe and one checkpoint per completed stage to a new directory. The
checkpoints contain the trained parameters, separate decoder and AdamW state.
The frozen backbone and deterministic codebook are rebuilt on load.
To [answer questions](../../README.md#try-it-on-cpu), retain the run's
`recipe.json` and final stage checkpoint together. The reader loads the
separately optimized decoder and checks the stage and recipe identity.

## Train one specialist

Prepare the [source inventory](../../data/conam/README.md#external-inputs)
under `datasets/inputs/` and the five BABILong JSON files under `datasets/stories/`. Include
the pinned [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca)
`config.json` and `model.safetensors` beside `datasets/inputs/146_qwen3/tokenizer.json`
or pass their directory with `--model`. Keep these external inputs outside
Git. The trainer checks both model hashes before loading. The full runs use
one device (default `cuda`), float32 and SDPA.

Choose one command. Neither specialist needs the other's trained weights.

```bash
python -m training.conam.train ruler --sources datasets/inputs --stories datasets/stories --output checkpoints/ruler
python -m training.conam.train babilong --sources datasets/inputs --stories datasets/stories --output checkpoints/babilong
```

On first use the shared builder regenerates both curricula and the locked
evaluation data, so **both source sets are needed for a rebuild**. It writes
`datasets/conam-replay` only after all hashes match. Subsequent runs reuse
that tree and verify the selected training files and batches. To use an
existing tree, pass `--data PATH` and `--model PATH` instead of the two
source arguments. An existing directory with missing or changed data fails
verification. The trainer never downloads files or starts a cluster job.

## Verify the original curricula without training

Replace `--output ...` with `--verify-only`. This takes no model weights or GPU.

```bash
for task in ruler babilong; do
  python -m training.conam.train "$task" --sources datasets/inputs --stories datasets/stories --verify-only
done
```

The verifier checks the recipe, source hashes, optimizer offsets and a digest
of every stage's **ordered batches**. Each update contributes its passage token
IDs, question IDs, answer IDs and any target positions. The digest preserves
batch boundaries and order. [reference.json](reference.json) records the
digests checked against the original study selectors and training logs.
Gate decisions and actual early stops are fixed so a new training run sees
the same examples even if its validation scores differ. For example, stage 13
of RULER uses one key for the first 216 updates and two for the remaining
1,080. Stage 14 replays a single-key passage every fifth update. The original
run first trained on four-key compounds in stage 16.

Optionally add `--checkpoints /path/to/frozen-234` to verify the original
`RULER-F-17408.pt` or `BABILong-ObjectSlow-2736.pt` by file hash, embedded
training contract, and the final learning rates and step counters of all six
AdamW groups. These files are only needed for that extra check.

| Recipe | Stages | AdamW updates executed | Training questions |
| --- | ---: | ---: | ---: |
| [RULER](../configs/conam/ruler.yaml) | 21 | 17,984 | 75,156 |
| [BABILong](../configs/conam/babilong.yaml) | 11 | 2,736 | 19,846 |

## What the checkpoints inherited

- **RULER.** Studies 187–189 continue one shuffled stream through steps 192,
  360 and 576. Study 193 freezes this memory and starts a new decoder optimizer
  from the learned head. Its counter reaches 17,408, giving 576 + 17,408 total
  updates. Study 195 uses the paired data from 194 and the optimizer from 193.
  Only the selected edit objective is trained. Study 196 adds local addressing.
  Study 206 widens the memory and adds binary stopping, ending after 648 of
  864 planned updates. Study 209 unfreezes the memory and adds Q/V adapters.
  Studies 211–222 implement the recorded selection gates, replay, endpoint
  objective, binding and length schedules.
- **BABILong.** Study 227 uses RULER-F's model layout and optimizer settings
  as a template. It initializes fresh parameters, resets the decoder and stop
  vector, and clears AdamW moments. It can run independently of RULER training.
  Each of the three contrast stages stopped after 96 updates. Study 228
  continues at step 288 with the recorded story formats, room permutations,
  question sets and learning-rate scales through ObjectSlow.

## Resume or use Slurm

To resume from the last completed stage, repeat the command with a new output
directory and add, for example, `--resume checkpoints/babilong/03-randomize-movement-order.pt`
for the BABILong recipe. Resume accepts stage checkpoints from this trainer
and checks the recipe, stage and optimizer offset. Each stage's numbered
`name` determines the filename. Its `run_id` preserves the original study
identifier for digest checks and previously saved trainer checkpoints.
The historical frozen specialist files use a different format.

On Slurm, submit from the repository root with the environment activated.
Specify your site's scheduling options before the launcher path.

```bash
sbatch training/sbatch/train.sbatch training/configs/conam/ruler.yaml \
  --model /path/to/Qwen3-0.6B --output checkpoints/ruler
```

Verification establishes which examples and updates were scheduled. It
does not establish bitwise equality of a new GPU run or guarantee identical
benchmark scores. For the published measurements, use the
[saved-prediction replay](../../evaluation/conam/README.md).
