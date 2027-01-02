# Reproducing CoNAM training

Run these commands from the repository root in the locked environment
(`uv sync --frozen`, then `source .venv/bin/activate`). No research scripts,
cluster services or experiment tracking accounts are required.

## Check the trainer locally

```bash
python -m training.conam.train --config training/configs/conam/example.yaml \
  --output checkpoints/example
```

This trains a tiny random Qwen3 model on synthetic data for four CPU updates.
Every run writes its recipe and one checkpoint per completed stage to a new
directory. The checkpoints contain the trained parameters, separate decoder
and AdamW state. The frozen backbone and deterministic codebook are rebuilt
on load.

## Verify the original curricula without training

Use the [source inventory](../../data/conam/README.md) to provide the original
tokenizer, word lists, essay corpus, WordNet archive and BABILong files.
The source directories and pretrained weights stay outside Git.

```bash
python -m data.conam.reproduce --sources /path/to/inputs \
  --stories /path/to/babilong/data --output datasets/conam-replay

for task in ruler babilong; do
  python -m training.conam.train --config "training/configs/conam/$task.yaml" \
    --data datasets/conam-replay --verify-only
done
```

The verifier checks the recipe, source hashes, optimizer offsets and a digest
of every stage's **ordered batches**. Each update contributes its passage token
IDs, question IDs, answer IDs and any target positions. The digest preserves
batch boundaries and order. [reference.json](reference.json) records the
digests checked against the original study selectors and training logs.
Gate decisions and actual early stops are fixed so a new training run sees
the same examples even if its validation scores differ.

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

## Train or resume

Supply the pinned [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca)
`config.json` and `model.safetensors` together in a local directory. The
trainer checks both hashes before loading. Full training uses one device
(default `cuda`), float32 and SDPA. The full schedules require substantially
more resources than the CPU example.

```bash
python -m training.conam.train --config training/configs/conam/ruler.yaml \
  --model /path/to/Qwen3-0.6B --output checkpoints/ruler
python -m training.conam.train --config training/configs/conam/babilong.yaml \
  --model /path/to/Qwen3-0.6B --output checkpoints/babilong
```

To resume from the last completed stage, repeat the command with a new output
directory and add, for example, `--resume checkpoints/babilong/RandomOrder.pt`
for the BABILong recipe. Resume accepts stage checkpoints from this trainer
and checks the recipe, stage and optimizer offset. The historical frozen
files use a different format.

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
