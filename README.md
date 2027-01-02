# CoNAM

CoNAM augments a pretrained Qwen3 Transformer with a neural memory at each
layer. It reads a passage in blocks, discards the passage KV cache and answers
questions from the updated memory weights. You can ask multiple questions
about one passage without processing it again.

## Try it on CPU

Install [uv](https://docs.astral.sh/uv/) and run these commands from the
repository root. The example trains a tiny random backbone's memory and
adapters for four steps on synthetic data. It exercises the full path through
saving, reloading and querying a model. No pretrained weights or datasets are
needed for this example.

```bash
uv sync --frozen
source .venv/bin/activate
python -m training.conam.train example --output checkpoints/example
```

Run the following in Python. Each list contains token IDs. The tiny example
checks the implementation, so its predictions have no benchmark meaning.

```python
from pathlib import Path
from inference.conam import answer, load_model, prefill

model = load_model(Path("checkpoints/example"))
memory = prefill(model, [1, 2, 3, 15, 5, 6, 7, 8, 9, 10])
print(answer(model, memory, [1, 2, 3]))
print(answer(model, memory, [4, 5, 6]))
```

Use a fresh output directory for each run. For a completed specialist run,
pass its directory and the pinned Qwen3-0.6B directory to `load_model`,
for example `load_model(Path("checkpoints/ruler"), Path("datasets/inputs/146_qwen3"), device="cuda")`.
Use the same tokenizer and question format as the corresponding training
recipe. `answer` decodes greedily and includes EOS if the learned stop head
fires. The default limit is nine tokens. Pass `max_tokens=32` for BABILong.

## How it works

1. **Write.** Each layer computes keys, values and write strengths. The
   [memory heads](architectures/conam/memory.py) update their two-layer MLPs
   once per block using a weighted dot-product objective and learned momentum.
   Local addresses incorporate the preceding tokens across block boundaries.
2. **Read.** The [model](architectures/conam/model.py) evaluates a question
   against both the updated and initial MLPs. It normalizes and gates the
   difference, then feeds the combined head outputs into attention and a
   vocabulary decoder.
3. **Answer.** The direct decoder chooses the first answer token. Later
   steps combine its scores with the Transformer's logits. A separate head
   decides when to stop. The [inference functions](inference/conam.py) leave
   the stored passage weights unchanged.

The two specialists use 28 layers and four memory heads per layer, with
512-token write blocks. The updated weights retained after writing occupy
224 MiB per passage in FP32, independent of passage length. This excludes
model parameters, write-time momentum, temporary activations and question
processing. See the [tensor shapes](architectures/conam/shapes.py).

## Train and reproduce

RULER word retrieval and BABILong use the same architecture with separate
curricula and checkpoints. Preview either schedule without downloading data.

```bash
python -m training.conam.train ruler --plan
python -m training.conam.train babilong --plan
```

| Goal | Start here | What you need |
| --- | --- | --- |
| Rebuild training and evaluation data | [Data sources and hashes](data/conam/README.md) | Pinned external source files |
| Train, resume or verify a curriculum | [Training guide](training/conam/README.md) | Verified inputs. Full training also needs the pinned backbone |
| Recompute paper tables and quantitative figures | [Evaluation guide](evaluation/conam/README.md) | Archived predictions, inputs and traces |
| Run the tests | [Test guide](tests/README.md) | CPU for the CoNAM unit tests |

Once the [inputs](data/conam/README.md#external-inputs) and backbone are
in place, one command rebuilds missing datasets, checks the ordered batches
and trains a specialist. Replace `ruler` with `babilong` for the story model.

```bash
python -m training.conam.train ruler --sources datasets/inputs --stories datasets/stories --output checkpoints/ruler
```

The runtime loads **completed runs from this trainer**. The original research
checkpoints use a different format. Their hashes and training contracts can
be verified separately. Replaying published scores uses the original saved
predictions. Weights and study archives are external to this checkout.

## Earlier research

The [TTCD](architectures/ttcd/), [Titans](architectures/titans/) and
[TaaL](architectures/taal/) implementations, including the earlier
[MoNe port](architectures/taal/qwen/mone.py), remain available for reference.
CoNAM runs independently of them. Directories named `legacy/` at any depth
and the root `scripts/` directory are local archives. To inspect older tracked
files, use the Git revision associated with the experiment.
