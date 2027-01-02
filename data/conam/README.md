# Rebuild the CoNAM datasets

Run from the repository root with the project environment. Generation is local,
uses no model weights or network calls, and checks every output against a
previously recorded SHA-256. The default rebuild uses temporary storage.
Allow about 510 MiB for generated files, plus the input assets.

```bash
# Check an existing archive without running any generators.
python -m data.conam.reproduce --verify-only experiment_results/taal --comparators

# Regenerate the two specialists' data and the locked evaluation in a scratch directory.
python -m data.conam.reproduce

# Keep a verified tree including the optional comparison inputs.
python -m data.conam.reproduce --sources experiment_results/taal \
    --comparators --output datasets/conam-replay

python -m data.conam.reproduce --verify-only datasets/conam-replay --comparators
```

Use a new output directory. The builder stages files separately and moves the
tree into place only after verification. A missing or modified asset fails
before generation. A mismatch identifies the file and both digests. Do not
refresh the expected digests from a failing run.

## External inputs

The source files stay outside Git. [frozen.json](manifests/frozen.json) lists
the exact paths and hashes. The following are sufficient in an otherwise
empty input directory. No archived candidate pools, training streams,
experiment scripts, prediction logs or checkpoints are read during a rebuild.

| Relative to `--sources` | Source |
| --- | --- |
| `146_qwen3/tokenizer.json` | [Qwen3-0.6B tokenizer](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca) |
| `120_workshop_forks/ruler/scripts/data/synthetic/json/PaulGrahamEssays.json` | [NVIDIA RULER](https://github.com/NVIDIA/RULER) essay corpus. Keep the original file local. |
| `211_words/vendor/wonderwords/assets/{adjective,noun}list.txt` | Wonderwords 2.2.0 word lists |
| `216_diversity/wordnet.zip` | NLTK WordNet corpus archive, kept zipped |
| `263_frozen_comparators/{SWA,hybrid,pure}.tokenizer.json` | Optional with `--comparators`. Use the same Qwen3 tokenizer, [Qwen3.5-0.8B-Base](https://huggingface.co/Qwen/Qwen3.5-0.8B-Base/tree/dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68) and [Gated DeltaNet](https://huggingface.co/m-a-p/1.3B-100B-GatedDeltaNet-pure/tree/930ed6ae4ac629c86cb9855bb3dcb0a0974a29aa), respectively. |

For `--stories`, point to the [BABILong training-release data directory](https://huggingface.co/datasets/RMT-team/babilong-train-5k-samples/tree/b3513ef7c25c54ce706054530d47668c532019d6/data).
The default is that revision's local Hugging Face snapshot. Only the five
files under `stories` in the manifest are needed. The two input roots may
be the same directory.

## What is frozen

- The study 234 checkpoint contracts pin 18 distinct datasets in the
  RULER-F-17408 lineage. BABILong-ObjectSlow-2736 references that configuration
  and adds three more. Its first stage resets the trainable weights and AdamW
  state. See the [training guide](../../training/conam/README.md). The checkpoint hashes identify the runs. This command
  checks dataset bytes and does not retrain or validate checkpoint weights.
- The study 263 manifest pins the original study 223, 224 and 242 streams
  and their combined `locked.gz`. The latter contains 480 RULER passages
  with 1,200 questions and 640 held-out BABILong stories. Study 263 also
  pins the SWA, hybrid and short recurrent inputs. Study 264 pins the
  remaining recurrent inputs. The two recurrent subsets partition the
  original questions according to the tokenizer and generation budget.
- Seventeen intermediate files are checked against the original archived
  bytes separately from the two checkpoint contracts and evaluation manifests.
  JSON insertion order, separators, draw order and gzip encoding matter.
  Tested with CPython 3.11, tokenizers 0.22.2 and zlib 1.2.12.

## How the splits are reconstructed

[Curriculum](curriculum.py) replays the early association tasks and numeric
adaptation. [Word training](words.py) regenerates the word streams in order.
[RULER](ruler.py) regenerates all 32 word candidate pools from seed, including
the random draws consumed by length probes and retries. [Addressing](addresses.py)
reserves unseen compounds before drawing the later layouts. [BABILong](babilong.py)
reconstructs each selected story, prompt and training variant. [Evaluation](evaluation.py)
assembles the locked panels and retokenizes the same text for the comparators.

Four small [metadata files](manifests/) preserve historical decisions that
seeds alone do not specify.

- `eligible_tokens.json` records dictionary-eligible Qwen token IDs before
  each study's exclusions, avoiding a dependency on a machine's dictionary.
- `noun_choices.json` records the 32 earlier model outputs as token IDs used
  to choose distractors for study 217.
- `ruler_sentences.json` records Punkt sentence spans in the longest normalized
  essay prefix. The shorter prefixes use the same boundaries, clipped at the end.
- `babilong_indices.json` records the original ordered row indices per task,
  length and split. The builder rejects repeated indices within a task and length.

The prompts use the [vendored BABILong helper](../../evaluation/shared/vendor/README.md).
The word-valued NIAH generator adapts NVIDIA RULER's sampling procedure and
prompts for these specific pools under the [Apache 2.0 license](../../evaluation/shared/vendor/ruler/LICENSE).
This replay covers the frozen curricula and benchmark inputs. It does not
recreate every exploratory diagnostic in the study archive.
