# Running the tests

Run from the repository root. The CoNAM tests exercise a tiny CPU model,
including a fresh-process inference check without any research imports.

```sh
uv run --frozen --with pytest python -m pytest -q tests/test_conam*.py
```

The broader suite also tests the earlier architectures. Some of those tests
use a cached Qwen3-0.6B-Base tokenizer pinned in [taal_fixtures.py](taal_fixtures.py).
Checks that need a local `legacy/` archive, original results or CUDA report
skips when those prerequisites are absent.

```sh
uv run --with pytest python -m pytest --ignore=tests/experiments -ra
```

[CoNAM training tests](test_conam_training.py) run both sets of stage
transitions on a tiny CPU model. They check batch ordering, the write gradient,
stopping masks and exact resume including optimizer moments. For the full
batch-by-batch replay, follow the [training guide](../training/conam/README.md).

The historical worker tests in `tests/experiments/` also need the local `scripts/`,
archived training recipes and launchers, study outputs, and cloud dependencies. They run locally with CPU fixtures.
Pytest collects this directory only with the local scripts and legacy archives present. To include it in a research checkout, run

```sh
uv run --group cloud --with pytest --with wonderwords==2.2.0 python -m pytest -ra
```
