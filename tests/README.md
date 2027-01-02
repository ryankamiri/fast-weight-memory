# Running the tests

Run from the repository root. The capacity and trace tests use the cached Qwen3-0.6B-Base
tokenizer at the revision in `data/legacy/taal_conflict_control.py`. The fused loss test
requires CUDA. Dataset and paper replays use the original study files when present.

```sh
uv run --with pytest python -m pytest --ignore=tests/experiments -ra
```

The historical worker tests in `tests/experiments/` also need the local `scripts/`,
study outputs, and cloud dependencies. They run locally with CPU fixtures.
Pytest omits this directory when `scripts/` is absent. To include it in a research checkout, run

```sh
uv run --group cloud --with pytest --with wonderwords==2.2.0 python -m pytest -ra
```
