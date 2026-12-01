---
title: Train a model
description: Launch a training run from configuration.
---

# `chessforge.cli.train`

``` bash
python -m chessforge.cli.train --config configs/maia3_5m.yaml \
  --set workdir=runs/maia3-5m 'data.train_glob=shards/train/*.array_record' \
  'data.val_glob=""' 'data.test_glob=""'
```

This example uses the shards from [preprocessing](preprocess.md) and writes checkpoints to a
local run directory. Set `data.val_glob` and `data.test_glob` to enable evaluation during training.

## `main` { #main }

``` python
def main()
```

Require a training YAML file and accept dotted `--set` overrides. Initialize distributed JAX and
the Abseil flags, then construct a trainer and call `fit()`.
