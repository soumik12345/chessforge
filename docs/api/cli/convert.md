---
title: Convert a released checkpoint
description: Write converted Maia-3 parameters as Flax msgpack.
---

# `chessforge.cli.convert`

``` bash
python -m chessforge.cli.convert --released maia3-5m --out maia3-5m.msgpack
```

## `main` { #main }

``` python
def main()
```

Download a released Maia-3 checkpoint with `--released`, convert its parameters to Flax NNX, and
write serialized msgpack to the file provided by `--out`. Requires PyTorch for checkpoint
loading.
