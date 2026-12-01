---
title: Preprocess games
description: Build training and validation shards from PGN.
---

# `chessforge.cli.preprocess`

``` bash
python -m chessforge.cli.preprocess \
  --input games.pgn.zst --name blitz --output_dir shards
```

## `_init` { #init }

``` python
def _init(cfg: pgn.PositionConfig, val_permille: int)
```

Store the position configuration and validation split threshold in each preprocessing worker.

## `_work` { #work }

``` python
def _work(item)
```

Hash the game ID to assign the entire game to train or validation, then return `(is_val,
records)`. Raise `RuntimeError` if the worker was never initialized. Extraction failures return
an empty record list for the selected split.

## `main` { #main }

``` python
def main()
```

Stream and filter PGN games, apply per-chunk Elo balancing, and extract training positions in
workers. Write separate train and validation shards and a `stats.json` summary. Validation
selection is deterministic by game ID.
