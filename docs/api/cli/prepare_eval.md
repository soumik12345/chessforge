---
title: Prepare evaluation data
description: Build held-out evaluation shards from PGN.
---

# `chessforge.cli.prepare_eval`

``` bash
python -m chessforge.cli.prepare_eval \
  --input held-out.pgn --name classical --output_dir eval-shards --allow_no_clock
```

## `_init` { #init }

``` python
def _init(cfg: pgn.PositionConfig)
```

Store the position-extraction configuration once per evaluation worker process.

## `_work` { #work }

``` python
def _work(item)
```

Convert one `(headers, movetext)` item to position payloads. Raise `RuntimeError` if worker
initialization was skipped and return an empty list if extraction fails.

## `main` { #main }

``` python
def main()
```

Convert PGN games into evaluation ArrayRecord shards with stored legal moves. Keep all eligible
positions per accepted game and write a companion `<name>_stats.json` with position and
rating-bucket counts.

### `main.games` { #main-games }

``` python
def games()
```

Stream accepted input games with optional game filters, clock requirements, 100-point mean-Elo
bucket selection and caps, seeded subsampling, and a maximum game count.
