---
title: Annotate with Stockfish
description: Add engine moves and centipawn losses to position shards.
---

# `chessforge.cli.annotate_anti_engine`

``` bash
python -m chessforge.cli.annotate_anti_engine \
  --input_glob 'eval-shards/*.array_record' --output_dir annotated
```

## `_reconstruct_board` { #reconstruct-board }

``` python
def _reconstruct_board(rec: np.void) -> chess.Board
```

Build a python-chess board from the last absolute piece array, side to move, castling mask, and
en-passant file in a record. Only the stored position state is reconstructed.

## `_init_worker` { #init-worker }

``` python
def _init_worker(sf_path: str, nodes: int, depth: int)
```

Start and configure a single-threaded Stockfish subprocess for a worker. Use the node limit when
positive and the depth limit otherwise.

## `_annotate_raw` { #annotate-raw }

``` python
def _annotate_raw(raw: bytes) -> bytes
```

Analyze a record to add Stockfish's first principal-variation move and the played move's
nonnegative loss in centipawns. Serialize back to v3 and preserve the legal indices. An illegal
target, missing principal variation, or analysis failure leaves the annotation fields as they
were.

## `_iter_raw_records` { #iter-raw-records }

``` python
def _iter_raw_records(paths: list[str])
```

Yield raw ArrayRecord payloads across the supplied local paths, closing each reader after use.

## `main` { #main }

``` python
def main()
```

Expand the input glob, annotate records in a multiprocessing pool, and write numbered
ArrayRecord shards. Requires an installed Stockfish executable and raises `FileNotFoundError` if
no inputs match.
