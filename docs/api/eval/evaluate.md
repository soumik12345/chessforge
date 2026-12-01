---
title: Evaluation metrics
description: Accumulate and summarize move, value, and effort metrics.
---

# `chessforge.eval.evaluate`

Evaluation aggregates batch metric sums before normalizing them. Move accuracy uses the played human move as the target and the stored legal mask for ranking. For joint models, effort metrics use valid clock labels and `effort_move_mi_nats` is the marginal effort NLL minus the effort NLL conditioned on the played move.

## `make_eval_step` { #make-eval-step }

``` python
def make_eval_step(
    graphdef: nnx.GraphDef, data_sharding, repl, sf_max_cp_loss: float = 35.0
)
```

Compile an evaluation callable from an NNX graph plus the input data and replicated state
shardings. The caller supplies model state and a globally sharded batch.

### `make_eval_step.step` { #make-eval-step-step }

``` python
def step(params: nnx.State, batch: dict)
```

Compute reducible batch sums for legal top-1 and top-3 accuracy, unmasked accuracy, move and
value losses, entropy, rating buckets, and qualifying Stockfish disagreements. V2 also emits
effort statistics and, in joint mode, joint and posterior NLL sums.

## `summarize` { #summarize }

``` python
def summarize(s: dict) -> dict
```

Normalize aggregated metric sums and return `{"overall": ..., "per_rating": ...}`. Overall
metrics include a normal-approximation 95% half-width for move accuracy. Per-rating results use
rounded 100-Elo buckets with nonzero counts. Effort and Stockfish metrics appear when their
denominators permit them.

## `run_eval` { #run-eval }

``` python
def run_eval(step_fn, params: nnx.State, global_batches) -> dict
```

Evaluate all global batches, sum the metric trees on device, transfer the totals to the host,
and summarize them. Raise `RuntimeError` when no batches are produced.
