---
title: Trainer
description: Distributed updates, checkpointing, and training orchestration.
---

# `chessforge.train.trainer`

Give each process the same training configuration and initialize the [distributed runtime](../distributed.md) before constructing the trainer. The trainer replicates parameters and partitions position batches along its data mesh.

## `_mask_value_head` { #mask-value-head }

``` python
def _mask_value_head(tree)
```

Map over a gradient or update tree and zero leaves under `fc_value`, `fc_value_hid`, or
`value_norm`.

### `_mask_value_head._zero_val` { #mask-value-head-zero-val }

``` python
def _zero_val(path, leaf)
```

Inspect the JAX tree path and replace a matching value-head leaf with zeros of the same shape
and dtype.

## `TrainState` { #trainstate }

Flax struct containing the scalar optimizer step, model parameter state, and Optax state. The
trainer checkpoints these three fields together.

| Field | Type | Default | Meaning |
| --- | --- | --- | --- |
| `step` | `jnp.ndarray` | Required | Scalar optimizer update count. |
| `params` | `Any` | Required | NNX model state. |
| `opt_state` | `Any` | Required | Optax optimizer state. |

### `TrainState.__repr__` { #trainstate-repr }

``` python
def __repr__(self) -> str
```

Format the state as `TrainState(step=N)`, converting the step to a Python integer.

## `make_optimizer` { #make-optimizer }

``` python
def make_optimizer(o, schedule)
```

Build an Optax transformation that clips by global gradient norm and then applies AdamW with the
supplied schedule and optimizer configuration.

## `log0` { #log0 }

``` python
def log0(msg: str)
```

Print and flush a log message only on JAX process zero.

## `summarize_train_metrics` { #summarize-train-metrics }

``` python
def summarize_train_metrics(sums: dict, steps: int) -> dict[str, float]
```

Average accumulated training metrics over optimizer steps. When joint-time sums are present,
report joint NLL per valid clock weight and preserve the total clock weight.

## `Trainer` { #trainer }

Orchestrate distributed data-parallel training, evaluation, Orbax checkpoints, and optional W&B
logging from a `TrainConfig`.

### `Trainer.__init__` { #trainer-init }

``` python
def __init__(self, cfg: TrainConfig)
```

Resolve the model preset, validate joint-mode settings and batch divisibility by device count
times accumulation steps, and create the JAX mesh, optimizer, checkpoint manager, and compiled
step functions.

### `Trainer._init_state` { #trainer-init-state }

``` python
def _init_state(self, rng)
```

Initialize a seeded model and optimizer, returning a `TrainState` at step zero.

### `Trainer._build_fns` { #trainer-build-fns }

``` python
def _build_fns(self)
```

Attach JIT-compiled initialization, training, metric addition, and evaluation functions with
data-sharded batches and replicated state.

#### `Trainer._build_fns.loss_fn` { #trainer-build-fns-loss-fn }

``` python
def loss_fn(params, ref_params, batch, rng)
```

Merge model parameters into the graph, run the forward pass, and compute the configured
multi-task loss. When reference parameters are supplied, use an independent deterministic
forward pass with gradients stopped.

#### `Trainer._build_fns.train_step` { #trainer-build-fns-train-step }

``` python
def train_step(state, ref_params, batch, base_rng)
```

Execute one optimizer update from a full batch or an accumulated sequence of microbatches. Fold
the optimizer step into the RNG, optionally zero value-head gradients and updates, and return
the next state plus metrics, gradient norm, and learning rate.

##### `Trainer._build_fns.train_step.body` { #trainer-build-fns-train-step-body }

``` python
def body(carry, xs)
```

Evaluate one microbatch's gradients and metrics and add them to the JAX scan carry, folding the
microbatch index into the RNG.

### `Trainer.to_global` { #trainer-to-global }

``` python
def to_global(self, batch)
```

Convert each host-local batch array into a global JAX array using the trainer's data sharding.

### `Trainer._load_external_params` { #trainer-load-external-params }

``` python
def _load_external_params(self, ckpt_dir: str, step: int | None) -> nnx.State
```

Restore a compatible training state from an external checkpoint directory at the requested or
latest step and return its parameters. Raise `FileNotFoundError` when no default step can be
selected.

### `Trainer._data_state_path` { #trainer-data-state-path }

``` python
def _data_state_path(self, step)
```

Return the step- and process-specific JSON path for the iterator cursor under the run directory.

### `Trainer.save` { #trainer-save }

``` python
def save(self, state, data_iter)
```

Save the full training state through Orbax and write this host's iterator state to JSON.
Iterator serialization failures are logged while the model checkpoint remains managed by Orbax.

### `Trainer.restore_or_init` { #trainer-restore-or-init }

``` python
def restore_or_init(self)
```

Return `(state, latest_local_step)`. Resume the latest local checkpoint when available. Start at
step zero with a fresh optimizer when initializing from external weights, or use seeded random
weights when neither checkpoint source is configured. External weights can also seed the frozen
reference policy.

### `Trainer.restore_params` { #trainer-restore-params }

``` python
def restore_params(self, step: int | None = None) -> nnx.State
```

Restore the requested or latest local checkpoint using the expected training-state layout and
return its parameters.

### `Trainer.evaluate` { #trainer-evaluate }

``` python
def evaluate(
    self,
    params: nnx.State,
    pattern: str,
    max_batches: int | None = None,
    batch_transform=None,
) -> dict
```

Read padded batches from a shard glob, optionally transform each host-local batch, then shard
and evaluate them. Return overall and per-rating summaries.

### `Trainer.fit` { #trainer-fit }

``` python
def fit(self)
```

Train through the configured total step count. Restore checkpoint and iterator state when
available, switch to the optional annealing dataset, and run logging, validation, testing, and
checkpointing at their configured intervals. Wait for pending checkpoints before returning the
final `TrainState`.
