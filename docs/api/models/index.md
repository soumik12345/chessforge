---
title: Model registry
description: Register presets, build models, and run a shared forward pass.
---

# `chessforge.models`

The registry maps preset names to architecture settings. Built-in presets construct randomly
initialized models. To load converted Maia-3 weights, use
[`load_released`](convert_torch.md#load-released).

``` python
from chessforge.models import build_model, build_model_config, forward_model
from chessforge.models.chessformer import dummy_inputs

cfg = build_model_config("maia3-5m")
model = build_model(cfg, rngs=0)
board, self_elo, oppo_elo = dummy_inputs(cfg, batch=1)
move_logits, value_logits, ponder = forward_model(
    model,
    {"board": board, "self_elo": self_elo, "oppo_elo": oppo_elo},
)
```

## `register_architecture` { #register-architecture }

``` python
def register_architecture(name: str, module_cls)
```

Register or replace the architecture constructor for `name` in the process-local registry. The
constructor receives a model config and keyword-only `rngs`.

## `register_preset` { #register-preset }

``` python
def register_preset(name: str, **kwargs)
```

Register or replace a named collection of `ModelConfig` keyword arguments. The stored options
include the preset name.

## `list_presets` { #list-presets }

``` python
def list_presets() -> list[str]
```

Return all registered preset names in sorted order.

## `build_model_config` { #build-model-config }

``` python
def build_model_config(name: str, overrides: dict | None = None) -> ModelConfig
```

Copy the options for a named preset and apply the optional field overrides before constructing a
`ModelConfig`. Raise `KeyError` for an unknown preset.

## `build_model` { #build-model }

``` python
def build_model(cfg: ModelConfig, *, rngs: nnx.Rngs | int = 0) -> nnx.Module
```

Instantiate the architecture registered under `cfg.arch`. Turn an integer seed into an
`nnx.Rngs` collection before passing it to the constructor.

## `forward_model` { #forward-model }

``` python
def forward_model(
    model: nnx.Module,
    batch: dict,
    *,
    deterministic: bool = True,
    rng: jax.Array | None = None,
    return_aux: bool = False,
    mask_legal: bool = True
)
```

Read model inputs from a batch dictionary and forward them to V1 or V2. Both require `board`,
`self_elo`, and `oppo_elo`. Return three prediction arrays by default, or append an auxiliary
dictionary with `return_aux=True`. V1 supplies an empty dictionary. `mask_legal` controls
whether `legal` is passed to V2 for joint-policy normalization.

## `count_params` { #count-params }

``` python
def count_params(cfg: ModelConfig) -> int
```

Return the total size of the model's state leaves as a Python integer. Use JAX shape evaluation
to avoid allocating full parameter arrays.

### `count_params._make` { #count-params-make }

``` python
def _make()
```

Construct and split a seeded model inside the shape trace, returning its state for parameter
counting.
