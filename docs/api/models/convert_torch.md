---
title: Maia-3 conversion
description: Convert released Maia-3 parameters from PyTorch to Flax NNX.
---

# `chessforge.models.convert_torch`

Convert released Maia-3 parameters from PyTorch to Flax NNX.

## `load_torch_state_dict` { #load-torch-state-dict }

``` python
def load_torch_state_dict(path: str, trust: bool = False) -> dict[str, np.ndarray]
```

Read a CPU PyTorch checkpoint into a flat mapping of float32 NumPy arrays, unwrapping
`model_state_dict` when present. Strip known training prefixes and rename `smolgen` keys to
`gab`. Leave `trust=False` to use PyTorch's weights-only loading. Enable general checkpoint
loading only for trusted files.

## `torch_state_to_pure_dict` { #torch-state-to-pure-dict }

``` python
def torch_state_to_pure_dict(sd: dict[str, np.ndarray], c: ModelConfig) -> dict
```

Map a Maia-3 state dict into the nested layout of the configured V1 NNX model. Transpose linear
kernels, unpack the combined attention projections, and select the configured positional and
normalization parameters.

### `torch_state_to_pure_dict.lin` { #torch-state-to-pure-dict-lin }

``` python
def lin(prefix, bias=True)
```

Convert a linear kernel at `prefix` by transposing the PyTorch weight. Copy bias when requested
and present.

### `torch_state_to_pure_dict.ln` { #torch-state-to-pure-dict-ln }

``` python
def ln(prefix)
```

Read one LayerNorm scale and bias from the flat checkpoint keys.

### `torch_state_to_pure_dict.norm` { #torch-state-to-pure-dict-norm }

``` python
def norm(prefix)
```

Read only the scale for RMSNorm or use the LayerNorm scale-and-bias mapping.

## `_path_keys` { #path-keys }

``` python
def _path_keys(jax_path) -> tuple[str, ...]
```

Turn a JAX tree path into a tuple of strings and strip a terminal `value` entry for matching
checkpoint leaves.

## `_flatten_pure_dict` { #flatten-pure-dict }

``` python
def _flatten_pure_dict(
    d: dict, prefix: tuple[str, ...] = ()
) -> dict[tuple[str, ...], np.ndarray]
```

Flatten nested parameter dictionaries into tuple paths and NumPy arrays, omitting `None` leaves.

## `convert_to_nnx_state` { #convert-to-nnx-state }

``` python
def convert_to_nnx_state(sd: dict[str, np.ndarray], c: ModelConfig) -> nnx.State
```

Convert into the initialized model's NNX state layout and parameter dtype. Check for exact
equality of parameter paths and shapes and raise `ValueError` on a mismatch.

### `convert_to_nnx_state._replace` { #convert-to-nnx-state-replace }

``` python
def _replace(path, leaf)
```

Look up the converted array by normalized tree path, cast it to `c.pdtype`, and replace the leaf
while preserving an NNX variable wrapper when present.

## `convert` { #convert }

``` python
def convert(sd: dict[str, np.ndarray], c: ModelConfig) -> nnx.Module
```

Build the model graph, convert the PyTorch state, and merge both into a ready-to-call NNX
module.

## `load_released` { #load-released }

``` python
def load_released(
    preset: str, compute_dtype: str = "float32"
) -> tuple[ModelConfig, nnx.State]
```

Download and convert a supported Maia-3 checkpoint from Hugging Face Hub. Return `(ModelConfig,
nnx.State)` at the requested compute dtype. The preset must be listed in `HF_CHECKPOINTS`.
