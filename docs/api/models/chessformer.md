---
title: Chessformer (V1)
description: Maia-3-compatible transformer layers and model.
---

# `chessforge.models.chessformer`

Maia-3-compatible transformer layers and model.

## `_uniform` { #uniform }

``` python
def _uniform(bound: float)
```

Return a JAX initializer with uniform draws bounded by `-bound` and `bound`.

### `_uniform.init` { #uniform-init }

``` python
def init(key, shape, dtype=jnp.float32)
```

Draw a uniform array for the provided JAX key, shape, and dtype.

## `_normal` { #normal }

``` python
def _normal(std: float)
```

Return a zero-mean normal initializer with standard deviation `std`.

### `_normal.init` { #normal-init }

``` python
def init(key, shape, dtype=jnp.float32)
```

Draw a standard-normal array with the requested key, shape, and dtype and scale it by the
captured standard deviation.

## `torch_linear` { #torch-linear }

``` python
def torch_linear(
    in_features: int,
    out_features: int,
    c: ModelConfig,
    *,
    rngs: nnx.Rngs,
    use_bias: bool = True,
    bound: float | None = None,
    zero_bias: bool = False
) -> nnx.Linear
```

Create an NNX linear layer with PyTorch-style initialization. The default symmetric kernel bound
is `1 / sqrt(in_features)`. A custom `bound` affects the kernel only, and the optional bias uses
the default fan-in bound or zero initialization.

## `layer_norm` { #layer-norm }

``` python
def layer_norm(features: int, c: ModelConfig, *, rngs: nnx.Rngs) -> nnx.LayerNorm
```

Build LayerNorm with float32 computation, PyTorch epsilon `1e-5`, and the configured parameter
dtype.

## `block_norm` { #block-norm }

``` python
def block_norm(features: int, c: ModelConfig, *, rngs: nnx.Rngs) -> nnx.Module
```

Build the normalization used in V1 encoder blocks. Select RMSNorm when `use_rms_norm` is enabled
and LayerNorm otherwise.

## `_dropout` { #dropout }

``` python
def _dropout(
    x: jax.Array, rate: float, deterministic: bool, rng: jax.Array | None
) -> jax.Array
```

Apply inverted Bernoulli dropout with the supplied key, returning the input unchanged in
deterministic mode or at a nonpositive rate. A missing key raises `ValueError` when dropout is
active.

## `_rel_index` { #rel-index }

``` python
def _rel_index() -> np.ndarray
```

Build the `(64, 64)` lookup table that maps each square pair to one of 225 relative rank/file
offsets.

## `RelativeBias` { #relativebias }

``` python
class RelativeBias(nnx.Module)
```

Learned per-head positional bias indexed by square-pair offsets.

### `RelativeBias.__init__` { #relativebias-init }

``` python
def __init__(self, num_heads: int, param_dtype: jnp.dtype = jnp.float32)
```

Allocate a zero-initialized `(num_heads, 225)` parameter table in the specified dtype.

### `RelativeBias.__call__` { #relativebias-call }

``` python
def __call__(self) -> jax.Array
```

Gather the offset table into float32 attention biases of shape `(num_heads, 64, 64)`.

## `GABGenerator` { #gabgenerator }

``` python
class GABGenerator(nnx.Module)
```

Generate board-dependent Geometric Attention Bias from shared templates.

### `GABGenerator.__init__` { #gabgenerator-init }

``` python
def __init__(self, cfg: ModelConfig, *, rngs: nnx.Rngs)
```

Build the compression and template-mixing layers. A zero `gab_per_square_dim` selects mean
pooling, while a positive value enables a per-square projection.

### `GABGenerator.__call__` { #gabgenerator-call }

``` python
def __call__(self, x: jax.Array, gab_weight: jax.Array) -> jax.Array
```

Compress square tokens, produce per-head mixing coefficients, and combine them with `gab_weight`
of shape `(4096, gab_gen_size)` to return biases shaped `(B, num_heads, 64, 64)`.

## `MultiHeadAttention` { #multiheadattention }

``` python
class MultiHeadAttention(nnx.Module)
```

V1 scaled dot-product self-attention with separately stored query, key, and value projections.

### `MultiHeadAttention.__init__` { #multiheadattention-init }

``` python
def __init__(self, cfg: ModelConfig, *, rngs: nnx.Rngs)
```

Build the projection layers with PyTorch-compatible bounds and the configured bias setting.

### `MultiHeadAttention.__call__` { #multiheadattention-call }

``` python
def __call__(
    self,
    x: jax.Array,
    bias: jax.Array | None,
    deterministic: bool,
    rng: jax.Array | None = None,
) -> jax.Array
```

Attend over the input tokens, adding `bias` to the scores before softmax when supplied. Apply
optional dropout to attention weights and return projected outputs with the input shape.

## `EncoderBlock` { #encoderblock }

``` python
class EncoderBlock(nnx.Module)
```

V1 post-normalization transformer block with an attention sublayer and a feed-forward residual.

### `EncoderBlock.__init__` { #encoderblock-init }

``` python
def __init__(self, cfg: ModelConfig, *, rngs: nnx.Rngs)
```

Build attention, positional-bias modules, feed-forward layers, and the two post-residual norms
from `cfg`.

### `EncoderBlock.__call__` { #encoderblock-call }

``` python
def __call__(
    self,
    x: jax.Array,
    gab_weight: jax.Array | None,
    deterministic: bool,
    rng: jax.Array | None = None,
) -> jax.Array
```

Select the configured geometric or relative attention bias, run attention and the feed-forward
network, and normalize after each residual addition. GAB requires the shared template weights.

## `Chessformer` { #chessformer }

``` python
class Chessformer(nnx.Module)
```

Maia-3-compatible V1 NNX model. Its parameter layout supports conversion of released PyTorch
Maia-3 checkpoints.

### `Chessformer.__init__` { #chessformer-init }

``` python
def __init__(self, cfg: ModelConfig, *, rngs: nnx.Rngs)
```

Initialize history and Elo token projections, the chosen positional encoding, the transformer
trunk, and the policy, value, and scalar ponder heads.

### `Chessformer.__call__` { #chessformer-call }

``` python
def __call__(
    self,
    boards: jax.Array,
    self_elo: jax.Array,
    oppo_elo: jax.Array,
    *,
    time_info: jax.Array | None = None,
    deterministic: bool = True,
    rng: jax.Array | None = None
)
```

Predict from relative piece codes `(B, history, 64)` and two rating vectors `(B,)`. For
time-enabled models, `time_info` has shape `(B, 3)` and defaults to zeros. Return `(move_logits,
value_logits, ponder)` with shapes `(B, 4352)`, `(B, 3)`, and `(B,)`. Value order is loss, draw,
win. The V1 scalar is trained in units of 100 seconds when its loss is enabled.

#### `Chessformer.__call__.interp` { #chessformer-call-interp }

``` python
def interp(elo)
```

Clip Elo to the configured range, linearly mix the two learned endpoint embeddings, and
broadcast the result to all 64 squares.

## `dummy_inputs` { #dummy-inputs }

``` python
def dummy_inputs(c: ModelConfig, batch: int = 2)
```

Return a tuple of empty relative boards and two 1500-Elo vectors for a V1 forward pass with the
requested batch size.
