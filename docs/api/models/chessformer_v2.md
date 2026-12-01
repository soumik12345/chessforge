---
title: Chessformer V2
description: Context-conditioned transformer and prediction heads.
---

# `chessforge.models.chessformer_v2`

Context-conditioned transformer and prediction heads.

## `rms_norm` { #rms-norm }

``` python
def rms_norm(features: int, c: ModelConfig, *, rngs: nnx.Rngs) -> nnx.RMSNorm
```

Construct an RMSNorm layer with float32 computation, float32 machine epsilon, and the configured
parameter dtype.

## `zero_linear` { #zero-linear }

``` python
def zero_linear(in_features: int, out_features: int, c: ModelConfig, *, rngs: nnx.Rngs)
```

Construct an NNX linear layer whose kernel and bias both start at zero.

## `ContextConditioner` { #contextconditioner }

``` python
class ContextConditioner(nnx.Module)
```

Encode ratings, official title tiers, game format, board state, and pre-move clock features for
global and per-block conditioning.

### `ContextConditioner.__init__` { #contextconditioner-init }

``` python
def __init__(self, cfg: ModelConfig, *, rngs: nnx.Rngs)
```

Create shared title embeddings, game-format embeddings, the context projection, and a
128-feature adaptive normalization bottleneck.

### `ContextConditioner._rbf_elo` { #contextconditioner-rbf-elo }

``` python
def _rbf_elo(self, elo: jax.Array) -> jax.Array
```

Clip ratings to 400–3300 and return Gaussian radial basis features with centers spread across
800–2900 and a bandwidth of 160 Elo.

### `ContextConditioner.__call__` { #contextconditioner-call }

``` python
def __call__(
    self,
    self_elo: jax.Array,
    oppo_elo: jax.Array,
    self_title: jax.Array,
    oppo_title: jax.Array,
    game_format: jax.Array,
    board_meta: jax.Array,
    rich_time: jax.Array,
    has_clock: jax.Array,
) -> tuple[jax.Array, jax.Array]
```

Embed the categorical inputs after clipping their indices, then combine them with Elo bases,
rating gap, eight board flags, six time features, and clock availability. Return global context
`(B, dim_vit)` and a bottleneck `(B, 128)`.

## `RayGABBias` { #raygabbias }

``` python
class RayGABBias(nnx.Module)
```

Combine learned Geometric Attention Bias with optional board-dependent ray features and static
square-pair relations.

### `RayGABBias.__init__` { #raygabbias-init }

``` python
def __init__(self, cfg: ModelConfig, *, rngs: nnx.Rngs)
```

Create the GAB generator and, when enabled, zero-initialized per-head ray weights and a
square-relation lookup table.

### `RayGABBias.__call__` { #raygabbias-call }

``` python
def __call__(
    self, x_sq: jax.Array, gab_weight: jax.Array, ray_feats: jax.Array | None
) -> jax.Array
```

Produce `(B, num_heads, 64, 64)` biases from square tokens and shared templates. When Ray-GAB is
enabled and `ray_feats` is supplied, add the learned projections of eight ray channels and the
static pair bias.

## `MultiHeadAttentionV2` { #multiheadattentionv2 }

``` python
class MultiHeadAttentionV2(nnx.Module)
```

V2 self-attention that can normalize queries and keys separately and exposes the attention
logits for the policy head.

### `MultiHeadAttentionV2.__init__` { #multiheadattentionv2-init }

``` python
def __init__(self, cfg: ModelConfig, *, rngs: nnx.Rngs)
```

Initialize the attention projections and create per-head RMSNorm layers for queries and keys
when `use_qk_norm` is enabled.

### `MultiHeadAttentionV2.__call__` { #multiheadattentionv2-call }

``` python
def __call__(
    self,
    x: jax.Array,
    bias: jax.Array | None,
    deterministic: bool,
    rng: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]
```

Apply scaled dot-product attention with optional additive bias and weight dropout. Return the
projected token update and the pre-softmax attention logits.

## `SwiGLUMLP` { #swiglumlp }

``` python
class SwiGLUMLP(nnx.Module)
```

Bias-free feed-forward network that gates an up-projection with a SiLU activation.

### `SwiGLUMLP.__init__` { #swiglumlp-init }

``` python
def __init__(self, cfg: ModelConfig, *, rngs: nnx.Rngs)
```

Compute the hidden width from the model width and MLP ratio, round it up to a multiple of 64,
and allocate the combined gate/up projection and down projection.

### `SwiGLUMLP.__call__` { #swiglumlp-call }

``` python
def __call__(
    self, x: jax.Array, deterministic: bool, rng: jax.Array | None = None
) -> jax.Array
```

Split the input projection into gate and up streams, multiply the SiLU gate by the up stream,
apply optional dropout, and project back to model width.

## `EncoderBlockV2` { #encoderblockv2 }

``` python
class EncoderBlockV2(nnx.Module)
```

Pre-normalization transformer block with optional adaptive normalization, Ray-GAB, query/key
normalization, and SwiGLU.

### `EncoderBlockV2.__init__` { #encoderblockv2-init }

``` python
def __init__(self, cfg: ModelConfig, *, rngs: nnx.Rngs)
```

Build the configured attention and feed-forward branches and their pre-norm layers. When
adaptive conditioning is active, initialize its six shift, scale, and gate projections together
at zero.

### `EncoderBlockV2.__call__` { #encoderblockv2-call }

``` python
def __call__(
    self,
    x: jax.Array,
    cond_low: jax.Array,
    gab_weight: jax.Array | None,
    ray_feats: jax.Array | None,
    deterministic: bool,
    rng: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]
```

Apply the context-conditioned attention and MLP residuals to the 64-square stream. Return
updated square tokens and raw attention logits. GAB requires shared templates, with ray features
optional.

## `CrossAttentionPool` { #crossattentionpool }

``` python
class CrossAttentionPool(nnx.Module)
```

Two-query post-trunk readout for game value and thinking effort.

### `CrossAttentionPool.__init__` { #crossattentionpool-init }

``` python
def __init__(self, cfg: ModelConfig, *, rngs: nnx.Rngs)
```

Initialize a learned value query and effort query and the cross-attention projections.

### `CrossAttentionPool.__call__` { #crossattentionpool-call }

``` python
def __call__(self, x_boards: jax.Array, cond: jax.Array) -> tuple[jax.Array, jax.Array]
```

Use the global context to condition the two queries, attend over the square tokens, and return
the value and effort readouts, each shaped `(B, dim_vit)`.

## `BilinearMoveHead` { #bilinearmovehead }

``` python
class BilinearMoveHead(nnx.Module)
```

Score move vocabulary entries using learned origin and destination projections, plus origin and
promotion biases.

### `BilinearMoveHead.__init__` { #bilinearmovehead-init }

``` python
def __init__(self, cfg: ModelConfig, *, with_attn_res: bool, rngs: nnx.Rngs)
```

Build the projections and, when requested, zero-initialized weights for attention from up to the
final two blocks.

### `BilinearMoveHead.__call__` { #bilinearmovehead-call }

``` python
def __call__(self, x_sq: jax.Array, recent_attn: jax.Array | None = None) -> jax.Array
```

Return `(B, 4352)` move logits in vocabulary order. Add the weighted recent-attention residual
when enabled and supplied, then append the rank-7 to rank-8 promotion logits.

## `EffortMoveResidual` { #effortmoveresidual }

``` python
class EffortMoveResidual(nnx.Module)
```

Low-rank correction that yields one move policy per effort bucket from a shared transformer
stream.

### `EffortMoveResidual.__init__` { #effortmoveresidual-init }

``` python
def __init__(self, cfg: ModelConfig, *, rngs: nnx.Rngs)
```

Initialize origin and destination projections, promotion weights, and zero gates so every effort
bucket starts with the base move logits.

### `EffortMoveResidual.__call__` { #effortmoveresidual-call }

``` python
def __call__(self, x: jax.Array, base_logits: jax.Array) -> jax.Array
```

Add one low-rank correction per bucket to the base move logits. Return conditional move logits
of shape `(B, ponder_buckets, 4352)`.

## `ChessformerV2` { #chessformerv2 }

``` python
class ChessformerV2(nnx.Module)
```

Context-conditioned 64-square transformer with move, value, and effort heads, an optional
opponent reply head, and an optional joint move-effort model.

### `ChessformerV2.__init__` { #chessformerv2-init }

``` python
def __init__(self, cfg: ModelConfig, *, rngs: nnx.Rngs)
```

Build the context path, trunk, and selected heads. GAB requires a positive `gab_per_square_dim`.
Joint mode requires a positive residual rank and at least two effort buckets.

### `ChessformerV2._compute_ray_features` { #chessformerv2-compute-ray-features }

``` python
def _compute_ray_features(self, current_board: jax.Array) -> jax.Array
```

Count intervening occupied squares in the current board `(B, 64)`. Return `(B, 8, 64, 64)`
features for open rays and one-blocker rays across the four sliding directions.

### `ChessformerV2.__call__` { #chessformerv2-call }

``` python
def __call__(
    self,
    boards: jax.Array,
    self_elo: jax.Array,
    oppo_elo: jax.Array,
    *,
    rich_time: jax.Array | None = None,
    has_clock: jax.Array | None = None,
    board_meta: jax.Array | None = None,
    ep_square_idx: jax.Array | None = None,
    self_title: jax.Array | None = None,
    oppo_title: jax.Array | None = None,
    game_format: jax.Array | None = None,
    clk_left: jax.Array | None = None,
    legal: jax.Array | None = None,
    deterministic: bool = True,
    rng: jax.Array | None = None,
    return_aux: bool = False
)
```

Predict from relative board history `(B, history, 64)`, two rating vectors, and optional
[batch features](../data/pipeline.md). Missing board, title, format, and clock metadata use
zero-valued defaults, except the en-passant index which defaults to `-1`.

Return move scores `(B, 4352)`, loss/draw/win logits `(B, 3)`, and estimated thinking seconds
`(B,)`. Joint mode marginalizes effort after within-bucket legal normalization and averages
bucket seconds when `clk_left` is given. With no clock vector, the effort mean is scaled by 10.
With `return_aux=True`, append a dictionary containing `ponder_logits` and `ponder_effort`,
plus `conditional_move_logits` in joint mode and `reply_logits` when the reply head is enabled.

#### `ChessformerV2.__call__._ckpt_blk` { #chessformerv2-call-ckpt-blk }

``` python
def _ckpt_blk(b_st, x_in, cl_in, gw_in, rf_in, r_in)
```

Rematerialize a stochastic encoder block during differentiation. Merge its state into the split
graph, then call the block with its dropout key.

#### `ChessformerV2.__call__._ckpt_blk_det` { #chessformerv2-call-ckpt-blk-det }

``` python
def _ckpt_blk_det(b_st, x_in, cl_in, gw_in, rf_in)
```

Rematerialize a deterministic encoder block, merging its state and calling it with dropout
disabled.
