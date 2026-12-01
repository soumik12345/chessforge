---
title: Joint move and effort
description: Marginalize or sample the joint move and effort distribution.
---

# `chessforge.models.joint_time`

The predicted joint distribution factors into an effort prior and one move distribution per effort bucket. Marginalizing produces a policy available before observed thinking time is known. To simulate both outputs, sample effort first and then sample a move from that bucket.

!!! note "Playable positions"

    Supply at least one legal move when sampling. An all-false mask has a numerical fallback for padded and terminal rows.

## `joint_move_log_probs` { #joint-move-log-probs }

``` python
def joint_move_log_probs(
    ponder_logits: jax.Array,
    conditional_move_logits: jax.Array,
    legal: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]
```

Take effort logits `(B, K)`, conditional move logits `(B, K, V)`, and an optional legal mask
`(B, V)`. Normalize over moves within each effort bucket, then marginalize using the predicted
effort prior. Return `(marginal_logp, conditional_logp)` with shapes `(B, V)` and `(B, K, V)`.
An all-false legal row falls back to the full vocabulary for numerical stability. Inconsistent
or empty bucket and move dimensions raise `ValueError`.

## `sample_joint_move_time` { #sample-joint-move-time }

``` python
def sample_joint_move_time(
    rng: jax.Array,
    ponder_logits: jax.Array,
    conditional_move_logits: jax.Array,
    clk_left: jax.Array,
    legal: jax.Array | None = None,
) -> dict[str, jax.Array]
```

Sample an effort bucket, then sample a move from its conditional policy using split JAX keys.
Return `move`, `effort_bucket`, `ponder_effort` (bucket center), and `ponder_sec`, each shaped
`(B,)`. Convert the bucket center to seconds with the pre-move clock. A nonfinite or nonpositive
clock is treated as one second.
