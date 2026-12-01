---
title: Training losses
description: Move, outcome, effort, reply, and preference objectives.
---

# `chessforge.train.losses`

Negative log-likelihood (NLL) terms use the position weight from the batch. V2 effort labels use the clipped ratio `log1p(ponder_seconds) / log1p(clock_seconds)`, with the clock clamped to at least one second after validity checks.

With unit policy and joint-time coefficients and no label smoothing, the joint objective combines the marginal move loss with posterior effort cross-entropy. Clockless positions contribute only the marginal move term to this objective.

## `hl_gauss_ponder_targets` { #hl-gauss-ponder-targets }

``` python
def hl_gauss_ponder_targets(
    num_buckets: int,
    ponder_sec: jax.Array,
    clk_left: jax.Array,
    has_clock: jax.Array,
    w: jax.Array,
) -> tuple[jax.Array, jax.Array]
```

Convert observed seconds to clipped log-ratio effort, then integrate a Gaussian of standard
deviation `0.75 / num_buckets` over evenly spaced bins in `[0, 1]` and renormalize. Return
targets `(B, K)` and effective weights `(B,)`. Rows need finite nonnegative ponder seconds, a
valid clock flag, more than half a second on the clock, and positive finite weight. A
nonpositive bucket count raises `ValueError`.

## `hl_gauss_ponder_loss` { #hl-gauss-ponder-loss }

``` python
def hl_gauss_ponder_loss(
    ponder_logits: jax.Array,
    ponder_sec: jax.Array,
    clk_left: jax.Array,
    has_clock: jax.Array,
    w: jax.Array,
) -> tuple[jax.Array, jax.Array]
```

Calculate weighted soft-label cross-entropy over effort bins. Return the mean, using a
denominator of at least one, and the total valid label weight.

## `joint_time_nll_sums` { #joint-time-nll-sums }

``` python
def joint_time_nll_sums(
    ponder_logits: jax.Array,
    conditional_move_logp: jax.Array,
    batch: dict,
    w: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]
```

Combine the effort prior and the conditional log probability of each row's played move to
evaluate the joint distribution and the posterior over effort. Return weighted joint NLL sum,
weighted posterior effort NLL sum, and valid clock weight.

## `maia3_loss` { #maia3-loss }

``` python
def maia3_loss(
    logits_move: jax.Array,
    logits_value: jax.Array,
    ponder: jax.Array,
    batch: dict,
    *,
    aux: dict | None = None,
    ref_logits_move: jax.Array | None = None,
    policy_coef: float = 1.0,
    value_coef: float = 0.1,
    ponder_coef: float = 0.0,
    joint_time_coef: float = 0.0,
    reply_coef: float = 0.0,
    label_smoothing: float = 0.0,
    dpo_coef: float = 0.0,
    dpo_beta: float = 0.2,
    kl_coef: float = 0.0,
    sf_max_cp_loss: float = 35.0,
    mask_illegal: bool = True
)
```

Return `(total, metrics)` from weighted policy and outcome cross-entropy, with optional legal
masking and label smoothing. Joint mode uses the marginal move policy and can add posterior
effort loss on clocked rows. Optional terms cover V1 scalar ponder regression, V2 effort-bucket
cross-entropy, opponent reply, engine-move preference, and a reference-policy KL anchor. Engine
comparisons require a distinct recorded Stockfish move and an acceptable or unknown centipawn
loss. Metrics include individual active losses and policy and value accuracy.
