---
title: Demonstrate joint move and effort
description: Fit and sample a tiny synthetic joint model.
---

# `chessforge.cli.demo_joint_time`

``` bash
python -m chessforge.cli.demo_joint_time --steps 100
```

The synthetic labels illustrate the joint objective and sampling mechanics.

## `main` { #main }

``` python
def main()
```

Train a tiny joint model on synthetic fast `e2e4` and slow `d2d4` labels from identical boards
and pre-move inputs. Print before/after joint NLL, conditional and marginal probabilities, and
sampled move/time pairs as JSON. `--steps` must be positive.

### `main.objective` { #main-objective }

``` python
def objective(p)
```

Run the tiny model and compute the joint training loss on the synthetic batch with the
value-loss weight set to zero.

### `main.step` { #main-step }

``` python
def step(p, opt_state)
```

JIT-compiled Adam update. Return updated parameters, optimizer state, and the loss for this
step.
