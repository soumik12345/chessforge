---
title: Learning-rate schedules
description: Construct JAX learning-rate schedules.
---

# `chessforge.train.schedule`

Construct JAX learning-rate schedules.

## `maia3_lr_schedule` { #maia3-lr-schedule }

``` python
def maia3_lr_schedule(peak: float, minimum: float, warmup: int, cycle: int)
```

Return a JAX-compatible callable for linear warmup followed by a repeating cosine decay. Each
cycle starts at `peak` and approaches `minimum` before resetting.

### `maia3_lr_schedule.schedule` { #maia3-lr-schedule-schedule }

``` python
def schedule(step)
```

Compute the rate at a zero-based optimizer step, using the post-warmup step modulo the cycle
length for the cosine phase.

## `wsd_lr_schedule` { #wsd-lr-schedule }

``` python
def wsd_lr_schedule(
    peak: float, minimum: float, warmup: int, total_steps: int, decay_frac: float = 0.2
)
```

Return a warmup, stable, decay schedule. Keep the peak rate after warmup until the final
`decay_frac` of the run, rounded to at least one step, then decay to the minimum.

### `wsd_lr_schedule.schedule` { #wsd-lr-schedule-schedule }

``` python
def schedule(step)
```

Compute the rate at a zero-based step and clamp decay progress between zero and one.

## `cosine_lr_schedule` { #cosine-lr-schedule }

``` python
def cosine_lr_schedule(peak: float, minimum: float, warmup: int, total_steps: int)
```

Return a single cosine schedule that warms up to `peak`, decays to `minimum` by `total_steps`,
and stays there.

### `cosine_lr_schedule.schedule` { #cosine-lr-schedule-schedule }

``` python
def schedule(step)
```

Compute the learning rate for a JAX scalar or array of steps, choosing linear warmup or the
clamped cosine phase.

## `build_lr_schedule` { #build-lr-schedule }

``` python
def build_lr_schedule(o)
```

Select the schedule from an optimizer configuration using a case-insensitive name. Supported
values are `cyclic_cosine`, `wsd`, and `cosine`. Other values raise `ValueError`.
