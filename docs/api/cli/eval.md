---
title: Evaluate a checkpoint
description: Evaluate a local or released checkpoint.
---

# `chessforge.cli.eval`

``` bash
python -m chessforge.cli.eval \
  --config configs/maia3_5m.yaml --test_glob 'eval-shards/*.array_record' \
  --out eval.json --set workdir=runs/maia3-5m
```

## `_make_mask_transform` { #make-mask-transform }

``` python
def _make_mask_transform(
    mask_clock: bool, mask_titles: bool, mask_format: bool, mask_markov: bool
)
```

Return a batch transform for the selected clock, title, format, and board-state ablations.
Return `None` when no mask is enabled.

### `_make_mask_transform._transform` { #make-mask-transform-transform }

``` python
def _transform(b: dict[str, np.ndarray]) -> dict[str, np.ndarray]
```

Shallow-copy the batch and replace clock features, titles, format, or board metadata as
requested. Board-state masking also sets en-passant indices to `-1`. Raw `clk_left` stays in the
batch.

## `main` { #main }

``` python
def main()
```

Run evaluation with a local Orbax checkpoint or a released Maia-3 preset. Accept YAML overrides,
an explicit test glob, and optional context ablations. Process zero prints overall metrics and
can write the full result to JSON.
