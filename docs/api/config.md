---
title: Configuration
description: Model, dataset, optimizer, and training configuration.
---

# `chessforge.config`

Load training runs from YAML. Dotted overrides use YAML values, so booleans, numbers, lists, and mappings keep their types.

``` python
from chessforge.config import load_train_config

cfg = load_train_config(
    None,
    ["model=chessforge-v2-5m", "data.global_batch_size=256", "optim.schedule=cosine"],
)
```

## `ModelConfig` { #modelconfig }

Frozen dataclass for the architecture and its tensor dimensions. `history` includes the current
board. The V2 options begin at `num_registers`. A positive `num_registers` selects a two-query
readout, while zero selects mean pooling.

| Field | Type | Default | Meaning |
| --- | --- | --- | --- |
| `name` | `str` | `"maia3-5m"` | Model preset name or display label. |
| `arch` | `str` | `"chessformer"` | Model registry key. |
| `history` | `int` | `8` | Number of boards, including the current position. |
| `include_time_info` | `bool` | `False` | Concatenate the three legacy time features to V1 tokens. |
| `dim_emb` | `int` | `128` | Width of each V1 Elo embedding. |
| `dim_vit` | `int` | `256` | Transformer token width. |
| `num_blocks` | `int` | `8` | Number of transformer encoder blocks. |
| `num_heads` | `int` | `8` | Number of attention heads per block. |
| `mlp_ratio` | `float` | `2.0` | Feed-forward width multiplier. |
| `dropout` | `float` | `0.0` | Dropout rate for training. |
| `head_hid_dim` | `int` | `256` | Hidden width of the prediction heads. |
| `pos_encoding` | `str` | `"gab"` | Positional encoding mode, one of `gab`, `relative`, or `absolute`. |
| `gab_gen_size` | `int` | `64` | Number of shared geometric attention templates. |
| `gab_per_square_dim` | `int` | `0` | Compression width per square. Zero selects pooled V1 GAB. |
| `gab_intermediate_dim` | `int` | `64` | Hidden width of the GAB generator. |
| `use_rms_norm` | `bool` | `True` | Select RMSNorm in the encoder blocks. |
| `omit_qkv_biases` | `bool` | `True` | Omit attention projection biases. |
| `activation` | `str` | `"gelu"` | Use GELU when set to `gelu` and ReLU otherwise in standard feed-forward blocks. |
| `elo_max` | `float` | `5000.0` | Upper Elo bound for V1 interpolation. |
| `compute_dtype` | `str` | `"bfloat16"` | JAX dtype name for model computation. |
| `param_dtype` | `str` | `"float32"` | JAX dtype name for stored parameters. |
| `num_registers` | `int` | `4` | Use two learned V2 readout queries when positive. |
| `use_swiglu` | `bool` | `True` | Use the gated V2 feed-forward network. |
| `use_qk_norm` | `bool` | `True` | Normalize V2 queries and keys independently. |
| `use_adaln` | `bool` | `True` | Condition V2 residual branches with adaptive normalization. |
| `use_ray_gab` | `bool` | `True` | Add occupancy and static relation biases to V2 GAB. |
| `use_attn_policy_residual` | `bool` | `True` | Add a learned mixture from recent attention logits to the V2 policy. |
| `use_opponent_reply_head` | `bool` | `True` | Enable the V2 auxiliary reply policy. |
| `ponder_buckets` | `int` | `16` | Number of effort buckets for V2. |
| `elo_num_basis` | `int` | `16` | Number of Gaussian bases for each Elo in V2. |
| `remat_blocks` | `bool` | `False` | Rematerialize V2 blocks during differentiation. |
| `use_joint_move_time` | `bool` | `False` | Predict an effort-conditioned V2 move distribution. |
| `joint_move_time_rank` | `int` | `16` | Rank of the joint policy correction. |

### `ModelConfig.dtype` { #modelconfig-dtype }

``` python
@property
def dtype(self)
```

Return the JAX dtype described by `compute_dtype`. This property imports JAX when accessed.

### `ModelConfig.pdtype` { #modelconfig-pdtype }

``` python
@property
def pdtype(self)
```

Return the JAX dtype described by `param_dtype`. This property imports JAX when accessed.

## `DataConfig` { #dataconfig }

Dataset globs, batch sizes, augmentation, and input settings. `global_batch_size` covers all
hosts for one optimizer update. See the [input pipeline](data/pipeline.md) for the readers and
the settings each consumes.

| Field | Type | Default | Meaning |
| --- | --- | --- | --- |
| `train_glob` | `str` | `""` | ArrayRecord training shard glob. |
| `anneal_glob` | `str` | `""` | Optional training glob to switch to late in the run. |
| `anneal_start_frac` | `float` | `0.8` | Fraction of total steps at which to switch training globs. |
| `val_glob` | `str` | `""` | Optional validation shard glob. |
| `test_glob` | `str` | `""` | Optional test shard glob. |
| `global_batch_size` | `int` | `1024` | Positions per optimizer update across hosts. |
| `eval_batch_size` | `int` | `2048` | Evaluation batch size across hosts. |
| `history_mask_prob` | `float` | `0.05` | Probability of randomly shortening each training history. |
| `shuffle_seed` | `int` | `0` | Base seed for training shard and record shuffles. |
| `num_workers` | `int` | `16` | Worker-count setting. The fast training iterator uses its own reader pool. |
| `read_threads` | `int` | `16` | Grain evaluation read thread count. |
| `prefetch_buffer_size` | `int` | `256` | Prefetch-size setting. The current readers use fixed prefetch limits. |
| `local_cache_dir` | `str` | `""` | Optional local directory for staging Google Cloud Storage shards. |
| `val_batches` | `int` | `50` | Maximum batches per validation pass. |

## `OptimConfig` { #optimconfig }

AdamW, gradient clipping, schedule, and accumulation settings. Schedule lengths use optimizer
steps. `min_lr` is the cosine floor and `decay_frac` applies to the `wsd` schedule.

| Field | Type | Default | Meaning |
| --- | --- | --- | --- |
| `lr` | `float` | `5e-05` | Peak learning rate. |
| `min_lr` | `float` | `1e-05` | Minimum rate for cosine decay. |
| `weight_decay` | `float` | `1e-06` | AdamW weight decay. |
| `grad_clip_norm` | `float` | `3.5` | Global gradient-norm clipping threshold. |
| `warmup_steps` | `int` | `1000` | Number of linear warmup steps. |
| `cosine_cycle_steps` | `int` | `50000` | Cycle length for `cyclic_cosine`. |
| `schedule` | `str` | `"cyclic_cosine"` | Schedule name, one of `cyclic_cosine`, `wsd`, or `cosine`. |
| `decay_frac` | `float` | `0.2` | Fraction of steps assigned to WSD cosine decay. |
| `b1` | `float` | `0.9` | Adam first-moment coefficient. |
| `b2` | `float` | `0.999` | Adam second-moment coefficient. |
| `eps` | `float` | `1e-08` | Adam denominator stability constant. |
| `total_steps` | `int` | `1000000` | Optimizer step limit. |
| `grad_accum_steps` | `int` | `1` | Number of microbatches per optimizer update. |

## `TrainConfig` { #trainconfig }

Run settings that select a model preset, supply model overrides, and combine data and optimizer
settings with loss weights, checkpoint location, and logging intervals. A positive
`joint_time_coef` requires joint move-time V2.

| Field | Type | Default | Meaning |
| --- | --- | --- | --- |
| `model` | `str` | `"maia3-5m"` | Model preset name. |
| `model_overrides` | `dict` | `dict()` | Fields passed over the selected preset values. |
| `data` | `DataConfig` | `DataConfig()` | Input and evaluation dataset settings. |
| `optim` | `OptimConfig` | `OptimConfig()` | Optimizer and learning rate settings. |
| `policy_coef` | `float` | `1.0` | Weight for move cross-entropy. |
| `value_coef` | `float` | `0.1` | Weight for game-outcome cross-entropy. |
| `ponder_coef` | `float` | `0.0` | Weight for the scalar or bucketed ponder objective. |
| `reply_coef` | `float` | `0.0` | Weight for the opponent reply objective. |
| `label_smoothing` | `float` | `0.0` | Policy target mass distributed across the legal move set. |
| `dpo_coef` | `float` | `0.0` | Weight for the human-versus-engine preference loss. |
| `dpo_beta` | `float` | `0.2` | Scaling factor for the preference margin. |
| `kl_coef` | `float` | `0.0` | Weight for the KL anchor from the reference policy to the trained policy. |
| `freeze_value_head` | `bool` | `False` | Zero value-head gradients and optimizer updates. |
| `sf_max_cp_loss` | `float` | `35.0` | Maximum known centipawn loss for using a Stockfish disagreement. |
| `init_from_checkpoint` | `str` | `""` | External Orbax checkpoint directory for initial or reference weights. |
| `init_from_step` | `int \| None` | `None` | External checkpoint step. Use the latest when omitted. |
| `mask_illegal_in_loss` | `bool` | `True` | Apply the legal-move mask during policy loss. |
| `seed` | `int` | `42` | Model initialization and training RNG seed. |
| `workdir` | `str` | `"/tmp/maia3_run"` | Run directory for configuration, checkpoints, and iterator state. |
| `log_every` | `int` | `100` | Training metric interval in optimizer steps. |
| `eval_every` | `int` | `10000` | Validation interval in optimizer steps. |
| `test_every` | `int` | `50000` | Test interval in optimizer steps. |
| `ckpt_every` | `int` | `10000` | Checkpoint interval in optimizer steps. |
| `keep_checkpoints` | `int` | `3` | Retention limit for Orbax checkpoints. |
| `wandb_project` | `str` | `""` | Optional W&B project name, which enables run logging. |
| `joint_time_coef` | `float` | `0.0` | Weight for posterior effort cross-entropy in joint mode. |

## `_from_dict` { #from-dict }

``` python
def _from_dict(cls, d: dict[str, Any])
```

Build a dataclass instance from a mapping, recursively constructing nested dataclasses where the
type hints identify them. Missing keys use dataclass defaults and unknown keys raise
`ValueError`.

## `_apply_override` { #apply-override }

``` python
def _apply_override(d: dict, override: str)
```

Apply a dotted `key=value` override in place, creating intermediate dictionaries and parsing the
right-hand side with YAML. An override without `=` raises `ValueError`.

## `load_train_config` { #load-train-config }

``` python
def load_train_config(
    path: str | None, overrides: list[str] | None = None
) -> TrainConfig
```

Read a training YAML mapping, apply overrides in the supplied order, and return a `TrainConfig`.
Pass `None` for the path to start with defaults.

## `config_to_dict` { #config-to-dict }

``` python
def config_to_dict(cfg) -> dict
```

Recursively convert a configuration dataclass into a dictionary via `dataclasses.asdict`.
