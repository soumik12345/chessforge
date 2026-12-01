---
title: Input pipeline
description: Read, featurize, shard, and batch position records.
---

# `chessforge.data.pipeline`

Training reads with `FastShardIterator`. Evaluation uses Grain and pads to full per-host batches so every host can enter the same JAX steps.

| Batch keys | Shape | Meaning |
| --- | --- | --- |
| `board` | `(B, history, 64)` | Side-to-move piece codes, with the current board last |
| `time_info`, `rich_time`, `board_meta` | `(B, 3)`, `(B, 6)`, `(B, 8)` | Legacy clock values divided by 100, V2 clock features, and V2 board-state flags |
| `self_elo`, `oppo_elo`, `game_elo`, `self_title`, `oppo_title`, `game_format` | `(B,)` | Player ratings, average rating, title tiers, and format ID |
| `has_clock`, `clk_left`, `ep_square_idx` | `(B,)` | Clock availability, pre-move own clock seconds, and relative en-passant square or `-1` |
| `move`, `value`, `ponder`, `next_move`, `sf_move`, `sf_cp_loss` | `(B,)` | Supervised move, outcome and time targets, reply target, and engine annotations |
| `legal` | `(B, 4352)` | Boolean move vocabulary mask when enabled |
| `weight` | `(B,)` | One for real rows and zero for padding |

## `list_files` { #list-files }

``` python
def list_files(pattern: str) -> list[str]
```

Expand a local or `gs://` glob and return paths in sorted order. An empty pattern returns an
empty list.

## `stage_files` { #stage-files }

``` python
def stage_files(files: list[str], cache_dir: str) -> list[str]
```

Return shard paths with remote `gs://` files replaced by local cached copies when `cache_dir` is
set. Reuse existing cached files and move completed temporary downloads into place.

## `_build_rich_time_and_meta` { #build-rich-time-and-meta }

``` python
def _build_rich_time_and_meta(
    base_s: np.ndarray,
    inc_s: np.ndarray,
    clk_left: np.ndarray,
    opp_clk_left: np.ndarray,
    prev_opp_ponder: np.ndarray,
    has_clock: np.ndarray,
    stm: np.ndarray,
    castling: np.ndarray,
    ep_file: np.ndarray,
    rep_count: np.ndarray,
)
```

Return `(rich_time, board_meta, ep_sq)` from pre-move inputs. The six clock features are
normalized log base, increment, own clock, opponent clock, twice the own-minus-opponent
log-clock difference, and previous opponent effort in seconds after log scaling. Multiply them
by `has_clock`. The eight board flags cover side to move, four castling rights, en passant, and
two repetition thresholds. The en-passant square is `40 + file` or `-1`.

## `featurize_records_batch` { #featurize-records-batch }

``` python
def featurize_records_batch(
    rec: np.ndarray,
    legal_idx: np.ndarray,
    history: int,
    stored_history: int,
    history_mask_prob: float,
    rng: np.random.Generator,
) -> dict[str, np.ndarray]
```

Turn v3 structured records `(B,)` and padded legal indices into a batch dictionary. Slice the
latest `history` boards from `stored_history`, optionally shorten history, orient each board to
its side to move, and build dense legal masks. Records without stored legal moves receive an
all-true mask.

## `FastShardIterator` { #fastsharditerator }

Infinite local-batch iterator that buffers active ArrayRecord shards in RAM. Within each epoch
it consumes every valid record once, with no replacement, and a batch can cross into the next
epoch.

### `FastShardIterator.__init__` { #fastsharditerator-init }

``` python
def __init__(
    self,
    files: list[str],
    batch_size: int,
    history: int,
    history_mask_prob: float = 0.0,
    seed: int = 0,
    buffer_shards: int = 8,
    stored_history: int | None = None,
)
```

Configure shard buffering, shuffles, and history masking, then start epoch zero. The buffer is
capped at the number of files and must have at least one slot. The reader uses the on-disk
history header and trims to `history`. The accepted `stored_history` argument has no effect.

### `FastShardIterator._start_epoch` { #fastsharditerator-start-epoch }

``` python
def _start_epoch(self, epoch: int, *, file_idx=None, slot_indices=None, positions=None)
```

Shuffle shard order deterministically for the epoch, load or reuse active shards, rebuild
cursors and per-shard permutations, and start prefetch. Accept saved file and slot cursors on
restore. Raise `RuntimeError` if all shards are empty.

### `FastShardIterator._permutation` { #fastsharditerator-permutation }

``` python
def _permutation(self, file_idx: int, size: int)
```

Derive a reproducible permutation of `size` positions using the run seed, epoch, and shuffled
file index.

### `FastShardIterator._prefetch` { #fastsharditerator-prefetch }

``` python
def _prefetch(self)
```

Queue upcoming shard reads on the background loader when files remain outside the active buffer.

### `FastShardIterator._load_shard` { #fastsharditerator-load-shard }

``` python
def _load_shard(self, path: str) -> tuple[np.ndarray, np.ndarray]
```

Read a shard, upgrade v2 records to v3, pad or truncate legal index rows to 224 entries, and
keep the most recent requested boards. Each shard is expected to share a version and stored
history across its records. Raise `ValueError` for unsupported versions or insufficient history.

### `FastShardIterator._refill_slot` { #fastsharditerator-refill-slot }

``` python
def _refill_slot(self, s: int)
```

Consume pending shard reads in order until a nonempty replacement is found, then reset the slot
cursor. An exhausted slot stays exhausted when no more shards remain in the epoch.

### `FastShardIterator.__iter__` { #fastsharditerator-iter }

``` python
def __iter__(self)
```

Return the iterator itself for Python's iterator protocol.

### `FastShardIterator.__next__` { #fastsharditerator-next }

``` python
def __next__(self) -> dict[str, np.ndarray]
```

Draw exactly `batch_size` records across active shards, refill exhausted slots, and featurize
the result. Any records from the previous epoch precede records from the next epoch in a
spanning batch.

### `FastShardIterator.get_state` { #fastsharditerator-get-state }

``` python
def get_state(self) -> dict
```

Return the epoch, next-file cursor, active shard indices and positions, and both random
generator states for checkpointing.

### `FastShardIterator.set_state` { #fastsharditerator-set-state }

``` python
def set_state(self, state: dict)
```

Restore cursors and RNGs from a saved state. Exact restoration requires the same files, seed,
and buffer size. Legacy states with only a file cursor restore at shard granularity.

## `empty_batch` { #empty-batch }

``` python
def empty_batch(
    batch_size: int, history: int, with_legal: bool = True
) -> dict[str, np.ndarray]
```

Build a correctly shaped batch of zero-weight examples. Fill missing move and en-passant values
with `-1` and include an all-true legal mask when requested.

## `FeaturizeTransform` { #featurizetransform }

``` python
class FeaturizeTransform(pygrain.RandomMapTransform)
```

Grain random-map transform that turns one v2 or v3 payload into NumPy model features and targets
for evaluation.

### `FeaturizeTransform.__init__` { #featurizetransform-init }

``` python
def __init__(
    self, history: int, history_mask_prob: float = 0.0, with_legal: bool = False
)
```

Configure requested history, optional random history shortening, and whether to produce a dense
legal mask.

### `FeaturizeTransform.random_map` { #featurizetransform-random-map }

``` python
def random_map(self, raw: bytes, rng: np.random.Generator)
```

Decode and orient one position using the supplied RNG for history augmentation. Return feature
arrays without a batch dimension, and raise `ValueError` if the stored history is shorter than
requested.

## `_host_dataset` { #host-dataset }

``` python
def _host_dataset(pattern: str, cache_dir: str)
```

Construct a Grain map dataset for the current JAX process. Partition by file when enough shards
exist and otherwise by record. Stage remote files if configured and raise `FileNotFoundError`
for an empty glob.

## `make_train_iterator` { #make-train-iterator }

``` python
def make_train_iterator(
    data_cfg, history: int, *, pattern: str | None = None, seed: int | None = None
)
```

Return `(iterator, local_position_count)` for the current process. The count is exact when all
local shards fit in the buffer and estimated otherwise. Require the global batch size to divide
evenly across processes. Partition files when there are enough shards for every process.

## `_pad` { #pad }

``` python
def _pad(batch: dict, size: int) -> dict
```

Extend a short batch to `size` with zero-weight rows and field-specific defaults, including true
legal masks and `-1` for missing reply, Stockfish, and en-passant data.

## `eval_batches` { #eval-batches }

``` python
def eval_batches(
    pattern: str,
    history: int,
    global_batch_size: int,
    cache_dir: str = "",
    max_batches: int | None = None,
    read_threads: int = 16,
)
```

Yield deterministic per-host evaluation batches with legal masks. Use a shared batch count
across hosts, padding short batches and supplying zero-weight batches to hosts that run out
first. A positive `max_batches` caps the shared count.
