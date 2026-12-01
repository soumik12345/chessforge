---
title: Position records
description: Binary position serialization and legacy-format upgrades.
---

# `chessforge.data.records`

Each payload starts with one version byte and one history-length byte, followed by a fixed-width structured record and a variable-length suffix of `int16` legal move indices.

| Stored data | Convention |
| --- | --- |
| `boards`, `n_hist`, `stm` | Absolute piece codes from oldest to current, count of real past boards, and current side to move (0 White, 1 Black) |
| `move`, `value`, `next_move` | Current move index, loss/draw/win label, and opponent reply in the opponent's frame (`-1` if missing) |
| `clk_left`, `opp_clk_left`, `ponder`, `prev_opp_ponder` | Clock values and elapsed thinking times in seconds, with NaN for unknown elapsed times |
| `castling`, `ep_file`, `rep_count` | Relative castling rights, legal en-passant file (`-1` if absent), and prior repetitions capped at two |
| `self_title`, `oppo_title`, `game_format`, `has_clock` | Title tiers, format category, and clock availability |
| `sf_move`, `sf_cp_loss`, `n_legal` | Stockfish move in the current player's frame and human loss in centipawns (both `-1` when absent), then the legal suffix length |

!!! note "Legacy shards"

    Version 3 is the write format. Both versions 2 and 3 are accepted by the readers, which convert legacy fields to the current layout on read.

## `position_dtype_v2` { #position-dtype-v2 }

``` python
def position_dtype_v2(history: int) -> np.dtype
```

Return the cached NumPy structured dtype for a legacy v2 position with `history` absolute
boards. The dtype covers only the fixed-width record body.

## `position_dtype` { #position-dtype }

``` python
def position_dtype(history: int, version: int = FORMAT_VERSION) -> np.dtype
```

Return the cached fixed-width record dtype for `history` boards. The default is v3, and version
2 selects the legacy layout. Unsupported versions raise `ValueError`.

## `upgrade_v2_to_v3` { #upgrade-v2-to-v3 }

``` python
def upgrade_v2_to_v3(arr_v2: np.ndarray, history: int) -> np.ndarray
```

Copy old fields into a v3 structured array with the same shape. Populate the opponent clock from
the stored own clock, mark the record as clocked, and use zeroes or missing-value sentinels for
fields absent in v2.

## `encode_position` { #encode-position }

``` python
def encode_position(
    *,
    boards,
    n_hist,
    stm,
    move,
    self_elo,
    oppo_elo,
    value,
    ply,
    clk_left=0.0,
    opp_clk_left=None,
    ponder=np.nan,
    prev_opp_ponder=np.nan,
    base_time=0,
    increment=0,
    castling=0,
    ep_file=-1,
    rep_count=0,
    self_title=0,
    oppo_title=0,
    game_format=0,
    has_clock=1,
    next_move=-1,
    sf_move=-1,
    sf_cp_loss=-1,
    legal=None
) -> bytes
```

Serialize a keyword-only position as v3 bytes. Supply absolute boards shaped `(history, 64)` in
oldest-to-current order, current side to move (0 White or 1 Black), a side-to-move move index,
ratings, result label, and ply. Clock inputs use seconds. Optional `legal` indices are written
as a trailing `int16` array. The encoder clips selected fields to their storage range and caps
repetition counts at two.

## `encode_record_struct` { #encode-record-struct }

``` python
def encode_record_struct(rec_scalar: np.void, legal: np.ndarray) -> bytes
```

Serialize an existing v3 structured scalar with the supplied legal indices. Infer history from
the scalar's `boards` field and write a new `n_legal` count from the given array.

## `decode_position` { #decode-position }

``` python
def decode_position(raw: bytes)
```

Return `(record, legal_indices)` from a payload. The record is a v3 NumPy structured scalar,
upgrading v2 inputs on read. Legal indices are a trailing `int16` view. Unknown versions raise
`ValueError`.
