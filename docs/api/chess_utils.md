---
title: Chess encodings
description: Move vocabulary, board encodings, and square geometry.
---

# `chessforge.chess_utils`

Move indices use a side-to-move frame. The active player moves toward rank 8 in that frame, so a move such as Black's `e7e5` maps to the same index as White's `e2e4`. Legal move indices, policy arrays, and decoded move text all use the same vocabulary.

``` python
import chess

from chessforge.chess_utils import index_to_uci, mirror_uci, stm_move_index

move = chess.Move.from_uci("e7e5")
index = stm_move_index(move, chess.BLACK)
assert index_to_uci(index) == "e2e4"
assert mirror_uci(index_to_uci(index)) == "e7e5"
```

## `parse_title_tier` { #parse-title-tier }

``` python
def parse_title_tier(title: str | None) -> int
```

Normalize a title by trimming whitespace and uppercasing. Return an official tier from 1 to 4 or
0 for missing or unrecognized titles, including `BOT`.

## `is_official_title` { #is-official-title }

``` python
def is_official_title(title: str | None) -> bool
```

Return whether the normalized title is in the official human title mapping.

## `infer_game_format` { #infer-game-format }

``` python
def infer_game_format(headers: dict) -> int
```

Return blitz (0), rapid (1), or over-the-board classical (2). Event markers take priority.
Otherwise estimate duration as base seconds plus 40 increments, with rapid starting at 600
seconds and classical at 1500. The fallback is classical for non-Lichess headers without a
plus-format time control and blitz otherwise.

## `all_moves` { #all-moves }

``` python
def all_moves() -> list[str]
```

Build the 4,352-entry Maia-3 move vocabulary in index order. The first 4,096 entries enumerate
every from/to pair in square order. The remaining 256 enumerate rank-7 to rank-8 promotions in
source-file, destination-file, then `qrbn` order.

## `mirror_uci` { #mirror-uci }

``` python
def mirror_uci(uci: str) -> str
```

Flip the ranks of both UCI squares while preserving files and any promotion suffix. Expects
ordinary coordinate move text such as `e2e4`.

## `move_index` { #move-index }

``` python
def move_index(uci: str) -> int
```

Look up an already oriented UCI move string in the vocabulary. Unknown strings raise `KeyError`.

## `index_to_uci` { #index-to-uci }

``` python
def index_to_uci(idx: int) -> str
```

Look up an index in the vocabulary and return side-to-move UCI text. Mirror that text to recover
absolute coordinates when Black moves.

## `stm_move_index` { #stm-move-index }

``` python
def stm_move_index(move: chess.Move, turn: bool) -> int
```

Convert a python-chess move to its vocabulary index, flipping ranks when `turn` is Black.

## `board_codes` { #board-codes }

``` python
def board_codes(board: chess.Board) -> np.ndarray
```

Encode the absolute board as a length-64 `int8` array in python-chess square order. Empty
squares are 0, White pieces are 1–6, and Black pieces are 7–12, each ordered pawn, knight,
bishop, rook, queen, king.

## `castling_mask` { #castling-mask }

``` python
def castling_mask(board: chess.Board) -> int
```

Pack castling rights into four bits, in least-to-most-significant order as own kingside, own
queenside, opponent kingside, and opponent queenside.

## `ep_file` { #ep-file }

``` python
def ep_file(board: chess.Board) -> int
```

Return the en-passant target file from 0 to 7 when a legal en-passant capture exists. Return
`-1` otherwise.

## `legal_move_indices` { #legal-move-indices }

``` python
def legal_move_indices(board: chess.Board) -> np.ndarray
```

Return sorted `int16` indices of legal moves represented in the vocabulary. The result uses the
side-to-move orientation and is empty when no such move exists.

## `value_label` { #value-label }

``` python
def value_label(result: str, white_to_move: bool) -> int
```

Map a completed game result to loss (0), draw (1), or win (2) for the specified side. Pass one
of `1-0`, `0-1`, or `1/2-1/2`.

## `to_relative_codes` { #to-relative-codes }

``` python
def to_relative_codes(codes: np.ndarray, stm: int, n_hist: int) -> np.ndarray
```

Copy absolute boards shaped `(history, 64)` from oldest to current and orient each board to its
own side to move. `stm` is 0 for White or 1 for Black on the current board. Black-to-move slices
swap colors and flip ranks, and missing history repeats the earliest available oriented board.
`n_hist` counts real past boards.

## `build_board_geometry` { #build-board-geometry }

``` python
def build_board_geometry()
```

Return `(ray_between, ray_dir_mask, pair_rel, sq_coords)`. The arrays mark intervening squares
`(64, 4096)`, four ray directions `(4, 64, 64)`, static pair relations `(64, 64)`, and
normalized file, rank, light-square flag, and center proximity `(64, 4)`.
