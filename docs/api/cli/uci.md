---
title: Run the UCI engine
description: Play model-predicted moves through a UCI client.
---

# `chessforge.cli.uci`

``` bash
python -m chessforge.cli.uci --config configs/chessforge_joint_time_28m.yaml
```

Use the command as an engine executable with a UCI-compatible client, supplying a config that points to a trained checkpoint. Use `--released` without `--config` to load a released Maia-3 preset.

## `_probs_to_permille` { #probs-to-permille }

``` python
def _probs_to_permille(probs: list[float]) -> tuple[int, int, int]
```

Convert a normalized three-element probability vector to integer parts per thousand. Distribute
leftover counts by descending fractional remainder.

## `ChessforgeUCIEngine` { #chessforgeuciengine }

Universal Chess Interface engine that ranks human move predictions with a chess model and can
sample among candidates using a one-ply value check.

### `ChessforgeUCIEngine.__init__` { #chessforgeuciengine-init }

``` python
def __init__(self, args)
```

Load a configured Orbax checkpoint or a released Maia-3 model, construct the inference callable,
set Elo and sampling options from parsed CLI arguments, and initialize the game state.

#### `ChessforgeUCIEngine.__init__._infer` { #chessforgeuciengine-init-infer }

``` python
def _infer(params, batch)
```

Merge the stored NNX graph with model parameters and run deterministic inference with auxiliary
outputs under JIT.

### `ChessforgeUCIEngine._reset_game` { #chessforgeuciengine-reset-game }

``` python
def _reset_game(self)
```

Reset the board to the standard start, clear repetition and pending-search state, and seed the
history with the opening board.

### `ChessforgeUCIEngine._make_single_batch` { #chessforgeuciengine-make-single-batch }

``` python
def _make_single_batch(
    self,
    board: chess.Board,
    codes_seq: list[np.ndarray],
    rep_c: int,
    self_elo: float,
    oppo_elo: float,
    self_title: int,
    oppo_title: int,
    clk_self: float,
    clk_opp: float,
    has_clk: float,
) -> dict[str, np.ndarray]
```

Construct one inference row from the recent absolute boards and pre-move context. Include a
legal mask for joint V2 inference and supply zero for the previous opponent ponder time.

### `ChessforgeUCIEngine._idx_to_legal_move` { #chessforgeuciengine-idx-to-legal-move }

``` python
def _idx_to_legal_move(self, idx: int) -> chess.Move | None
```

Decode a vocabulary index in the current board's orientation. Return a python-chess move if it
parses and is legal, or `None` otherwise.

### `ChessforgeUCIEngine._parse_go_clocks` { #chessforgeuciengine-parse-go-clocks }

``` python
def _parse_go_clocks(self, tokens: list[str]) -> tuple[float, float, float]
```

Read UCI clock and increment tokens in milliseconds and return own time, opponent time, and
clock availability in side-to-move order. Update the current increment when supplied. Missing
clock tokens or OTB format return zeroes.

### `ChessforgeUCIEngine.search` { #chessforgeuciengine-search }

``` python
def search(self, line: str)
```

Return `(chosen_move, candidates)` from the current legal policy. Score likely moves with a
one-ply model value readout, then choose greedily at nonpositive temperature or sample after
probability and value filtering. Candidate results include move, policy probability, expected
score, and win/draw/loss values. Terminal positions return `(None, [])`.

### `ChessforgeUCIEngine.cmd_position` { #chessforgeuciengine-cmd-position }

``` python
def cmd_position(self, line: str)
```

Parse `position startpos` or `position fen` with optional UCI moves. Replay them into a
temporary board and commit history and repetition state only after all supplied moves are legal.

### `ChessforgeUCIEngine.cmd_setoption` { #chessforgeuciengine-cmd-setoption }

``` python
def cmd_setoption(self, line: str)
```

Apply supported UCI option values for ratings, titles, format, sampling, and MultiPV. Ignore
unknown options or values that fail conversion, and clamp MultiPV to 1–20.

### `ChessforgeUCIEngine.run` { #chessforgeuciengine-run }

``` python
def run(self)
```

Read UCI commands from stdin until EOF or `quit`. Report handshake and readiness, update options
and positions, emit MultiPV information, and hold the best move until `stop` after `go
infinite`.

## `main` { #main }

``` python
def main()
```

Parse checkpoint, player, clock, and sampling arguments, then start the UCI command loop.
Defaults to the released `maia3-5m` preset when no training config is provided.
