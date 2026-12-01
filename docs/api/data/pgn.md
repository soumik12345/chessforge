---
title: PGN parsing
description: Stream games, select training positions, and write shards.
---

# `chessforge.data.pgn`

Stream games, select training positions, and write shards.

## `strip_variations` { #strip-variations }

``` python
def strip_variations(movetext: str) -> str
```

Remove parenthesized sidelines, including nested variations, while respecting braces in
main-line comments. Also remove numeric annotation glyphs such as `$1`.

## `extract_moves_and_comments` { #extract-moves-and-comments }

``` python
def extract_moves_and_comments(movetext: str) -> list[tuple[str, str]]
```

Return main-line `(SAN, comment)` pairs, dropping move numbers and result tokens. Join
consecutive brace comments onto the preceding move and use an empty string for uncommented
moves.

## `open_pgn_stream` { #open-pgn-stream }

``` python
def open_pgn_stream(path: str, compressed: bool | None = None) -> io.TextIOBase
```

Open a UTF-8 PGN text stream with replacement for invalid bytes. By default `.zst` paths and `-`
use Zstandard decompression, with `-` reading stdin. Set `compressed` explicitly to override
detection.

## `iter_games` { #iter-games }

``` python
def iter_games(stream: Iterable[str]) -> Iterator[tuple[dict, str]]
```

Stream `(headers, movetext)` pairs from one-line Lichess or multiline tournament PGNs. Join
movetext lines with spaces and emit only games with both headers and movetext.

## `elo_bin` { #elo-bin }

``` python
def elo_bin(avg_elo: float) -> int
```

Map a mean rating to one of 22 bins. Index 0 is below 600, indices 1–20 are 100-point buckets
from 600 through 2599, and index 21 is at least 2600.

## `game_has_official_title` { #game-has-official-title }

``` python
def game_has_official_title(h: dict, require_both: bool = False) -> bool
```

Check the White and Black PGN title headers. The default accepts either officially titled
player, while `require_both=True` requires two.

## `parse_time_control_header` { #parse-time-control-header }

``` python
def parse_time_control_header(tc: str) -> tuple[int, int, bool]
```

Parse a PGN `base+increment` string as integer seconds and return `(base, increment, True)`.
Return `(0, 0, False)` when the form cannot be parsed.

## `GameFilter` { #gamefilter }

Callable dataclass holding game-selection rules. It defaults to rated, clocked blitz games. Set
`game_type=""` to skip Event substring filtering. `titled_mode` accepts `none`, `any`, `both`,
or `above_elo`.

| Field | Type | Default | Meaning |
| --- | --- | --- | --- |
| `game_type` | `str` | `"Blitz"` | Comma-separated, case-sensitive substrings for the PGN Event. |
| `require_rated` | `bool` | `True` | Require `Rated` in the Event header. |
| `exclude_bots` | `bool` | `True` | Reject a `BOT` title on either side. |
| `exclude_rule_infractions` | `bool` | `True` | Reject Termination text containing `infraction`. |
| `require_clock` | `bool` | `True` | Require plus-format TimeControl and clock markup in the movetext. |
| `min_elo` | `int` | `0` | Require both ratings to meet this floor when positive. |
| `titled_mode` | `str` | `"none"` | Select how official titles affect acceptance. |
| `titled_elo_threshold` | `int` | `2350` | Rating at which `above_elo` starts requiring a title. |

### `GameFilter.__call__` { #gamefilter-call }

``` python
def __call__(self, h: dict, movetext: str) -> bool
```

Return whether a game meets the configured Event, clocks, ratings, title, bot, and termination
rules. Always require a completed result, a standard starting position, and two integer Elo
headers. In `above_elo` mode at least one official title is required when either player meets
the threshold.

## `balanced_games` { #balanced-games }

``` python
def balanced_games(
    games: Iterable[tuple[dict, str]],
    filt: GameFilter,
    *,
    chunk_games: int = 20000,
    per_bin: int = 10,
    bin_caps: list[int] | None = None,
    always_keep_titled: bool = False,
    chunk_counts: str = "raw",
    stats: dict | None = None
)
```

Yield passing games under per-chunk Elo caps. `bin_caps` supplies 22 individual caps or
`per_bin` sets them uniformly. Set `chunk_counts="filtered"` to advance chunks only on passing
games. `always_keep_titled` allows officially titled games past the cap. An optional `stats`
mapping is updated in place.

## `game_id` { #game-id }

``` python
def game_id(h: dict, movetext: str) -> str
```

Use the last path component of a Lichess site URL as the game ID. Otherwise hash the date,
player names, and first 128 movetext characters with MD5.

## `stable_hash` { #stable-hash }

``` python
def stable_hash(s: str) -> int
```

Return a deterministic unsigned 64-bit integer from the little-endian BLAKE2b digest of a
string. The preprocessing CLI uses it to keep games intact across train and validation splits.

## `PositionConfig` { #positionconfig }

Dataclass for history depth, eligible ply range, clock checks, per-game sampling, and storage
options. Set `positions_per_game=0` to keep all eligible positions, or `allow_no_clock=True` to
admit clockless games.

| Field | Type | Default | Meaning |
| --- | --- | --- | --- |
| `store_history` | `int` | `8` | Stored board slots, including the current position. |
| `positions_per_game` | `int` | `32` | Maximum sampled positions per game, or zero for all eligible positions. |
| `skip_first_plies` | `int` | `0` | Exclude this many opening plies from position selection. |
| `min_clock_seconds` | `float` | `30.0` | Stop clocked replay if either pre-move clock is below this threshold. |
| `clock_check_on_comment` | `bool` | `False` | Also stop when the observed post-move clock is below the threshold. |
| `allow_no_clock` | `bool` | `False` | Allow games without usable clock metadata. |
| `max_ply` | `int` | `100000` | Upper limit on the number of plies replayed. |
| `store_legal` | `bool` | `True` | Include legal move indices in each payload. |
| `seed` | `int` | `0` | Combine with the game hash to seed position sampling. |

## `_clock_seconds` { #clock-seconds }

``` python
def _clock_seconds(comment: str)
```

Return the first PGN `[%clk h:m:s]` value in seconds, accepting fractional seconds. Return
`None` if the comment contains no matching clock.

## `game_to_records` { #game-to-records }

``` python
def game_to_records(h: dict, movetext: str, cfg: PositionConfig) -> list[bytes]
```

Replay a standard-start game and return v3 position payloads in ply order. Stop replay at an
invalid SAN move, the ply cap, or a required clock failure. Apply the opening skip before
sampling eligible plies deterministically. Include player-relative metadata, optional legal
indices, and the next replayed move in the opponent's frame when available.

## `ShardedWriter` { #shardedwriter }

Append-only writer for a numbered sequence of local ArrayRecord shards. `total` counts payloads
written across all shards.

### `ShardedWriter.__init__` { #shardedwriter-init }

``` python
def __init__(self, out_dir: str, prefix: str, records_per_shard: int = 100000)
```

Create the output directory and configure the file prefix and record limit. Open the first shard
on the first call to `write`.

### `ShardedWriter.write` { #shardedwriter-write }

``` python
def write(self, payload: bytes)
```

Append one encoded position and increment the shard and total record counts. Rotate when the
current shard reaches its limit.

### `ShardedWriter._rotate` { #shardedwriter-rotate }

``` python
def _rotate(self)
```

Close the current writer if present, then open the next `{prefix}-{index:05d}.array_record` file
with group size 1.

### `ShardedWriter.close` { #shardedwriter-close }

``` python
def close(self)
```

Close and clear the active shard writer. Repeated calls are safe.
