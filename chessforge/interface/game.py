"""Session state and the board and scoresheet rendered by Gradio."""

from dataclasses import dataclass, field
from functools import cache
from uuid import uuid4

import chess
import chess.svg

from chessforge import chess_utils as cu


@dataclass(frozen=True)
class PlayerProfile:
    elo: int
    title: str


DEFAULT_PROFILE = PlayerProfile(2550, "GM")
TITLE_CHOICES = ["Untitled", *cu.TITLE_TO_TIER]


@dataclass
class Game:
    model: str = "5M"
    player: chess.Color = chess.WHITE
    board: chess.Board = field(default_factory=chess.Board)
    game_id: str = field(default_factory=lambda: uuid4().hex)
    player_profile: PlayerProfile = DEFAULT_PROFILE
    opponent_profile: PlayerProfile = DEFAULT_PROFILE

    @property
    def position_id(self):
        return f"{self.game_id}-{self.board.ply()}"

    def play(self, uci: str, position: str):
        if position != self.position_id or self.board.turn != self.player:
            raise ValueError("The position has changed.")
        if self.board.is_game_over():
            raise ValueError("The game has ended.")
        move = chess.Move.from_uci(uci)
        if move not in self.board.legal_moves:
            raise ValueError("Choose a legal move.")
        self.board.push(move)


@cache
def piece_image(piece: chess.Piece):
    return chess.svg.piece(piece).replace("<svg ", '<svg aria-hidden="true" ')


def color_name(color: chess.Color):
    return "White" if color else "Black"


def render_board(game: Game, *, error=False):
    board = game.board
    outcome = board.outcome()
    active = board.turn == game.player and outcome is None
    status = "Your move" if active else f"ChessForge {game.model} is thinking…"
    if outcome:
        reason = outcome.termination.name.lower().replace("_", " ")
        result = (
            "Draw" if outcome.winner is None else f"{color_name(outcome.winner)} wins"
        )
        status = f"{result} · {reason.capitalize()}"
    elif error:
        status = "Model reply failed. Retry the move or start a new game."
    elif board.is_check():
        status += " · Check"

    legal = {}
    if active:
        for move in board.legal_moves:
            legal.setdefault(move.from_square, []).append(move.uci()[2:])

    last = board.peek() if board.move_stack else None
    files = list(range(8)) if game.player else list(reversed(range(8)))
    ranks = list(reversed(files))
    squares = []
    for row, rank in enumerate(ranks):
        for col, file in enumerate(files):
            square = chess.square(file, rank)
            name = chess.square_name(square)
            piece = board.piece_at(square)
            label = f"{name}, empty"
            if piece:
                label = f"{name}, {color_name(piece.color)} {chess.piece_name(piece.piece_type)}"
            tile = ["square", "light" if (rank + file) % 2 else "dark-square"]
            if last and square in (last.from_square, last.to_square):
                tile.append("last")
            if board.is_check() and square == board.king(board.turn):
                tile.append("check")
            destinations = " ".join(legal.get(square, []))
            squares.append(
                f'<button type="button" class="{" ".join(tile)}" data-square="{name}" '
                f'data-moves="{destinations}" aria-label="{label}" '
                f'tabindex="{0 if row == 6 and col == 4 and active else -1}" '
                f"{'' if active else 'disabled'}>"
                f"{piece_image(piece) if piece else ''}</button>"
            )

    def player_line(color, name):
        return (
            f'<div class="player-line"><b><i class="disc {color_name(color).lower()}"></i>'
            f"{name}</b><span>{color_name(color)}</span></div>"
        )

    rank_labels = "".join(f"<span>{rank + 1}</span>" for rank in ranks)
    file_labels = "".join(f"<span>{chess.FILE_NAMES[file]}</span>" for file in files)
    return (
        f'<section class="position" data-position="{game.position_id}">'
        f"{player_line(not game.player, f'ChessForge {game.model}')}"
        f'<div class="board-wrap"><div class="ranks" aria-hidden="true">{rank_labels}</div>'
        f'<div class="squares" role="group" aria-label="Chessboard, {color_name(game.player)} at bottom">'
        f'{"".join(squares)}</div><div class="files" aria-hidden="true">{file_labels}</div></div>'
        f"{player_line(game.player, 'You')}"
        '<div class="promotion" role="group" aria-label="Choose a promotion piece" hidden></div>'
        f'<p class="turn" role="status">{status}</p></section>'
    )


def render_scoresheet(board: chess.Board):
    cursor = board.root()
    moves = []
    for move in board.move_stack:
        moves.append(cursor.san(move))
        cursor.push(move)
    rows = []
    for i in range(0, len(moves), 2):
        black = moves[i + 1] if i + 1 < len(moves) else "—"
        rows.append(
            f"<tr><th>{i // 2 + 1}.</th><td>{moves[i]}</td><td>{black}</td></tr>"
        )
    if not rows:
        rows.append('<tr class="empty"><th>1.</th><td>—</td><td>—</td></tr>')
    return (
        '<section class="scores"><h2>Scoresheet</h2><div class="score-scroll">'
        '<table aria-label="Move history"><thead><tr><th>Move</th><th>White</th><th>Black</th>'
        f"</tr></thead><tbody>{''.join(rows)}</tbody></table></div></section>"
    )
