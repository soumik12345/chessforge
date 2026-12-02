"""Session state and the board and scoresheet rendered by Gradio."""

from dataclasses import dataclass, field
from functools import cache
from math import atan2, degrees, hypot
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
MAX_SUGGESTIONS = 5


@dataclass
class Game:
    model: str = "5M"
    player: chess.Color = chess.WHITE
    board: chess.Board = field(default_factory=chess.Board)
    game_id: str = field(default_factory=lambda: uuid4().hex)
    player_profile: PlayerProfile = DEFAULT_PROFILE
    opponent_profile: PlayerProfile = DEFAULT_PROFILE
    analysis: bool = False
    top_k: int = 3
    suggestions: list[tuple[chess.Move, float]] = field(default_factory=list)

    @property
    def position_id(self):
        return (
            f"{self.game_id}-{int(self.analysis)}-{int(self.player)}-{self.board.ply()}"
        )

    def play(self, uci: str, position: str):
        if position != self.position_id or (
            not self.analysis and self.board.turn != self.player
        ):
            raise ValueError("The position has changed.")
        if self.board.is_game_over():
            raise ValueError("The game has ended.")
        move = chess.Move.from_uci(uci)
        if move not in self.board.legal_moves:
            raise ValueError("Choose a legal move.")
        self.board.push(move)
        self.suggestions.clear()

    def profile_for(self, color):
        return self.player_profile if color == self.player else self.opponent_profile


@cache
def piece_image(piece: chess.Piece):
    return chess.svg.piece(piece).replace("<svg ", '<svg aria-hidden="true" ')


def color_name(color: chess.Color):
    return "White" if color else "Black"


def render_suggestions(game: Game):
    def center(square):
        if not game.player:
            square = 63 - square
        return chess.square_file(square) + 0.5, 7.5 - chess.square_rank(square)

    arrows, items = [], []
    for rank, (move, probability) in enumerate(game.suggestions[: game.top_k], 1):
        x, y = center(move.from_square)
        tx, ty = center(move.to_square)
        angle = degrees(atan2(ty - y, tx - x))
        tip = hypot(tx - x, ty - y) - 0.08
        neck = tip - 0.32
        arrows.append(
            f'<path class="rank-{rank}" data-move="{move.uci()}" '
            f'transform="translate({x} {y}) rotate({angle:.2f})" '
            f'd="M .22 -.075 H {neck:.3f} v -.12 L {tip:.3f} 0 '
            f'L {neck:.3f} .195 v -.12 H .22 Z"/>'
        )
        items.append(
            f'<li class="rank-{rank}"><b>{rank}. {game.board.san(move)}</b> '
            f"{probability:.0%}</li>"
        )
    if not arrows:
        return "", ""
    overlay = (
        '<svg class="move-arrows" viewBox="0 0 8 8" aria-hidden="true" focusable="false">'
        + "".join(reversed(arrows))
        + "</svg>"
    )
    return (
        overlay,
        '<ol class="suggestions" aria-label="Ranked model moves">'
        + "".join(items)
        + "</ol>",
    )


def render_board(game: Game, *, error=False, analyzing=False):
    board = game.board
    outcome = board.outcome()
    active = (
        (game.analysis or board.turn == game.player)
        and outcome is None
        and not analyzing
    )
    status = "Your move" if active else f"ChessForge {game.model} is thinking…"
    if game.analysis:
        status = f"{color_name(board.turn)} to move"
        if analyzing:
            status += f" · ChessForge {game.model} is analyzing…"
    if outcome:
        reason = outcome.termination.name.lower().replace("_", " ")
        result = (
            "Draw" if outcome.winner is None else f"{color_name(outcome.winner)} wins"
        )
        status = f"{result} · {reason.capitalize()}"
    elif error:
        if game.analysis:
            status += " · Suggestions unavailable"
        else:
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
        if game.analysis:
            profile = game.profile_for(color)
            title = profile.title if profile.title in TITLE_CHOICES else "Untitled"
            number = 1 if color == game.player else 2
            name = f"Player {number} · {title} {profile.elo:d}"
        return (
            f'<div class="player-line"><b><i class="disc {color_name(color).lower()}"></i>'
            f"{name}</b><span>{color_name(color)}</span></div>"
        )

    rank_labels = "".join(f"<span>{rank + 1}</span>" for rank in ranks)
    file_labels = "".join(f"<span>{chess.FILE_NAMES[file]}</span>" for file in files)
    overlay, suggestions = render_suggestions(game) if game.analysis else ("", "")
    return (
        f'<section class="position" data-position="{game.position_id}">'
        f"{player_line(not game.player, f'ChessForge {game.model}')}"
        f'<div class="board-wrap"><div class="ranks" aria-hidden="true">{rank_labels}</div>'
        f'<div class="squares" role="group" aria-label="Chessboard, {color_name(game.player)} at bottom">'
        f'{"".join(squares)}{overlay}</div><div class="files" aria-hidden="true">{file_labels}</div></div>'
        f"{player_line(game.player, 'You')}"
        '<div class="promotion" role="group" aria-label="Choose a promotion piece" hidden></div>'
        f'<p class="turn" role="status">{status}</p>{suggestions}</section>'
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
