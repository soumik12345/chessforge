"""Play the published ChessForge policies with clockless, classical conditioning."""

import json
from functools import cache, partial
from pathlib import Path

import chess
import jax
import numpy as np
from flax import nnx, serialization
from huggingface_hub import hf_hub_download

from chessforge import chess_utils as cu
from chessforge.config import ModelConfig
from chessforge.data.pipeline import featurize_records_batch
from chessforge.data.records import position_dtype
from chessforge.interface import RELEASES
from chessforge.interface.game import DEFAULT_PROFILE, PlayerProfile
from chessforge.models import build_model, forward_model


@cache
def load_policy(size: str):
    repo, revision = RELEASES[size]
    download = partial(hf_hub_download, repo_id=repo, revision=revision)
    meta = json.loads(Path(download(filename="model_config.json")).read_text())
    cfg = ModelConfig(**meta["model_config"])
    graph, state = jax.eval_shape(lambda: nnx.split(build_model(cfg)))
    template = nnx.to_pure_dict(state)
    weights = serialization.from_bytes(
        template, Path(download(filename="model.msgpack")).read_bytes()
    )
    nnx.replace_by_pure_dict(state, jax.device_put(weights))

    @jax.jit
    def policy(params, batch):
        logits, _, _ = forward_model(nnx.merge(graph, params), batch)
        return logits[0]

    return cfg.history, partial(policy, state)


def position_batch(
    board: chess.Board,
    history: int,
    side_to_move: PlayerProfile = DEFAULT_PROFILE,
    opponent: PlayerProfile = DEFAULT_PROFILE,
):
    """Use the training encoder, including real move history and repetition flags."""
    record = np.zeros(1, dtype=position_dtype(history))
    cursor = board.copy(stack=history - 1)
    record["n_hist"] = len(cursor.move_stack)
    for offset in range(len(cursor.move_stack) + 1):
        record["boards"][0, -1 - offset] = cu.board_codes(cursor)
        if cursor.move_stack:
            cursor.pop()
    record["stm"] = board.turn == chess.BLACK
    record["castling"] = cu.castling_mask(board)
    record["ep_file"] = cu.ep_file(board)
    record["rep_count"] = int(board.is_repetition(2)) + int(board.is_repetition(3))
    record["self_elo"] = side_to_move.elo
    record["oppo_elo"] = opponent.elo
    record["self_title"] = cu.parse_title_tier(side_to_move.title)
    record["oppo_title"] = cu.parse_title_tier(opponent.title)
    record["game_format"] = cu.FORMAT_OTB_CLASSICAL
    legal = cu.legal_move_indices(board)
    record["n_legal"] = len(legal)
    return featurize_records_batch(
        record, legal[None], history, history, 0.0, np.random.default_rng()
    )


def legal_move_probabilities(board, size, side_to_move, opponent):
    history, policy = load_policy(size)
    batch = position_batch(board, history, side_to_move, opponent)
    logits = np.asarray(policy(batch), dtype=np.float64)
    moves = list(board.legal_moves)
    scores = logits[[cu.stm_move_index(move, board.turn) for move in moves]]
    weights = np.exp(scores - scores.max())
    return moves, weights / weights.sum()


def recommend_moves(board, size, side_to_move, opponent, top_k):
    """Rank legal moves by the selected policy's probability of human play."""
    if board.is_game_over() or top_k <= 0:
        return []
    moves, probabilities = legal_move_probabilities(board, size, side_to_move, opponent)
    indices = np.argsort(-probabilities, kind="stable")[:top_k]
    return [(moves[i], float(probabilities[i])) for i in indices]


def choose_move(
    board: chess.Board,
    size: str,
    model_profile: PlayerProfile = DEFAULT_PROFILE,
    player_profile: PlayerProfile = DEFAULT_PROFILE,
) -> chess.Move:
    moves, probabilities = legal_move_probabilities(
        board, size, model_profile, player_profile
    )
    index = np.random.default_rng().choice(len(moves), p=probabilities)
    return moves[index]
