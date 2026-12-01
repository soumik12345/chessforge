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


def position_batch(board: chess.Board, history: int):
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
    record["self_elo"] = record["oppo_elo"] = 2550
    record["self_title"] = record["oppo_title"] = cu.TITLE_GRANDMASTER
    record["game_format"] = cu.FORMAT_OTB_CLASSICAL
    legal = cu.legal_move_indices(board)
    record["n_legal"] = len(legal)
    return featurize_records_batch(
        record, legal[None], history, history, 0.0, np.random.default_rng()
    )


def choose_move(board: chess.Board, size: str) -> chess.Move:
    history, policy = load_policy(size)
    logits = np.asarray(policy(position_batch(board, history)), dtype=np.float64)
    moves = list(board.legal_moves)
    scores = logits[[cu.stm_move_index(move, board.turn) for move in moves]]
    weights = np.exp(scores - scores.max())
    index = np.random.default_rng().choice(len(moves), p=weights / weights.sum())
    return moves[index]
