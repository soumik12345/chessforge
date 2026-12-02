"""Entry point for the public ZeroGPU Space."""

import os

import spaces

from chessforge.interface.__main__ import main


@spaces.GPU
def gpu_move(board, size, model_profile, player_profile, top_k=None):
    # The worker has a real device. Initializing JAX in the Gradio parent
    # would bind it to the wrong backend before ZeroGPU forks the worker.
    os.environ["JAX_PLATFORMS"] = "cuda"
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", "/tmp/chessforge-jax")
    import jax

    from chessforge.interface.opponent import choose_move, recommend_moves

    with jax.default_device(jax.devices("cuda")[0]):
        if top_k is not None:
            return recommend_moves(board, size, model_profile, player_profile, top_k)
        return choose_move(board, size, model_profile, player_profile)


if __name__ == "__main__":
    main(predict_move=gpu_move, recommend_moves=gpu_move)
