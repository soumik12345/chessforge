# Chessforge

Chessforge has two foundation models for predicting human moves in chess, [`chessforge-5m`](https://huggingface.co/chessforge/chessforge-5m) and [`chessforge-35m`](https://huggingface.co/chessforge/chessforge-35m). The 35M model has about 45% as many parameters as Maia-3-79M.

Play an untimed game in your browser. Under **Game setup**, choose **5M** or **35M**, pick White or Black, and select **Start new game**. [Play ChessForge on Hugging Face](https://huggingface.co/spaces/geekyrakshit/chessforge-demo)

Both models build on [Maia-3](https://huggingface.co/collections/UofTCSSLab/maia3)'s transformer with one token per square and a bilinear move head. Ray-GAB marks open lines and lines with one blocker, and each block uses context from player ratings, titles, and game format. The models predict moves jointly with thinking effort across 16 buckets. The 5M model uses 8 transformer blocks, and the 35M model uses 16.

Each base model trained for 250,000 steps with AdamW at a global batch size of 2,048, for 512 million position examples on a single TPUv6e-1. The first 200,000 steps mixed Lichess blitz and rapid games with FIDE classical games. The final 50,000 steps used 88.26% titled online positions and 11.74% FIDE classical positions, with cosine learning-rate decay. Clock labels supervised joint move and effort prediction, with auxiliary objectives for game outcomes and opponent replies.

https://github.com/user-attachments/assets/7348a394-9187-4af8-905e-12875ffa53ef

## Play locally

Run this command from the repository root to launch the Gradio board.

```sh
uv run --extra cpu python -m chessforge.interface
```

Open the local URL printed in the terminal. Play the opening move as White against 5M, or choose a model and color under **Game setup** and select **Start new game**. Click a piece to see its legal destinations. With a keyboard, use Tab to reach the board, the arrow keys to navigate, and Enter or Space to select a square.

Each opponent downloads its base checkpoint from Hugging Face on first use and runs locally. Games are untimed, and both models sample legal moves using their classical-game setting.

## Hugging Face Space

Every push to `main` deploys the board to the public `geekyrakshit/chessforge-demo` Space. The first run creates the Gradio Space and requests ZeroGPU. Later runs sync the app and wait for the deployed revision to start on ZeroGPU.

The workflow uses the GitHub Actions secret `HUGGINGFACE_API_KEY`. Its Hugging Face token needs permission to create and update Spaces under `geekyrakshit`, and the account needs an available ZeroGPU slot. The Space preloads both public checkpoints and requests a GPU only for model replies.

## Top-1 human move accuracy

Top-1 accuracy is the share of positions where the model's highest-ranked legal move matches the move played.

| Model | Titled Online | FIDE Classical |
| --- | ---: | ---: |
| `chessforge-5m` | 60.55% | 54.87% |
| Maia-3-5M | 59.00% | 51.99% |
| `chessforge-35m` | 62.98% | 58.50% |
| Maia-3-79M | 62.52% | 55.80% |
