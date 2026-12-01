# Chessforge

Chessforge has two foundation models for predicting human moves in chess, [`chessforge-5m`](https://huggingface.co/chessforge/chessforge-5m) and [`chessforge-35m`](https://huggingface.co/chessforge/chessforge-35m). The 35M model has about 45% as many parameters as Maia-3-79M.

Choose either model and play an untimed game as White or Black in your browser.

[Play ChessForge on Hugging Face](https://huggingface.co/spaces/geekyrakshit/chessforge-demo){ .md-button .md-button--primary }
[Controls and local setup](play.md){ .md-button }

Both models build on [Maia-3](https://huggingface.co/collections/UofTCSSLab/maia3)'s transformer with one token per square and a bilinear move head. Ray-GAB marks open lines and lines with one blocker, and each block uses context from player ratings, titles, and game format. The models predict moves jointly with thinking effort across 16 buckets. The 5M model uses 8 transformer blocks, and the 35M model uses 16.

Each base model trained for 250,000 steps with AdamW at a global batch size of 2,048, for 512 million position examples on a single TPUv6e-1. The first 200,000 steps mixed Lichess blitz and rapid games with FIDE classical games. The final 50,000 steps used 88.26% titled online positions and 11.74% FIDE classical positions, with cosine learning-rate decay. Clock labels supervised joint move and effort prediction, with auxiliary objectives for game outcomes and opponent replies.

<video controls playsinline preload="metadata" width="640" height="640" aria-label="Chessforge explained" style="max-width: 100%; height: auto;">
  <source src="assets/chessforge-explained.mp4" type="video/mp4">
</video>

[Browse the API reference](api/index.md) for model inputs and outputs, position records,
training and evaluation, and command-line entry points.

## Top-1 human move accuracy

Top-1 accuracy is the share of positions where the model's highest-ranked legal move matches the move played.

| Model | Titled Online | FIDE Classical |
| --- | ---: | ---: |
| `chessforge-5m` | 60.55% | 54.87% |
| Maia-3-5M | 59.00% | 51.99% |
| `chessforge-35m` | 62.98% | 58.50% |
| Maia-3-79M | 62.52% | 55.80% |
