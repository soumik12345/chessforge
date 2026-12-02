---
title: Play ChessForge
description: Play untimed chess against the ChessForge 5M and 35M models in a browser.
---

# Play ChessForge

Play a game of untimed chess against either released model, as White or Black. [ChessForge 5M model card](https://huggingface.co/chessforge/chessforge-5m) · [ChessForge 35M model card](https://huggingface.co/chessforge/chessforge-35m)

![The Gradio interface showing the board, model and color selectors, and scoresheet](assets/chessforge-interface.png)

## Run locally

From the repository root, use [uv](https://docs.astral.sh/uv/) to launch the Gradio app on CPU.

```bash
uv run --extra cpu python -m chessforge.interface
```

Open the local URL printed in the terminal. On first use, each model downloads its base checkpoint from Hugging Face. Later games reuse the cached weights.

## Play a game

1. Make the first move as White against **5M**, or choose **5M** or **35M** and your color under **Game setup**, then select **Start new game**. If you play as Black, the model opens and your pieces appear at the bottom.
2. Select a piece to highlight its legal destinations, then select a destination. With a keyboard, use **Tab** to reach the board, the **arrow keys** to navigate, and **Enter** or **Space** to select a square.
3. If you promote a pawn, choose a queen, rook, bishop, or knight. The **Scoresheet** records each move in standard algebraic notation.

Both models sample from legal moves using their classical-game setting. If a reply fails, select **Retry model move** to continue from the current position.

Switch on **Analysis mode** to play both colors on the same board from the current position. Choose each player’s Elo and title, the analysis model, and how many suggestions to show (one to five). Each arrow matches a ranked move below the board. Its percentage is the model’s estimated probability that the player to move would choose it. Switching analysis off resumes play against the model from the same position.

## Hugging Face Space

The **Deploy ChessForge Space** GitHub Actions workflow runs on pushes to `main`. Its first successful run creates the public Gradio Space. Later runs upload the interface and wait for the new revision to start on ZeroGPU. [ChessForge demo Space](https://huggingface.co/spaces/geekyrakshit/chessforge-demo)

The workflow uses the repository secret `HUGGINGFACE_API_KEY`. The token needs permission to create and update Spaces under `geekyrakshit`, and the account needs an available ZeroGPU slot. The Space preloads both checkpoints during the build and requests a GPU when the model has a move to make.
