---
title: API reference
description: Reference for the Chessforge Python package.
---

# API reference

Find signatures and behavior by module. The reference includes classes, methods, and
functions defined in the package. Underscore-prefixed helpers and functions nested inside
other definitions describe implementation details.

For the Gradio board, see [Play ChessForge](../play.md).

## Configuration and encodings

| Module | Use it to |
| --- | --- |
| [`chessforge.config`](config.md) | Model, dataset, optimizer, and training configuration. |
| [`chessforge.chess_utils`](chess_utils.md) | Move vocabulary, board encodings, and square geometry. |
| [`chessforge.distributed`](distributed.md) | XLA setup and distributed JAX initialization. |

## Data

| Module | Use it to |
| --- | --- |
| [`chessforge.data.pgn`](data/pgn.md) | Stream games, select training positions, and write shards. |
| [`chessforge.data.records`](data/records.md) | Binary position serialization and legacy-format upgrades. |
| [`chessforge.data.pipeline`](data/pipeline.md) | Read, featurize, shard, and batch position records. |

## Models

| Module | Use it to |
| --- | --- |
| [`chessforge.models`](models/index.md) | Register presets, build models, and run a shared forward pass. |
| [`chessforge.models.chessformer`](models/chessformer.md) | Maia-3-compatible transformer layers and model. |
| [`chessforge.models.chessformer_v2`](models/chessformer_v2.md) | Context-conditioned transformer and prediction heads. |
| [`chessforge.models.joint_time`](models/joint_time.md) | Marginalize or sample the joint move and effort distribution. |
| [`chessforge.models.convert_torch`](models/convert_torch.md) | Convert released Maia-3 parameters from PyTorch to Flax NNX. |

## Training and evaluation

| Module | Use it to |
| --- | --- |
| [`chessforge.train.schedule`](train/schedule.md) | Construct JAX learning-rate schedules. |
| [`chessforge.train.losses`](train/losses.md) | Move, outcome, effort, reply, and preference objectives. |
| [`chessforge.train.trainer`](train/trainer.md) | Distributed updates, checkpointing, and training orchestration. |
| [`chessforge.eval.evaluate`](eval/evaluate.md) | Accumulate and summarize move, value, and effort metrics. |

## Command line

| Module | Use it to |
| --- | --- |
| [`chessforge.cli.preprocess`](cli/preprocess.md) | Build training and validation shards from PGN. |
| [`chessforge.cli.prepare_eval`](cli/prepare_eval.md) | Build held-out evaluation shards from PGN. |
| [`chessforge.cli.train`](cli/train.md) | Launch a training run from configuration. |
| [`chessforge.cli.eval`](cli/eval.md) | Evaluate a local or released checkpoint. |
| [`chessforge.cli.uci`](cli/uci.md) | Play model-predicted moves through a UCI client. |
| [`chessforge.cli.demo_joint_time`](cli/demo_joint_time.md) | Fit and sample a tiny synthetic joint model. |
| [`chessforge.cli.convert`](cli/convert.md) | Write converted Maia-3 parameters as Flax msgpack. |
| [`chessforge.cli.annotate_anti_engine`](cli/annotate_anti_engine.md) | Add engine moves and centipawn losses to position shards. |
