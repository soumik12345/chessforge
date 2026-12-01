---
title: Play ChessForge
emoji: ♟️
colorFrom: red
colorTo: gray
sdk: gradio
sdk_version: 6.32.0
python_version: 3.12.12
app_file: app.py
models:
  - chessforge/chessforge-5m
  - chessforge/chessforge-35m
preload_from_hub:
  - chessforge/chessforge-5m model_config.json,model.msgpack d36f1b5ed81261f3be71bc109bf58729452cadbb
  - chessforge/chessforge-35m model_config.json,model.msgpack a45ff91e1178f12b57c97127d2b8e874fed6eb22
---

Play an untimed game against ChessForge 5M or 35M. Choose a model and a color under **Game setup**, then select **Start new game**.
