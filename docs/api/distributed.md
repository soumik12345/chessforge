---
title: Distributed runtime
description: XLA setup and distributed JAX initialization.
---

# `chessforge.distributed`

XLA setup and distributed JAX initialization.

## `_is_tpu_host` { #is-tpu-host }

``` python
def _is_tpu_host() -> bool
```

Detect TPU hosts from JAX or TPU environment variables, accelerator device files, or a VFIO
device without the NVIDIA device file.

## `configure_xla_env` { #configure-xla-env }

``` python
def configure_xla_env() -> None
```

Add `--xla_gpu_triton_gemm_any=True` to `XLA_FLAGS` when an NVIDIA GPU is detected and the flag
is absent. Call before JAX initializes the backend. TPU hosts are skipped.

## `init_distributed` { #init-distributed }

``` python
def init_distributed() -> None
```

Configure XLA and initialize JAX on supported multi-process launches. Handles torchrun-style
ranks, SLURM, and multi-host TPU settings, and returns immediately for an already initialized
session. The final coordinator or TPU-task autodetection branch logs initialization failures and
continues.
