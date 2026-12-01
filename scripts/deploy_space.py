"""Publish the staged Gradio app from the main-branch deployment workflow."""

import os
import time

from huggingface_hub import HfApi, SpaceHardware

SPACE = "geekyrakshit/chessforge-demo"
HARDWARE = SpaceHardware.ZERO_A10G


def deploy(api, source_sha):
    api.create_repo(
        SPACE,
        repo_type="space",
        space_sdk="gradio",
        private=False,
        space_hardware=HARDWARE,
        exist_ok=True,
    )
    info = api.space_info(SPACE)
    if info.private:
        raise RuntimeError(f"{SPACE} already exists as a private Space.")
    runtime = api.get_space_runtime(SPACE)
    if (runtime.requested_hardware or runtime.hardware) != HARDWARE:
        api.request_space_hardware(SPACE, hardware=HARDWARE)

    commit = api.upload_folder(
        repo_id=SPACE,
        repo_type="space",
        folder_path="deploy/space",
        delete_patterns="chessforge/*",
        commit_message=f"Deploy ChessForge {source_sha[:12]}",
    )
    url = f"https://huggingface.co/spaces/{SPACE}"
    print(f"Waiting for {url} at {commit.oid}", flush=True)
    deadline = time.monotonic() + 30 * 60
    while time.monotonic() < deadline:
        runtime = api.get_space_runtime(SPACE)
        revision = runtime.raw.get("sha")
        if (
            runtime.stage == "RUNNING"
            and revision == commit.oid
            and runtime.hardware == HARDWARE
        ):
            print(f"Running on ZeroGPU: {url}")
            return
        if (
            runtime.stage in {"BUILD_ERROR", "CONFIG_ERROR", "RUNTIME_ERROR", "PAUSED"}
            and revision == commit.oid
        ):
            raise RuntimeError(f"{runtime.stage} at {url}. See the Space logs.")
        time.sleep(10)
    raise TimeoutError(
        f"{url} did not start revision {commit.oid} on ZeroGPU. Last stage: {runtime.stage}"
    )


if __name__ == "__main__":
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit(
            "Set the HUGGINGFACE_API_KEY repository secret to a Hugging Face write token."
        )
    deploy(HfApi(token=token), os.environ["GITHUB_SHA"])
