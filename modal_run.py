"""Modal GPU runner for Neural RAM Limits (Gated DeltaNet vs GLA/Mamba vs Softmax KV-Cache).

Usage:
    modal run modal_run.py

Executes the full PyTorch GPU experiment suite (Experiments A, B, C, D) on an
NVIDIA A10G GPU and writes all raw JSON/CSV artifacts into local `results/`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import modal

app = modal.App("neural-ram-deltanet-cliffs")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.5.1",
        "numpy==1.26.4",
        "scipy==1.14.1",
    )
    .add_local_dir("src", remote_path="/root/src")
)


@app.function(image=image, gpu="A10G", timeout=1800)
def run_gpu_suite() -> Dict[str, bytes]:
    import sys

    sys.path.insert(0, "/root")
    from src.experiment import run_all_experiments

    out_dir = Path("/tmp/results")
    run_all_experiments(str(out_dir))

    artifacts: Dict[str, bytes] = {}
    for p in sorted(out_dir.iterdir()):
        if p.is_file():
            artifacts[p.name] = p.read_bytes()
    return artifacts


@app.local_entrypoint()
def main() -> None:
    local_results = Path("results")
    local_results.mkdir(parents=True, exist_ok=True)
    print("Launching Neural RAM Limits GPU suite on Modal (A10G)...")
    artifacts = run_gpu_suite.remote()
    for name, data in artifacts.items():
        dst = local_results / name
        dst.write_bytes(data)
        print(f"Saved {dst} ({len(data):,} bytes)")
    print("All GPU experiment artifacts downloaded to results/.")
