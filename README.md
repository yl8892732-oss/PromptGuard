# PromptGuard

**Semantic coverage guided sparse attention for efficient video generation**

PromptGuard is a training-free inference method for CogVideoX-2B. It reserves part of a fixed block-sparse attention budget for individual prompt requirements and refreshes the sparse pattern when their visual localization changes.

[Method](Method.md) · [Experiment protocol](docs/reproduction.md) · [Citation](CITATION.cff)

## Install

The example targets Linux, Python 3.11, and an NVIDIA GPU compatible with the CUDA 12.6 PyTorch wheel. Run these commands from the repository root.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .
python scripts/download_model.py
```

The download script pins the CogVideoX-2B checkpoint and writes the weights to `model/`. Use `--directory` to download to another location.

## Generate a video

```bash
python scripts/generate.py \
  --model model \
  --prompt "A small red bird flies above a blue car." \
  --mode promptguard --steps 8 --frames 9 --seed 43 \
  --density 0.40 --alpha 0.20 --delta 0.10 \
  --output results/bird.mp4
```

This short example writes an MP4 and a JSON sidecar with configuration and routing diagnostics. Use `--mode dense` and a separate output path to generate a dense-attention comparison with the same prompt and seed. Run `python -m pytest -q` to check the implementation without downloading model weights.

## Reproduction scope

This repository provides the PyTorch reference implementation, manifest tooling for both benchmarks, and a resumable T2V-CompBench V2 generation runner. The [experiment protocol](docs/reproduction.md) records the full study settings and the steps currently available. End-to-end evaluation, formal performance measurements, and regeneration of the manuscript's Tables I and II remain unverified with this release.

The repository source is available under the [MIT License](LICENSE). Upstream models and benchmarks are obtained separately under their respective terms.
