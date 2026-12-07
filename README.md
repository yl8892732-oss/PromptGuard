# PromptGuard

**Semantic coverage guided sparse attention for efficient video generation**

PromptGuard is a training-free inference method for CogVideoX-2B. It reserves part of a fixed block-sparse attention budget for individual prompt requirements and refreshes the sparse pattern when their visual localization changes.

[Method](Method.md) · [Experiment protocol](docs/reproduction.md) · [Citation](CITATION.cff)

## Architecture

![PromptGuard inference architecture showing semantic localization, the refresh decision, and sparse attention in CogVideoX-2B](docs/figures/promptguard-architecture.png)

[Download the vector PDF](docs/figures/promptguard-architecture.pdf)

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

This short example writes an MP4 and a JSON sidecar with configuration and routing diagnostics. Use `--mode dense` and a separate output path to generate a dense-attention comparison with the same prompt and seed. Run `python -m pytest -q` to check the implementation, benchmark utilities, and batch runner.

## Benchmark workflows

Use the [experiment protocol](docs/reproduction.md) to prepare T2V-CompBench V2 and VBench prompt manifests and look up the manuscript settings, including checkpoint, seeds, and scoring procedures.

- **T2V-CompBench V2** — Generate Dense and PromptGuard videos with the resumable batch runner. The protocol includes a paired example and instructions for preparing the LLaVA-1.6-13B evaluator.
- **VBench** — Build the original text-to-video prompt manifest and inspect the generation commands with the dry-run planner.

## Key results

CogVideoX-2B, 49 frames at 720 × 480, 50 denoising steps, and five seeds (43–47). Efficiency measurements use one NVIDIA A100 80 GB.

| Method | T2V-CompBench V2 avg. ↑ | VBench total ↑ | Latency (s/video) ↓ | PFLOPs/video ↓ |
| --- | ---: | ---: | ---: | ---: |
| Dense attention | 40.66 ± 0.21 | 81.12 ± 0.15 | 155.0 ± 1.9 | 11.40 |
| PromptGuard | 40.37 ± 0.20 | 80.94 ± 0.14 | 120.0 ± 1.6 | 9.03 |

Across this comparison, PromptGuard reduces latency by **22.6%** and computation by **20.8%**. The T2V-CompBench V2 average and VBench total decrease by 0.29 and 0.18 points, respectively. The ± values are standard deviations across seed-level averages.

## License

The repository source is available under the [MIT License](LICENSE). Upstream models and benchmarks are obtained separately under their respective terms.
