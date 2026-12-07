# Experiment protocol

## Manuscript settings

| Setting | Value |
| --- | --- |
| Backbone | CogVideoX-2B |
| Hardware and precision | One NVIDIA A100 80 GB, FP16, batch size 1 |
| Video | 720 × 480, 49 frames, 50 denoising steps, guidance 6.0 |
| Seeds | 43, 44, 45, 46, 47 |
| PromptGuard routing | Density 0.40, semantic budget fraction 0.20, refresh threshold 0.10 |
| T2V-CompBench V2 | 1,400 prompts, seven categories, LLaVA-1.6-13B FP16 for the multimodal evaluator components |
| VBench | Original T2V suite, 946 prompts, 16 evaluation dimensions |

Use identical checkpoint, scheduler, and generation settings across methods. Preserve the prompt ID, seed, effective parameters, and output path for each video. Record the checkpoint revision, benchmark revisions, package versions, and GPU for each run. The included downloader pins checkpoint revision `1137dacfc2c9c012bed6a0793f4ecf2ca8e7ba01` for this reference code.

## Prepare inputs

Obtain [T2V-CompBench](https://github.com/KaiyueSun98/T2V-CompBench) and [VBench](https://github.com/Vchitect/VBench) from upstream. The local manifest preparation used T2V-CompBench revision `dd5eff7b93af0550b9efa2bdabbb21b3b017ceda` and VBench revision `fd18b3d055cb0fc6f066ca90fe2c3c8cbb698490`. For T2V V2, the official prompt text is used for generation while the paired annotation metadata and one-based prompt ID are retained for evaluation.

```bash
python scripts/build_benchmark_manifest.py \
  --benchmark t2v_compbench --t2v-version v2 \
  --source-root benchmarks/T2V-CompBench \
  --output results/manifests/t2v_v2.jsonl

python scripts/build_benchmark_manifest.py \
  --benchmark vbench --source-root benchmarks/VBench \
  --output results/manifests/vbench.jsonl
```

The paths above assume the upstream checkouts are located under `benchmarks/`.

## Generate a paired T2V V2 example

```bash
python scripts/run_t2v_v2.py \
  --manifest results/manifests/t2v_v2.jsonl --model model \
  --mode dense --seed 43 --limit 1 --output-dir results/t2v-v2/dense/seed-43-example

python scripts/run_t2v_v2.py \
  --manifest results/manifests/t2v_v2.jsonl --model model \
  --mode promptguard --seed 43 --delta 0.10 --limit 1 \
  --output-dir results/t2v-v2/promptguard/seed-43-example
```

The runner expects the full V2 manifest even with `--limit 1`. Use a fresh output directory for each method, seed, or configuration. To generate the full set for either supported method, omit `--limit` and repeat the command for each seed. Outputs are stored by category and prompt ID. Completed entries are checksum-verified when resuming. The VBench manifest can be used with `scripts/plan_benchmark_run.py --dry-run` to inspect generation commands.

## Evaluate and aggregate

- **T2V-CompBench V2** — use the matching upstream category evaluators and retain the seven category scores. The composition average is their arithmetic mean. For the four LLaVA-based evaluator scripts, use `scripts/prepare_v2_llava13.py --source-eval-dir PATH --output-dir PATH` to prepare separate copies using `liuhaotian/llava-v1.6-vicuna-13b` and its conversation template. Use the upstream procedures for the detection- and tracking-based metrics.
- **VBench** — use the original T2V evaluation suite and its official aggregation to obtain Quality, Semantic, and Total scores. Preserve dimension scores and the mapping from prompts and seeds to videos.
- **Efficiency** — after GPU warmup, synchronize CUDA and time text encoding, denoising including routing, and VAE decoding. Exclude checkpoint loading, file export, and benchmark evaluation. Compute FPS as generated frames divided by latency. Compute PFLOPs per video by dividing the counted floating-point operations by 10¹⁵, including attention, routing, and other model computation. Report measurement tooling and operator coverage alongside the results. The reference generator's JSON timing fields are diagnostics.
- **Summary** — aggregate scores by seed, then report means and the standard deviations requested by the manuscript tables. Preserve the per-seed outputs and aggregation settings so the summaries can be recomputed.

The manuscript's main comparison covers Dense Attention, XAttention, AdaSpa, SVG2, Radial Attention, VSA, RAPID, AdaCluster, and PromptGuard. Its ablations compare Global TopK, semantic coverage without reuse, fixed-interval reuse, feature-drift reuse, and semantic-drift reuse. The additional baseline adapters, full ablation runner, VBench evaluation orchestration, formal timing and FLOP instrumentation, and table aggregation are outside the verified scope of this repository.
