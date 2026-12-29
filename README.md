# Multi-Agent Debate with Memory Masking (MAD-M2)

An academic team project reproducing and extending MAD-M2 for mathematical reasoning with large language models. The goal is to reduce inference-time token consumption without substantially sacrificing answer accuracy.

## Project extensions

- **Early stopping:** stop debate when all agents agree.
- **Hybrid memory masking:** use a confidence-margin threshold to choose between objective and subjective masking.
- **Confidence-weighted voting:** evaluate final answers by weighting each agent's vote by its confidence, offline from saved outputs.

The original MAD-M2 framework uses subjective and objective masking to prevent erroneous prior responses from dominating subsequent debate rounds. The extensions are marked `[EXT]` in the implementation.

## Experimental results

Qwen2.5-7B-Instruct, three agents, at most two rounds, 100 test questions per benchmark, seed 41. Token ratios use plain MAD as the baseline and count input and output tokens together.

| Benchmark | MAD accuracy | Hybrid + early stop accuracy | Relative token usage | Token reduction |
| --- | ---: | ---: | ---: | ---: |
| GSM8K | 93% | 90% | 0.73 | 27% |
| MATH | 60% | 62% | 0.66 | 34% |

These are rounded ratios from the original experiment summaries, not claims of a general improvement across seeds. We also evaluated Qwen2.5-1.5B-Instruct; both models' results and confidence-voting comparisons are in [results/](results/). The 7B configuration uses two NVIDIA T4 GPUs with vLLM tensor parallelism.

## Repository contents

| Location | Purpose |
| --- | --- |
| `src/reasoning_models.py` | Debate logic, masking, early stopping |
| `src/models.py` | Model inference and token accounting |
| `src/evaluator.py` | Benchmark evaluation and result saving |
| `conf_vote.py` | Confidence-weighted voting analysis |
| `pick_tau.py` | Confidence-gap threshold selection |
| `scripts/run_extension.sh` | Experiment runner |
| `notebooks/kaggle_run.ipynb` | Kaggle GPU environment and experiment workflow |
| `results/experiment_metrics.csv` | Compact metrics extracted from the saved result JSON files |
| `results/qwen2.5-*/` | Original accuracy, token efficiency and voting summaries |

## Reproduction

1. Upload the extracted repository as a Kaggle dataset and open the notebook at `notebooks/kaggle_run.ipynb`.
2. Enable Internet and the GPU T4 x2 accelerator. Follow the Python 3.12 / vLLM 0.6.3 installation cell (the original requirements file documents a dependency workaround).
3. The notebook prepares GSM8K and MATH using the provided download/processing scripts if the processed files are absent.
4. Run the smoke test, then the experiments and analysis. The notebook defaults to the 7B model, running both benchmarks sequentially on two GPUs; the 1.5B configuration can run the benchmarks on separate GPUs.

From the repository root, after the environment and datasets are ready:

```bash
SEEDS=41 N=100 SAVE=runs EXTRA=--parallel bash scripts/run_extension.sh qwen2.5-7b-kaggle gsm8k 0,1
SEEDS=41 N=100 SAVE=runs EXTRA=--parallel bash scripts/run_extension.sh qwen2.5-7b-kaggle math 0,1
python analyze_results.py runs/ext/qwen2.5-7b-kaggle/gsm8k
python conf_vote.py gsm8k runs/ext/qwen2.5-7b-kaggle/gsm8k
```

Processed datasets and full generated logs are excluded from this lightweight repository. The saved summaries are retained as evidence; download data again and rerun to regenerate full logs. Dataset revisions/file ordering and GPU nondeterminism may affect repeat runs.

## Attribution

This is a **team reproduction and extension**, not the original MAD-M2 method. Original paper: [Multi-Agent Debate with Memory Masking](https://arxiv.org/abs/2603.20215), Hongduan Tian, Xiao Feng, Ziyuan Zhao, Xiangyu Zhu, Rolan Yan and Bo Han (ICLR 2026, as cited in the supplied upstream README).

Original authors' documentation is preserved in [docs/UPSTREAM_README.md](docs/UPSTREAM_README.md). It identifies the upstream project as MIT-licensed; the supplied archive did not include a standalone license file. Retain the upstream copyright and license notice from the original repository before public redistribution. Team contributions remain collectively attributed; confirm permission to publish them. The original paper PDF and artwork are not redistributed here.
