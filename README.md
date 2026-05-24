# Visual Rubric for Image Generation

This repository contains the research code for a master's thesis project on **visual-rubric-guided image generation**.

The core idea is to infer a domain-level **Visual Rubric** from reference images, use that rubric to guide prompt revision, and test whether iterative prompt refinement can improve text-to-image generation quality over a baseline prompt and a no-rubric ablation.

This is a **research codebase**, not a packaged library. The scripts are designed around the author's experiment folders, dataset layout, and naming conventions.

## Overview

The project studies the following pipeline:

1. Build a shared multi-domain subset from DomainNet.
2. Split the dataset into `train / val / test`.
3. Use `Qwen2.5-VL` to generate short baseline prompts from ground-truth images.
4. Use `Stable Diffusion 3` to generate baseline images from those prompts.
5. Infer and revise domain-level Visual Rubrics from sampled images.
6. Select the best rubric for each test prompt.
7. Iteratively revise prompts with and without Visual Rubric guidance.
8. Evaluate the generated results with FID and rubric-selection accuracy.

## Supported Visual Domains

The current codebase is organized around six domains:

- `Clipart`
- `Infograph`
- `Painting`
- `Quickdraw`
- `Real`
- `Sketch`

Some demo and evaluation scripts focus on a subset of these domains.

## Repository Layout

```text
.
├── sample_dataset.py          # Build a sampled multi-domain subset from raw DomainNet
├── split_dataset.py           # Split sampled data into train / val / test
├── gen_baseline_prompt.py     # Generate baseline prompts with Qwen2.5-VL
├── gen_baseline_image.py      # Generate baseline images with Stable Diffusion 3
├── gen_visual_rubric.py       # Create domain-level visual rubrics from train images
├── revise_visual_rubric.py    # Refine rubrics using validation GT/baseline pairs
├── determine_rubric.py        # Select the best rubric for each test sample
├── run_exp.py                 # Visual-rubric-guided iterative prompt revision
├── run_ablation_exp.py        # Iterative revision without visual rubric guidance
├── evaluate_FID.py            # Compute FID for baseline / revise / ablation outputs
├── eval_acc.py                # Measure rubric-selection accuracy
├── qwen.py                    # Qwen2.5-VL loading and inference helpers
├── SD.py                      # Stable Diffusion loading and inference helpers
├── demo.py                    # Build demo folders from evaluation outputs
├── dataset/                   # Local datasets (large; not intended for public code-only release)
├── outputs/                   # Local experiment outputs and generated images
├── demo/                      # Demo assets generated from experiment outputs
├── demo_download/             # Lightweight demo package
└── old/                       # Archived experiments / older model utilities
```

## Main Scripts

| Stage | Script | Purpose |
|---|---|---|
| Dataset sampling | `sample_dataset.py` | Build a shared-category subset from raw DomainNet |
| Dataset splitting | `split_dataset.py` | Create `train / val / test` splits |
| Baseline prompt generation | `gen_baseline_prompt.py` | Generate short prompts from GT images with Qwen |
| Baseline image generation | `gen_baseline_image.py` | Render baseline images with SD3 |
| Rubric induction | `gen_visual_rubric.py` | Infer domain-level Visual Rubrics from training images |
| Rubric refinement | `revise_visual_rubric.py` | Update rubrics using validation GT/baseline comparisons |
| Rubric selection | `determine_rubric.py` | Choose the best rubric for each baseline prompt |
| Guided experiment | `run_exp.py` | Iteratively revise prompts using image + rubric feedback |
| Ablation | `run_ablation_exp.py` | Same iterative revision without rubric guidance |
| Evaluation | `evaluate_FID.py` | Compute FID for generated variants |
| Evaluation | `eval_acc.py` | Compute rubric-selection accuracy |

## Expected Data Layout

The scripts assume a local folder structure similar to:

```text
dataset/
├── raw/
│   └── DomainNet/
│       ├── Clipart/
│       ├── Infograph/
│       ├── Painting/
│       ├── Quickdraw/
│       ├── Real/
│       └── Sketch/
├── sampled/
│   └── DomainNet_.../
└── split/
    └── DomainNet_.../
        ├── train/
        ├── val/
        └── test/
```

By default, later stages write artifacts under:

```text
outputs/
├── rubrics/exp_0314/
├── baseline_0312/test/<Domain>/determined_rubric/
├── baseline_0312/test/<Domain>/exp_0315/
└── evaluation/
```

## Environment

Recommended:

- Python `3.10+`
- Linux environment
- CUDA-capable GPU for model inference
- Hugging Face access for model download and gated model usage

Typical core dependencies:

```bash
pip install torch torchvision diffusers transformers accelerate huggingface_hub safetensors pillow tqdm torchmetrics
```

For Hugging Face access:

```bash
export HF_TOKEN=your_huggingface_token
```

## End-to-End Workflow

The repository is organized as a script-based pipeline. A typical run looks like this:

### 1. Build the sampled dataset

```bash
python sample_dataset.py
```

### 2. Split into train / val / test

```bash
python split_dataset.py
```

### 3. Generate baseline prompts from GT images

```bash
python gen_baseline_prompt.py
```

### 4. Generate baseline images

```bash
python gen_baseline_image.py
```

### 5. Generate domain-level visual rubrics

```bash
python gen_visual_rubric.py
```

### 6. Revise visual rubrics with validation pairs

```bash
python revise_visual_rubric.py
```

### 7. Select a rubric for each test baseline prompt

```bash
python determine_rubric.py
```

### 8. Run the rubric-guided experiment

```bash
python run_exp.py
```

### 9. Run the no-rubric ablation

```bash
python run_ablation_exp.py
```

### 10. Evaluate FID

```bash
python evaluate_FID.py --settings-json outputs/evaluation/fid_settings.jsonc
```

### 11. Evaluate rubric-selection accuracy

```bash
python eval_acc.py
```

## Notes on Reproducibility

- Default folder names such as `baseline_0312`, `exp_0314`, and `exp_0315` are part of the current experiment setup.
- Many scripts assume the repository root as the working directory.
- The code uses cached Hugging Face model loading through `qwen.py` and `SD.py`.
- Some helper scripts in this repository are for demo preparation or one-off internal analysis.

## Public GitHub Release Note

This repository is intended to be published as a **code-only version** of the thesis project.

The public version should focus on:

- source code
- the top-level project explanation
- lightweight usage documentation

Large local assets are not required for the public release and should be excluded when publishing:

- `dataset/raw/`
- `dataset/sampled/`
- `dataset/split/`
- `outputs/`
- `demo/`
- `demo_download/`
- `old/`
- `test_img/`
- `__pycache__/`
- local caches and temporary files
- one-off local JSON / CSV assets used during exploration or demo preparation

This README is written so the repository still makes sense even when the full dataset and experiment outputs are not included.

## What the Public Repo Should Contain

If this project is later prepared for a public code release, the minimal repository should mainly contain:

- core Python scripts such as `sample_dataset.py`, `split_dataset.py`, `gen_baseline_prompt.py`, `gen_baseline_image.py`, `gen_visual_rubric.py`, `revise_visual_rubric.py`, `determine_rubric.py`, `run_exp.py`, `run_ablation_exp.py`, `evaluate_FID.py`, `eval_acc.py`, `qwen.py`, and `SD.py`
- `README.md`
- optional lightweight notes that help explain the pipeline

The full experimental assets should remain local unless a smaller curated benchmark package is prepared separately.

## Before Any Public Release

Before making the repository public, review the codebase for:

- hardcoded API or Hugging Face tokens
- local absolute paths
- private or licensed data artifacts
- generated outputs that should not be redistributed

At the current stage, this repository should be treated as a local research workspace rather than a ready-to-publish public repo.

For a repo-specific pre-release checklist, see `PUBLIC_RELEASE_CHECKLIST.md`.

## Demo-Related Files

- `demo.py` builds lightweight demo folders from saved evaluation JSON files.
- `demo_download/` contains a small example package for presentation or preview.
- `DEMO_READY.md` describes one prepared demo bundle.

## Citation

If you use this repository, please cite the associated master's thesis once the final manuscript is available.
