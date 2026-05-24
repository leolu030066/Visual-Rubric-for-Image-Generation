# Public Release Checklist

This checklist is tailored to the current state of this repository.

## Current Status

This repository is **not ready to be made public yet**.

The main blockers are:

- hardcoded Hugging Face tokens in multiple scripts
- hardcoded local absolute paths in several helper scripts
- local research assets and generated outputs mixed into the workspace

`.gitignore` already excludes the large dataset and output folders, but that alone is **not enough** for a safe public release.

## Blockers To Fix Before Publishing

### 1. Remove hardcoded Hugging Face tokens

The following files currently contain a hardcoded token and should be cleaned before any public release:

- `gen_baseline_prompt.py`
- `gen_baseline_image.py`
- `gen_visual_rubric.py`
- `revise_visual_rubric.py`
- `determine_rubric.py`
- `run_exp.py`
- `run_ablation_exp.py`
- `test_qwen.py`
- `test_SD.py`

Recommended fix:

- replace hardcoded defaults with `None`
- load credentials only from environment variables such as `HF_TOKEN`
- avoid putting any real token in comments, examples, or test code

### 2. Remove or rewrite hardcoded local absolute paths

The following files contain machine-specific paths such as `/mnt/NAS/home/leolu030066/...`:

- `prepare_demo_data.py`
- `prepare_demo_simple.py`
- `generate_dataset_figure.py`
- `DEMO_READY.md`

Recommended fix:

- convert absolute paths to relative paths or CLI arguments
- if a script is only for local demo preparation, do not publish it

### 3. Review local-only research assets

These files are currently better treated as local artifacts rather than public repo contents:

- `demo_data_info.json`
- `dog_samples_data.csv`
- `dog_samples_data.json`
- `quickdraw_dog_revise_data.json`
- `dataset_sample_figure.png`

Recommended fix:

- publish them only if they are necessary for understanding the paper or reproducing a specific figure
- otherwise keep them local

## Suggested Public Repo Scope

The public repository should mainly keep:

- `README.md`
- `.gitignore`
- `sample_dataset.py`
- `split_dataset.py`
- `gen_baseline_prompt.py`
- `gen_baseline_image.py`
- `gen_visual_rubric.py`
- `revise_visual_rubric.py`
- `determine_rubric.py`
- `run_exp.py`
- `run_ablation_exp.py`
- `evaluate_FID.py`
- `eval_acc.py`
- `check_determined_rubric_coverage.py`
- `qwen.py`
- `SD.py`

Optional to keep only if useful:

- `demo.py`
- `DEMO_READY.md`
- `test_qwen.py`
- `test_SD.py`

Recommended to keep local for now:

- `dataset/`
- `outputs/`
- `demo/`
- `demo_download/`
- `old/`
- `test_img/`
- one-off helper scripts for local figure or demo generation

## Release Steps

- [ ] Remove all hardcoded tokens from code and comments.
- [ ] Check for any remaining absolute local paths.
- [ ] Decide which helper scripts are worth publishing.
- [ ] Keep only code needed to explain or reproduce the main pipeline.
- [ ] Confirm `.gitignore` excludes datasets, outputs, caches, and demos.
- [ ] Re-read `README.md` from the perspective of a stranger to the project.
- [ ] Initialize git only after the publishable file set is decided.
- [ ] Check `git status` before the first commit and verify no large files are included.

## Minimal Safe First Public Version

If the goal is to publish quickly, the safest first public version is:

1. Keep only the core pipeline scripts and `README.md`.
2. Exclude all datasets, outputs, demo assets, and old experiments.
3. Remove all tokens and machine-specific paths.
4. Make the repo a code-and-documentation release, not a full reproduction package.
