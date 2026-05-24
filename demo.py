#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

DEFAULT_DOMAIN = "Clipart"
DEFAULT_SAMPLE_IDS: list[str] | None = None
DEFAULT_OUTPUT_ROOT = Path("./demo")
DEFAULT_EVAL_ROOT = Path("./outputs/evaluation")
def get_eval_filenames(domain: str, seed: str) -> dict[str, str]:
    base_filenames = {
        "baseline": f"baseline_sample1000_random_seed{seed}_paired.json",
        "revise_1": f"revise1_sample1000_random_seed{seed}_paired.json",
        "revise_2": f"revise2_sample1000_random_seed{seed}_paired.json",
        "revise_3": f"revise3_sample1000_random_seed{seed}_paired.json",
    }
    if domain.lower() == "quickdraw":
        base_filenames.update({
            "revise_4": f"revise4_sample1000_random_seed{seed}_paired.json",
            "revise_5": f"revise5_sample1000_random_seed{seed}_paired.json",
            "ablation_1": f"ablation_revise1_sample1000_random_seed{seed}_paired.json",
            "ablation_2": f"ablation_revise2_sample1000_random_seed{seed}_paired.json",
            "ablation_3": f"ablation_revise3_sample1000_random_seed{seed}_paired.json",
            "ablation_4": f"ablation_revise4_sample1000_random_seed{seed}_paired.json",
            "ablation_5": f"ablation_revise5_sample1000_random_seed{seed}_paired.json",
        })
    return base_filenames


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Create demo folders for selected domain samples and copy paired fake/gt images "
            "from baseline and revise evaluation outputs."
        )
    )
    parser.add_argument(
        "--domain",
        type=str,
        default=DEFAULT_DOMAIN,
        help=f"Domain to build demo for. Default: {DEFAULT_DOMAIN}",
    )
    parser.add_argument(
        "--seed",
        type=str,
        default=None,
        help="Random seed used in evaluation filenames. If not provided, uses default for the domain.",
    )
    parser.add_argument(
        "--sample-ids",
        nargs="*",
        default=DEFAULT_SAMPLE_IDS,
        help=(
            "Optional sample IDs to include in the demo. If omitted, build demo folders "
            "for all sample IDs from the baseline evaluation file."
        ),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help=f"Demo output root. Default: {DEFAULT_OUTPUT_ROOT}",
    )
    parser.add_argument(
        "--eval-root",
        type=Path,
        default=DEFAULT_EVAL_ROOT,
        help=f"Evaluation JSON root. Default: {DEFAULT_EVAL_ROOT}",
    )
    return parser.parse_args()


def load_evaluation_file(eval_path: Path) -> list[dict[str, Any]]:
    if not eval_path.exists():
        raise FileNotFoundError(f"Evaluation JSON not found: {eval_path}")
    text = eval_path.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"Evaluation JSON is empty: {eval_path}")
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError(f"Expected dict at top level in {eval_path}")
    paired_images = data.get("paired_images")
    if not isinstance(paired_images, list):
        raise ValueError(f"Expected paired_images list in {eval_path}")
    return paired_images


def build_sample_map(paired_images: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    sample_map: dict[str, dict[str, Any]] = {}
    for entry in paired_images:
        sample_id = str(entry.get("sample_id"))
        if not sample_id:
            continue
        sample_map[sample_id] = entry
    return sample_map


def load_sample_ids_from_eval(
    domain_eval_root: Path,
    eval_filenames: dict[str, str],
    canonical_version: str = "baseline",
) -> list[str]:
    canonical_path = domain_eval_root / eval_filenames[canonical_version]
    canonical_pairs = load_evaluation_file(canonical_path)
    canonical_ids = [str(entry.get("sample_id")) for entry in canonical_pairs if entry.get("sample_id") is not None]
    canonical_set = set(canonical_ids)
    if len(canonical_ids) != len(canonical_set):
        raise ValueError(f"Duplicate sample_id found in {canonical_path}")

    for version, filename in eval_filenames.items():
        path = domain_eval_root / filename
        pairs = load_evaluation_file(path)
        other_ids = {str(entry.get("sample_id")) for entry in pairs if entry.get("sample_id") is not None}
        if other_ids != canonical_set:
            raise ValueError(
                f"Sample IDs do not match between {canonical_path} and {path}."
            )

    return sorted(canonical_ids, key=lambda x: int(x) if x.isdigit() else x)


def copy_demo_images(
    domain: str,
    sample_ids: list[str] | None,
    output_root: Path,
    eval_root: Path,
    eval_filenames: dict[str, str],
) -> None:
    domain_output = output_root / domain.lower()
    domain_output.mkdir(parents=True, exist_ok=True)

    domain_eval_root = eval_root / domain
    if sample_ids is None or len(sample_ids) == 0:
        sample_ids = load_sample_ids_from_eval(domain_eval_root, eval_filenames)
    sample_summary: dict[str, Any] = {"domain": domain, "samples": []}

    eval_maps: dict[str, dict[str, Any]] = {}
    for version, filename in eval_filenames.items():
        eval_path = domain_eval_root / filename
        paired_images = load_evaluation_file(eval_path)
        eval_maps[version] = build_sample_map(paired_images)

    for sample_id in sample_ids:
        sample_dir = domain_output / sample_id
        sample_dir.mkdir(parents=True, exist_ok=True)

        # Clean up old subfolders if they exist
        for old_folder in ["baseline", "revise_1", "revise_2", "revise_3"]:
            old_path = sample_dir / old_folder
            if old_path.exists() and old_path.is_dir():
                shutil.rmtree(old_path)

        sample_report: dict[str, Any] = {
            "sample_id": sample_id,
            "versions": {},
        }

        # Get real_path from baseline (assuming consistent across versions)
        baseline_entry = eval_maps["baseline"].get(sample_id)
        if baseline_entry is None:
            print(f"Warning: Sample {sample_id} missing in baseline, skipping.")
            continue
        real_path = Path(baseline_entry["real_path"])
        gt_dest = sample_dir / "gt.jpg"
        if not real_path.exists():
            raise FileNotFoundError(f"GT image not found: {real_path}")
        shutil.copy2(real_path, gt_dest)

        metadata: dict[str, Any] = {
            "sample_id": sample_id,
            "gt_source": str(real_path),
            "gt_dest": str(gt_dest),
            "versions": {},
        }

        for version, sample_map in eval_maps.items():
            entry = sample_map.get(sample_id)
            if entry is None:
                sample_report["versions"][version] = {
                    "status": "missing",
                    "source_eval_file": str(domain_eval_root / eval_filenames[version]),
                }
                metadata["versions"][version] = sample_report["versions"][version]
                continue

            fake_path = Path(entry["fake_path"])
            version_dest = sample_dir / f"{version}.jpg"

            if not fake_path.exists():
                raise FileNotFoundError(f"Fake image not found: {fake_path}")

            shutil.copy2(fake_path, version_dest)

            version_info = {
                "source_eval_file": str(domain_eval_root / eval_filenames[version]),
                "fake_source": str(fake_path),
                "dest": str(version_dest),
            }
            sample_report["versions"][version] = version_info
            metadata["versions"][version] = version_info

        # Write metadata.json for the sample
        (sample_dir / "metadata.json").write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

        sample_report_path = sample_dir / "sample_info.json"
        sample_report_path.write_text(
            json.dumps(sample_report, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        sample_summary["samples"].append(sample_report)

    summary_path = domain_output / "demo_summary.json"
    summary_path.write_text(
        json.dumps(sample_summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"Demo content written to {domain_output}")
    print(f"Summary written to {summary_path}")


def main() -> None:
    args = parse_args()
    domain = args.domain.lower()
    seed = args.seed
    if seed is None:
        seed_map = {
            "clipart": "47",
            "infograph": "50",
            "quickdraw": "61",
            "real": "58",
        }
        seed = seed_map.get(domain, "47")  # default to 47 if unknown
    eval_filenames = get_eval_filenames(args.domain, seed)
    sample_ids = None if args.sample_ids is None or len(args.sample_ids) == 0 else [str(sample_id) for sample_id in args.sample_ids]
    copy_demo_images(
        args.domain,
        sample_ids,
        args.output_root,
        args.eval_root,
        eval_filenames,
    )


if __name__ == "__main__":
    main()
