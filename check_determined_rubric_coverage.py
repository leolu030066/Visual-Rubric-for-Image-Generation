#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


DEFAULT_DATASET_ROOT = Path(
    "./dataset/split/DomainNet_fix_cat345_img35_size70978_fix_ratio2-2-6_size70978"
)
DEFAULT_BASELINE_NAME = "baseline_0312"
DEFAULT_SPLIT = "test"
DEFAULT_OUTPUT_JSON = Path(
    f"./outputs/{DEFAULT_BASELINE_NAME}/{DEFAULT_SPLIT}/determined_rubric/exp_0314/determined_rubric.json"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Check whether eligible baseline samples are covered by per-domain "
            "determined_rubric.json outputs."
        )
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=DEFAULT_DATASET_ROOT,
        help=f"Dataset root path. Default: {DEFAULT_DATASET_ROOT}",
    )
    parser.add_argument(
        "--baseline-name",
        type=str,
        default=DEFAULT_BASELINE_NAME,
        help=f"Baseline folder name under dataset root. Default: {DEFAULT_BASELINE_NAME}",
    )
    parser.add_argument(
        "--split",
        type=str,
        default=DEFAULT_SPLIT,
        help=f"Split to inspect under the baseline root. Default: {DEFAULT_SPLIT}",
    )
    parser.add_argument(
        "--domains",
        nargs="+",
        default=None,
        help="Optional case-insensitive domain filter.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=DEFAULT_OUTPUT_JSON,
        help=(
            "Output base path. Uses the same per-domain layout rule as determine_rubric.py. "
            f"Default: {DEFAULT_OUTPUT_JSON}"
        ),
    )
    parser.add_argument(
        "--show-missing",
        type=int,
        default=5,
        help="How many missing eligible samples to print per domain. Default: 5",
    )
    return parser.parse_args()


def load_json_dict(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}

    raw = path.read_text(encoding="utf-8").strip()
    if not raw:
        return {}

    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError(f"Expected dict JSON in {path}, got {type(data)}")
    return {str(key): value for key, value in data.items()}


def resolve_names_case_insensitive(
    *, requested: list[str] | None, available: list[str], label: str
) -> list[str]:
    if requested is None:
        return available

    mapping = {name.lower(): name for name in available}
    resolved: list[str] = []
    for raw_name in requested:
        key = raw_name.lower()
        if key not in mapping:
            raise ValueError(f"{label} not found: {raw_name}. Available: {', '.join(available)}")
        actual = mapping[key]
        if actual not in resolved:
            resolved.append(actual)
    return resolved


def resolve_output_root_and_filename(output_path: Path) -> tuple[Path, str]:
    if output_path.suffix.lower() == ".json":
        return output_path.parent, output_path.name
    return output_path, "determined_rubric.json"


def build_domain_output_json_path(
    output_path: Path,
    domain_name: str,
    *,
    baseline_name: str,
    split: str,
) -> Path:
    output_root, output_filename = resolve_output_root_and_filename(output_path)
    parts = list(output_root.parts)
    for index in range(len(parts) - 1):
        if parts[index] == baseline_name and parts[index + 1] == split:
            prefix = Path(*parts[: index + 2])
            suffix_parts = parts[index + 2 :]
            if suffix_parts:
                return prefix / domain_name / Path(*suffix_parts) / output_filename
            return prefix / domain_name / output_filename
    return output_root / domain_name / output_filename


def is_non_empty_string(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def is_eligible_baseline_entry(entry: Any) -> bool:
    if not isinstance(entry, dict):
        return False
    return (
        is_non_empty_string(entry.get("baseline_prompt"))
        and is_non_empty_string(entry.get("gt_image_path"))
        and is_non_empty_string(entry.get("baseline_image_path"))
    )


def is_completed_determination(entry: Any) -> bool:
    if not isinstance(entry, dict):
        return False
    if entry.get("status") != "completed":
        return False
    return isinstance(entry.get("selected_rubric"), dict)


def sort_sample_keys(keys: list[str]) -> list[str]:
    def sort_key(value: str) -> tuple[int, int | str]:
        try:
            return (0, int(value))
        except ValueError:
            return (1, value)

    return sorted(keys, key=sort_key)


def main() -> None:
    args = parse_args()

    dataset_root = args.dataset_root.resolve()
    baseline_split_root = dataset_root / args.baseline_name / args.split
    if not baseline_split_root.is_dir():
        raise ValueError(f"Baseline split root does not exist: {baseline_split_root}")

    available_domains = sorted([path.name for path in baseline_split_root.iterdir() if path.is_dir()])
    if not available_domains:
        raise ValueError(f"No domain folders found under: {baseline_split_root}")

    selected_domains = resolve_names_case_insensitive(
        requested=args.domains,
        available=available_domains,
        label="Domain",
    )

    output_json = args.output_json.resolve()
    show_missing = max(0, args.show_missing)

    total_baseline = 0
    total_eligible = 0
    total_completed = 0
    total_missing = 0
    total_not_completed = 0

    print(f"Baseline split root: {baseline_split_root}")
    print(f"Output base path: {output_json}")
    print(f"Domains checked: {', '.join(selected_domains)}")

    for domain_name in selected_domains:
        baseline_json_path = baseline_split_root / domain_name / "baseline.json"
        baseline_data = load_json_dict(baseline_json_path)
        domain_output_path = build_domain_output_json_path(
            output_json,
            domain_name,
            baseline_name=args.baseline_name,
            split=args.split,
        )
        output_data = load_json_dict(domain_output_path)
        samples = output_data.get("samples", {}) if isinstance(output_data, dict) else {}
        if not isinstance(samples, dict):
            samples = {}

        eligible_keys: list[str] = []
        incomplete_keys: list[str] = []
        missing_keys: list[str] = []

        prompt_missing = 0
        gt_missing = 0
        image_missing = 0

        for sample_key, entry in baseline_data.items():
            total_baseline += 1
            if not is_non_empty_string(entry.get("baseline_prompt")):
                prompt_missing += 1
            if not is_non_empty_string(entry.get("gt_image_path")):
                gt_missing += 1
            if not is_non_empty_string(entry.get("baseline_image_path")):
                image_missing += 1

            if not is_eligible_baseline_entry(entry):
                continue

            eligible_keys.append(sample_key)
            output_entry = samples.get(sample_key)
            if output_entry is None:
                missing_keys.append(sample_key)
                continue
            if not is_completed_determination(output_entry):
                incomplete_keys.append(sample_key)

        eligible_set = set(eligible_keys)
        completed_count = sum(
            1 for sample_key in eligible_set if is_completed_determination(samples.get(sample_key))
        )

        total_eligible += len(eligible_keys)
        total_completed += completed_count
        total_missing += len(missing_keys)
        total_not_completed += len(incomplete_keys)

        print(
            f"[{domain_name}] baseline={len(baseline_data)} eligible={len(eligible_keys)} "
            f"completed={completed_count} missing={len(missing_keys)} "
            f"not_completed={len(incomplete_keys)} prompt_missing={prompt_missing} "
            f"gt_missing={gt_missing} baseline_image_missing={image_missing} "
            f"output={domain_output_path}"
        )

        if show_missing > 0 and missing_keys:
            for sample_key in sort_sample_keys(missing_keys)[:show_missing]:
                entry = baseline_data[sample_key]
                print(
                    "  MISSING "
                    f"sample_key={sample_key} "
                    f"gt_image_path={entry.get('gt_image_path')} "
                    f"baseline_prompt={entry.get('baseline_prompt')}"
                )

        if show_missing > 0 and incomplete_keys:
            for sample_key in sort_sample_keys(incomplete_keys)[:show_missing]:
                output_entry = samples.get(sample_key, {})
                print(
                    "  NOT_COMPLETED "
                    f"sample_key={sample_key} "
                    f"status={output_entry.get('status')} "
                    f"error={output_entry.get('error')}"
                )

    print("SUMMARY")
    print(f"total_baseline={total_baseline}")
    print(f"total_eligible={total_eligible}")
    print(f"total_completed={total_completed}")
    print(f"total_missing={total_missing}")
    print(f"total_not_completed={total_not_completed}")

    if total_completed == total_eligible and total_missing == 0 and total_not_completed == 0:
        print("All eligible baseline samples have completed rubric determinations.")
    else:
        print("There are still eligible baseline samples without completed rubric determinations.")


if __name__ == "__main__":
    main()
