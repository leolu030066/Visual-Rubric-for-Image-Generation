#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

DEFAULT_BASELINE_NAME = "baseline_0312"
DEFAULT_TEST_SPLIT = "test"
DEFAULT_DOMAINS = ["Clipart", "Infograph", "Quickdraw", "Real"]
DEFAULT_DETERMINED_RUBRIC_ROOT = Path(f"./outputs/{DEFAULT_BASELINE_NAME}/{DEFAULT_TEST_SPLIT}")
DEFAULT_OUTPUT_ROOT = Path("./demo/accuracy")

DEFAULT_EVAL_PATHS: dict[str, Path] = {
    "Quickdraw": Path("./outputs/evaluation/Quickdraw/baseline_sample1000_random_seed61_paired.json"),
    "Clipart": Path("./outputs/evaluation/Clipart/baseline_sample1000_random_seed47_paired.json"),
    "Infograph": Path("./outputs/evaluation/Infograph/baseline_sample1000_random_seed50_paired.json"),
    "Real": Path("./outputs/evaluation/Real/baseline_sample1000_random_seed58_paired.json"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate rubric selection accuracy for the 1000 random baseline samples "
            "in the four domains and save detailed per-domain results."
        )
    )
    parser.add_argument(
        "--baseline-name",
        type=str,
        default=DEFAULT_BASELINE_NAME,
        help=f"Baseline folder name under outputs/. Default: {DEFAULT_BASELINE_NAME}",
    )
    parser.add_argument(
        "--split",
        type=str,
        default=DEFAULT_TEST_SPLIT,
        help=f"Test split folder name. Default: {DEFAULT_TEST_SPLIT}",
    )
    parser.add_argument(
        "--determined-rubric-root",
        type=Path,
        default=DEFAULT_DETERMINED_RUBRIC_ROOT,
        help=(
            "Base outputs root for determined_rubric files. Per-domain paths are built "
            "as <root>/<domain>/determined_rubric/exp_0314/determined_rubric.json."
        ),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help=f"Directory to write per-domain accuracy JSON files. Default: {DEFAULT_OUTPUT_ROOT}",
    )
    parser.add_argument(
        "--domains",
        nargs="+",
        default=DEFAULT_DOMAINS,
        help="Domain list to evaluate. Default: Clipart Infograph Quickdraw Real",
    )
    parser.add_argument(
        "--eval-path",
        type=Path,
        default=None,
        help=(
            "Optional override path for a single evaluation JSON file. "
            "If set, the same file is used for every requested domain."
        ),
    )
    return parser.parse_args()


def load_json(path: Path) -> Any:
    if not path.exists():
        raise FileNotFoundError(f"JSON file not found: {path}")
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"JSON file is empty: {path}")
    return json.loads(text)


def build_domain_determined_rubric_path(
    base_path: Path, domain: str, baseline_name: str, split: str
) -> Path:
    if base_path.suffix.lower() == ".json":
        parts = list(base_path.parts)
        if domain in parts:
            return base_path

        for index in range(len(parts) - 1):
            if parts[index] == baseline_name and parts[index + 1] == split:
                prefix = Path(*parts[: index + 2])
                suffix = Path(*parts[index + 2 :])
                return prefix / domain / suffix
        return base_path

    parts = list(base_path.parts)
    for index in range(len(parts) - 1):
        if parts[index] == baseline_name and parts[index + 1] == split:
            prefix = Path(*parts[: index + 2])
            suffix_parts = parts[index + 2 :]
            if suffix_parts:
                return prefix / domain / Path(*suffix_parts)
            return prefix / domain / "determined_rubric/exp_0314/determined_rubric.json"
    return base_path / domain / "determined_rubric/exp_0314/determined_rubric.json"


def resolve_eval_path(domain: str, override: Path | None) -> Path:
    if override is not None:
        return override
    if domain not in DEFAULT_EVAL_PATHS:
        raise ValueError(f"No default evaluation JSON path for domain: {domain}")
    return DEFAULT_EVAL_PATHS[domain]


def build_sample_report(
    sample_id: str,
    eval_item: dict[str, Any],
    determined_entry: dict[str, Any],
) -> dict[str, Any]:
    return {
        "sample_id": sample_id,
        "eval_fake_image_path": eval_item.get("path"),
        "eval_real_image_path": None,
        "determined_status": determined_entry.get("status"),
        "selected_rubric": determined_entry.get("selected_rubric"),
        "candidate_rubric_keys": determined_entry.get("rubric_database_keys"),
        "is_correct_domain_rubric": determined_entry.get("is_correct_domain_rubric"),
        "selected_rubric_domain": (
            determined_entry.get("selected_rubric", {}).get("rubric_domain")
            if isinstance(determined_entry.get("selected_rubric"), dict)
            else None
        ),
        "rubric_database_path": determined_entry.get("selected_rubric", {}).get("rubric_path"),
        "selection_method": determined_entry.get("selection_method"),
        "selection_attempts_used": determined_entry.get("selection_attempts_used"),
        "fallback_reason": determined_entry.get("fallback_reason"),
    }


def evaluate_domain(
    domain: str,
    eval_json_path: Path,
    determined_rubric_json_path: Path,
    output_root: Path,
) -> dict[str, Any]:
    eval_data = load_json(eval_json_path)
    determined_data = load_json(determined_rubric_json_path)

    if not isinstance(eval_data, dict):
        raise ValueError(f"Expected dict JSON in evaluation file: {eval_json_path}")
    if not isinstance(determined_data, dict):
        raise ValueError(f"Expected dict JSON in determined rubric file: {determined_rubric_json_path}")

    fake_images = eval_data.get("fake_images", [])
    if not isinstance(fake_images, list):
        raise ValueError(f"Expected fake_images list in {eval_json_path}")

    determined_samples = determined_data.get("samples")
    if not isinstance(determined_samples, dict):
        raise ValueError(
            f"Expected 'samples' dict in determined rubric JSON: {determined_rubric_json_path}"
        )

    sample_records: list[dict[str, Any]] = []
    missing_sample_ids: list[str] = []
    correct_count = 0
    total_count = 0

    for eval_item in fake_images:
        sample_id = str(eval_item.get("sample_id"))
        if sample_id not in determined_samples:
            missing_sample_ids.append(sample_id)
            continue
        determined_entry = determined_samples[sample_id]
        sample_report = build_sample_report(sample_id, eval_item, determined_entry)
        sample_records.append(sample_report)
        total_count += 1
        if sample_report.get("is_correct_domain_rubric") is True:
            correct_count += 1

    accuracy = None
    if total_count > 0:
        accuracy = correct_count / total_count

    output_data = {
        "domain": domain,
        "eval_json_path": str(eval_json_path),
        "determined_rubric_json_path": str(determined_rubric_json_path),
        "sample_count": total_count,
        "missing_sample_ids": missing_sample_ids,
        "correct_count": correct_count,
        "accuracy": accuracy,
        "records": sample_records,
    }

    output_path = output_root / domain / "rubric_acc.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output_data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    return output_data


def main() -> None:
    args = parse_args()
    resolved_domains = [domain for domain in args.domains]
    output_root = args.output_root
    output_root.mkdir(parents=True, exist_ok=True)

    summary: dict[str, Any] = {
        "baseline_name": args.baseline_name,
        "split": args.split,
        "determined_rubric_root": str(args.determined_rubric_root),
        "output_root": str(output_root),
        "domains": [],
    }

    for domain in resolved_domains:
        eval_path = resolve_eval_path(domain, args.eval_path)
        domain_determined_path = build_domain_determined_rubric_path(
            args.determined_rubric_root, domain, args.baseline_name, args.split
        )

        domain_result = evaluate_domain(domain, eval_path, domain_determined_path, output_root)
        summary["domains"].append(
            {
                "domain": domain,
                "eval_json_path": str(eval_path),
                "determined_rubric_json_path": str(domain_determined_path),
                "sample_count": domain_result["sample_count"],
                "correct_count": domain_result["correct_count"],
                "accuracy": domain_result["accuracy"],
            }
        )
        print(
            f"Domain {domain}: {domain_result['correct_count']}/{domain_result['sample_count']} "
            f"correct, accuracy={domain_result['accuracy']:.4f}" if domain_result["accuracy"] is not None else "accuracy=N/A"
        )

    summary_path = output_root / "rubric_acc_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Summary written to {summary_path}")


if __name__ == "__main__":
    main()
