#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import random
import re
import tempfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from time import perf_counter
from typing import Any, TypeVar

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import PILToTensor

try:
    from torchmetrics.image.fid import FrechetInceptionDistance
except ImportError as exc:
    raise SystemExit(
        "torchmetrics.image.fid is required to run evaluate_FID.py. "
        "Please install torchmetrics with FID support."
    ) from exc


DEFAULT_BASELINE_NAME = "baseline_0312"
DEFAULT_TEST_SPLIT = "test"
DEFAULT_OUTPUT_FILENAME = "fid_scores.json"
DEFAULT_OUTPUT_ROOT = Path("outputs/evaluation")
DEFAULT_SETTINGS_JSON = DEFAULT_OUTPUT_ROOT / "fid_settings.jsonc"
# DEFAULT_BATCH_SIZE = 32
DEFAULT_BATCH_SIZE = 1000
DEFAULT_NUM_WORKERS = 0
DEFAULT_RANDOM_SEED = 42

GT_FILENAME = "gt.jpg"
VARIANT_FILENAME_PATTERN = re.compile(
    r"^(baseline|revise_\d+|ablation_revise_\d+)\.jpg$"
)
VARIANT_STEM_PATTERN = re.compile(r"^(baseline|revise_\d+|ablation_revise_\d+)$")
VALID_SETTING_MODES = {"all", "sample"}
VALID_SELECTION_MODES = {"fixed", "random"}

T = TypeVar("T")


@dataclass(frozen=True)
class SampleRecord:
    sample_id: str
    gt_path: Path | None
    variant_paths: dict[str, Path]


@dataclass(frozen=True)
class ImageSelection:
    sample_id: str
    path: Path


@dataclass(frozen=True)
class PairedSelection:
    sample_id: str
    fake_path: Path
    real_path: Path


@dataclass(frozen=True)
class EvalSetting:
    domain: str | None
    exp_name: str | None
    experiment_dir: str | None
    variant: str
    mode: str
    selection: str
    pair_by_sample: bool
    sample_size: int | None
    fake_sample_size: int | None
    real_sample_size: int | None
    seed: int
    shared_sample_group: str | None
    output_name: str | None
    name: str | None


@dataclass(frozen=True)
class ResolvedBatchSetting:
    raw_setting: dict[str, Any]
    setting_index: int
    setting: EvalSetting
    experiment_dir: Path
    domain_name: str
    stats: dict[str, int]
    fake_available: list[ImageSelection]
    real_available: list[ImageSelection]
    paired_available: list[PairedSelection]


@dataclass(frozen=True)
class SharedSamplePlan:
    group_name: str
    mode: str
    selection: str
    pair_by_sample: bool
    seed: int
    fake_sample_ids: tuple[str, ...]
    real_sample_ids: tuple[str, ...]
    paired_sample_ids: tuple[str, ...]


class ImagePathDataset(Dataset[torch.Tensor]):
    def __init__(self, image_paths: list[Path]) -> None:
        self.image_paths = image_paths
        self.to_tensor = PILToTensor()

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, index: int) -> torch.Tensor:
        image_path = self.image_paths[index]
        with Image.open(image_path) as image:
            image = image.convert("RGB")
            image = image.resize((299, 299), resample=Image.BILINEAR)
            return self.to_tensor(image)


def format_duration(seconds: float) -> str:
    total_seconds = max(int(seconds), 0)
    hours, remainder = divmod(total_seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours:d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def print_progress(message: str) -> None:
    timestamp = datetime.now().strftime("%H:%M:%S")
    print(f"[{timestamp}] {message}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compute FID scores for baseline / revise_* / ablation_revise_* "
            "images against gt.jpg. Supports both legacy single-run mode and "
            "settings-list batch mode."
        )
    )
    parser.add_argument(
        "--settings-json",
        type=Path,
        default=None,
        help=(
            "JSON/JSONC file containing a list of evaluation settings. "
            "Supports //, #, and /* ... */ comments. "
            f"If omitted, the script defaults to {DEFAULT_SETTINGS_JSON} when no legacy "
            "experiment arguments are provided."
        ),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help=(
            "Directory for batch setting outputs. "
            f"Default: {DEFAULT_OUTPUT_ROOT}"
        ),
    )
    parser.add_argument(
        "--default-exp-name",
        type=str,
        default=None,
        help=(
            "Default exp_* directory used by settings-json entries when they specify a domain "
            "but not an explicit exp_name or experiment_dir."
        ),
    )
    parser.add_argument(
        "--experiment-dir",
        type=Path,
        nargs="+",
        help=(
            "Legacy mode: one or more experiment directories such as "
            "outputs/baseline_0312/test/Clipart/exp_0315. "
            "If a sample directory is given instead, its parent experiment "
            "directory will be used automatically."
        ),
    )
    parser.add_argument(
        "--baseline-name",
        type=str,
        default=DEFAULT_BASELINE_NAME,
        help=f"Baseline folder name under outputs/. Default: {DEFAULT_BASELINE_NAME}",
    )
    parser.add_argument(
        "--test-split",
        type=str,
        default=DEFAULT_TEST_SPLIT,
        help=f"Split folder name under outputs/<baseline>/. Default: {DEFAULT_TEST_SPLIT}",
    )
    parser.add_argument(
        "--domains",
        nargs="+",
        default=None,
        help=(
            "Legacy mode: optional domain filter when experiment directories are discovered "
            "automatically. Example: --domains Clipart Sketch"
        ),
    )
    parser.add_argument(
        "--exp-name",
        nargs="+",
        default=None,
        help=(
            "Legacy mode: optional experiment directory names to evaluate under each domain. "
            "Example: --exp-name exp_0315 exp_0401. Defaults to all exp_* dirs."
        ),
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Torch device for FID computation. Defaults to cuda when available, else cpu.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help=f"Batch size for feature extraction. Default: {DEFAULT_BATCH_SIZE}",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=DEFAULT_NUM_WORKERS,
        help=f"DataLoader worker count. Default: {DEFAULT_NUM_WORKERS}",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Legacy mode: optional limit on the number of sample subdirectories per experiment.",
    )
    parser.add_argument(
        "--output-filename",
        type=str,
        default=DEFAULT_OUTPUT_FILENAME,
        help=(
            "Legacy mode: filename written inside each experiment directory. "
            f"Default: {DEFAULT_OUTPUT_FILENAME}. Use an empty string to disable saving."
        ),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite an existing output JSON file.",
    )
    return parser.parse_args()


def resolve_device(device_arg: str | None) -> torch.device:
    if device_arg:
        return torch.device(device_arg)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def normalize_experiment_dir(path: Path) -> Path:
    path = path.expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Path does not exist: {path}")
    if not path.is_dir():
        raise NotADirectoryError(f"Path is not a directory: {path}")
    if (path / GT_FILENAME).is_file():
        return path.parent
    return path


def domain_sort_key(path: Path) -> tuple[int, str]:
    return (0, path.name.lower())


def sample_name_sort_key(sample_name: str) -> tuple[int, int | str]:
    if sample_name.isdigit():
        return (0, int(sample_name))
    return (1, sample_name)


def sample_path_sort_key(path: Path) -> tuple[int, int | str]:
    return sample_name_sort_key(path.name)


def variant_sort_key(name: str) -> tuple[int, int, str]:
    if name == "baseline":
        return (0, 0, name)

    revise_match = re.fullmatch(r"revise_(\d+)", name)
    if revise_match:
        return (1, int(revise_match.group(1)), name)

    ablation_match = re.fullmatch(r"ablation_revise_(\d+)", name)
    if ablation_match:
        return (2, int(ablation_match.group(1)), name)

    return (3, 0, name)


def format_path(path: Path, workspace_root: Path) -> str:
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(workspace_root))
    except ValueError:
        return str(resolved)


def match_domain_dirs(root_dir: Path, requested_domains: list[str] | None) -> list[Path]:
    candidate_dirs = [
        child
        for child in root_dir.iterdir()
        if child.is_dir()
        and any(grandchild.is_dir() and grandchild.name.startswith("exp_") for grandchild in child.iterdir())
    ]
    candidate_dirs.sort(key=domain_sort_key)

    if requested_domains is None:
        return candidate_dirs

    available_by_lower = {path.name.lower(): path for path in candidate_dirs}
    matched_dirs: list[Path] = []
    missing_domains: list[str] = []
    for domain in requested_domains:
        matched = available_by_lower.get(domain.lower())
        if matched is None:
            missing_domains.append(domain)
            continue
        matched_dirs.append(matched)

    if missing_domains:
        raise ValueError(
            "Could not find domain directories under "
            f"{root_dir}: {', '.join(missing_domains)}"
        )

    return matched_dirs


def discover_experiment_dirs(args: argparse.Namespace) -> list[Path]:
    if args.experiment_dir:
        experiment_dirs = [normalize_experiment_dir(path) for path in args.experiment_dir]
    else:
        root_dir = Path("outputs") / args.baseline_name / args.test_split
        if not root_dir.is_dir():
            raise FileNotFoundError(f"Output root does not exist: {root_dir.resolve()}")

        experiment_dirs = []
        for domain_dir in match_domain_dirs(root_dir, args.domains):
            if args.exp_name:
                for exp_name in args.exp_name:
                    exp_dir = domain_dir / exp_name
                    if exp_dir.is_dir():
                        experiment_dirs.append(exp_dir.resolve())
                    else:
                        raise FileNotFoundError(f"Experiment directory not found: {exp_dir.resolve()}")
            else:
                experiment_dirs.extend(
                    sorted(
                        [
                            child.resolve()
                            for child in domain_dir.iterdir()
                            if child.is_dir() and child.name.startswith("exp_")
                        ],
                        key=lambda path: path.name,
                    )
                )

    deduplicated: list[Path] = []
    seen: set[Path] = set()
    for exp_dir in experiment_dirs:
        resolved = exp_dir.resolve()
        if resolved in seen:
            continue
        if not resolved.is_dir():
            raise NotADirectoryError(f"Experiment directory not found: {resolved}")
        deduplicated.append(resolved)
        seen.add(resolved)

    if not deduplicated:
        raise ValueError("No experiment directories found to evaluate.")

    return deduplicated


def parse_positive_int(value: Any, field_name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be an integer, not a boolean.")
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must be an integer.") from exc
    if parsed <= 0:
        raise ValueError(f"{field_name} must be > 0.")
    return parsed


def parse_optional_positive_int(value: Any, field_name: str) -> int | None:
    if value is None:
        return None
    return parse_positive_int(value, field_name)


def parse_bool(value: Any, field_name: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "1", "yes", "y"}:
            return True
        if lowered in {"false", "0", "no", "n"}:
            return False
    raise ValueError(f"{field_name} must be a boolean.")


def normalize_variant_name(value: Any) -> str:
    if not isinstance(value, str):
        raise ValueError("variant must be a string.")
    variant = value.strip()
    if not variant:
        raise ValueError("variant cannot be empty.")
    if variant.endswith(".jpg"):
        variant = variant[:-4]
    if variant == "baseline":
        return variant

    revise_match = re.fullmatch(r"revise_?(\d+)", variant)
    if revise_match:
        return f"revise_{int(revise_match.group(1))}"

    ablation_match = re.fullmatch(r"ablation_revise_?(\d+)", variant)
    if ablation_match:
        return f"ablation_revise_{int(ablation_match.group(1))}"

    if VARIANT_STEM_PATTERN.fullmatch(variant):
        return variant

    raise ValueError(
        "variant must be one of baseline / revise_<n> / ablation_revise_<n>."
    )


def normalize_setting_mode(value: Any) -> str:
    if not isinstance(value, str):
        raise ValueError("mode must be a string.")
    mode = value.strip().lower()
    if mode not in VALID_SETTING_MODES:
        raise ValueError("mode must be 'all' or 'sample'.")
    return mode


def normalize_selection_mode(value: Any) -> str:
    if value is None:
        return "fixed"
    if not isinstance(value, str):
        raise ValueError("selection must be a string.")
    selection = value.strip().lower()
    if selection == "fix":
        selection = "fixed"
    if selection not in VALID_SELECTION_MODES:
        raise ValueError("selection must be 'fixed' or 'random'.")
    return selection


def parse_setting_entry(entry: dict[str, Any], index: int) -> EvalSetting:
    if "variant" not in entry:
        raise ValueError(f"settings[{index}] is missing required field 'variant'.")

    domain = entry.get("domain")
    if domain is not None:
        if not isinstance(domain, str) or not domain.strip():
            raise ValueError(f"settings[{index}].domain must be a non-empty string when provided.")
        domain = domain.strip()

    exp_name = entry.get("exp_name")
    if exp_name is not None:
        if not isinstance(exp_name, str) or not exp_name.strip():
            raise ValueError(f"settings[{index}].exp_name must be a non-empty string when provided.")
        exp_name = exp_name.strip()

    experiment_dir = entry.get("experiment_dir")
    if experiment_dir is not None:
        if not isinstance(experiment_dir, str) or not experiment_dir.strip():
            raise ValueError(
                f"settings[{index}].experiment_dir must be a non-empty string when provided."
            )
        experiment_dir = experiment_dir.strip()

    if experiment_dir is None and domain is None:
        raise ValueError(
            f"settings[{index}] must provide either 'experiment_dir' or 'domain'."
        )

    mode = normalize_setting_mode(entry.get("mode", "all"))
    selection = normalize_selection_mode(entry.get("selection", "fixed"))
    pair_by_sample = parse_bool(entry.get("pair_by_sample", True), f"settings[{index}].pair_by_sample")
    seed = parse_positive_int(entry.get("seed", DEFAULT_RANDOM_SEED), f"settings[{index}].seed")

    sample_size = parse_optional_positive_int(entry.get("sample_size"), f"settings[{index}].sample_size")
    fake_sample_size = parse_optional_positive_int(
        entry.get("fake_sample_size"),
        f"settings[{index}].fake_sample_size",
    )
    real_sample_size = parse_optional_positive_int(
        entry.get("real_sample_size"),
        f"settings[{index}].real_sample_size",
    )

    if mode == "all":
        sample_size = None if sample_size is None else sample_size
    else:
        if sample_size is None and fake_sample_size is None and real_sample_size is None:
            raise ValueError(
                f"settings[{index}] mode=sample requires sample_size or fake_sample_size / real_sample_size."
            )

    shared_sample_group = entry.get("shared_sample_group", entry.get("shared_subset_group"))
    if shared_sample_group is not None:
        if not isinstance(shared_sample_group, str) or not shared_sample_group.strip():
            raise ValueError(
                f"settings[{index}].shared_sample_group must be a non-empty string when provided."
            )
        shared_sample_group = shared_sample_group.strip()

    output_name = entry.get("output_name")
    if output_name is not None:
        if not isinstance(output_name, str) or not output_name.strip():
            raise ValueError(f"settings[{index}].output_name must be a non-empty string when provided.")
        output_name = output_name.strip()

    name = entry.get("name")
    if name is not None:
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"settings[{index}].name must be a non-empty string when provided.")
        name = name.strip()

    return EvalSetting(
        domain=domain,
        exp_name=exp_name,
        experiment_dir=experiment_dir,
        variant=normalize_variant_name(entry["variant"]),
        mode=mode,
        selection=selection,
        pair_by_sample=pair_by_sample,
        sample_size=sample_size,
        fake_sample_size=fake_sample_size,
        real_sample_size=real_sample_size,
        seed=seed,
        shared_sample_group=shared_sample_group,
        output_name=output_name,
        name=name,
    )


def strip_json_comments(text: str) -> str:
    result: list[str] = []
    in_string = False
    in_line_comment = False
    in_block_comment = False
    escape = False
    index = 0

    while index < len(text):
        char = text[index]
        next_char = text[index + 1] if index + 1 < len(text) else ""

        if in_line_comment:
            if char == "\n":
                in_line_comment = False
                result.append(char)
            index += 1
            continue

        if in_block_comment:
            if char == "*" and next_char == "/":
                in_block_comment = False
                index += 2
                continue
            if char == "\n":
                result.append(char)
            index += 1
            continue

        if in_string:
            result.append(char)
            if escape:
                escape = False
            elif char == "\\":
                escape = True
            elif char == '"':
                in_string = False
            index += 1
            continue

        if char == '"':
            in_string = True
            result.append(char)
            index += 1
            continue

        if char == "/" and next_char == "/":
            in_line_comment = True
            index += 2
            continue

        if char == "/" and next_char == "*":
            in_block_comment = True
            index += 2
            continue

        if char == "#":
            in_line_comment = True
            index += 1
            continue

        result.append(char)
        index += 1

    return "".join(result)


def load_settings_json(path: Path) -> list[tuple[dict[str, Any], EvalSetting]]:
    settings_path = path.expanduser().resolve()
    if not settings_path.is_file():
        raise FileNotFoundError(f"Settings JSON not found: {settings_path}")

    raw_text = settings_path.read_text(encoding="utf-8")
    payload = json.loads(strip_json_comments(raw_text))

    if isinstance(payload, dict):
        payload = payload.get("settings")

    if not isinstance(payload, list):
        raise ValueError("Settings JSON must be a list or an object with a 'settings' list.")
    if not payload:
        raise ValueError("Settings JSON is empty.")

    parsed_settings: list[tuple[dict[str, Any], EvalSetting]] = []
    for index, entry in enumerate(payload):
        if not isinstance(entry, dict):
            raise ValueError(f"settings[{index}] must be a JSON object.")
        parsed_settings.append((dict(entry), parse_setting_entry(entry, index)))

    return parsed_settings


def collect_sample_records(
    experiment_dir: Path,
    limit: int | None = None,
) -> tuple[list[SampleRecord], dict[str, int]]:
    sample_dirs = sorted(
        [child for child in experiment_dir.iterdir() if child.is_dir()],
        key=sample_path_sort_key,
    )
    if limit is not None:
        sample_dirs = sample_dirs[:limit]

    records: list[SampleRecord] = []
    stats = {
        "sample_dirs_scanned": len(sample_dirs),
        "sample_dirs_with_gt": 0,
        "sample_dirs_missing_gt": 0,
    }

    for sample_dir in sample_dirs:
        gt_path = sample_dir / GT_FILENAME
        if gt_path.is_file():
            stats["sample_dirs_with_gt"] += 1
            resolved_gt_path: Path | None = gt_path
        else:
            stats["sample_dirs_missing_gt"] += 1
            resolved_gt_path = None

        variant_paths: dict[str, Path] = {}
        for image_path in sorted(sample_dir.glob("*.jpg")):
            if not VARIANT_FILENAME_PATTERN.fullmatch(image_path.name):
                continue
            variant_paths[image_path.stem] = image_path

        records.append(
            SampleRecord(
                sample_id=sample_dir.name,
                gt_path=resolved_gt_path,
                variant_paths=variant_paths,
            )
        )

    return records, stats


def build_variant_pairs_from_records(records: list[SampleRecord]) -> dict[str, dict[str, Any]]:
    variant_pairs: dict[str, dict[str, Any]] = {}
    for record in records:
        if record.gt_path is None:
            continue
        for variant_name, variant_path in record.variant_paths.items():
            bucket = variant_pairs.setdefault(
                variant_name,
                {"generated_paths": [], "gt_paths": [], "sample_ids": []},
            )
            bucket["generated_paths"].append(variant_path)
            bucket["gt_paths"].append(record.gt_path)
            bucket["sample_ids"].append(record.sample_id)
    return variant_pairs


def make_dataloader(
    image_paths: list[Path],
    batch_size: int,
    num_workers: int,
    device: torch.device,
) -> DataLoader[torch.Tensor]:
    return DataLoader(
        ImagePathDataset(image_paths),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )


def update_metric_from_paths(
    metric: FrechetInceptionDistance,
    image_paths: list[Path],
    *,
    real: bool,
    batch_size: int,
    num_workers: int,
    device: torch.device,
    progress_label: str | None = None,
) -> None:
    dataloader = make_dataloader(
        image_paths=image_paths,
        batch_size=batch_size,
        num_workers=num_workers,
        device=device,
    )
    total_images = len(image_paths)
    total_batches = len(dataloader)
    started_at = perf_counter()
    processed_images = 0

    for batch_index, batch in enumerate(dataloader, start=1):
        metric.update(batch.to(device, non_blocking=True), real=real)
        processed_images += int(batch.shape[0])

        if progress_label and (batch_index == 1 or batch_index == total_batches or batch_index % 10 == 0):
            elapsed = perf_counter() - started_at
            avg_batch_time = elapsed / batch_index
            remaining = max(total_batches - batch_index, 0) * avg_batch_time
            print_progress(
                f"{progress_label}: {processed_images}/{total_images} images "
                f"({batch_index}/{total_batches} batches), "
                f"elapsed {format_duration(elapsed)}, eta {format_duration(remaining)}"
            )


def compute_fid(
    metric: FrechetInceptionDistance,
    fake_paths: list[Path],
    real_paths: list[Path],
    *,
    batch_size: int,
    num_workers: int,
    device: torch.device,
    progress_prefix: str | None = None,
) -> float:
    metric.reset()
    update_metric_from_paths(
        metric,
        real_paths,
        real=True,
        batch_size=batch_size,
        num_workers=num_workers,
        device=device,
        progress_label=f"{progress_prefix} real" if progress_prefix else None,
    )
    update_metric_from_paths(
        metric,
        fake_paths,
        real=False,
        batch_size=batch_size,
        num_workers=num_workers,
        device=device,
        progress_label=f"{progress_prefix} fake" if progress_prefix else None,
    )
    return float(metric.compute().detach().cpu().item())


def write_json_atomic(output_path: Path, payload: dict[str, Any]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=output_path.parent,
        prefix=f"{output_path.name}.",
        suffix=".tmp",
        delete=False,
    ) as temp_file:
        json.dump(payload, temp_file, ensure_ascii=False, indent=2)
        temp_file.write("\n")
        temp_path = Path(temp_file.name)
    temp_path.replace(output_path)


def evaluate_experiment(
    experiment_dir: Path,
    *,
    metric: FrechetInceptionDistance,
    batch_size: int,
    num_workers: int,
    limit: int | None,
    device: torch.device,
) -> dict[str, Any]:
    records, stats = collect_sample_records(experiment_dir, limit)
    variant_pairs = build_variant_pairs_from_records(records)

    results: dict[str, Any] = {
        "evaluated_at": datetime.now().isoformat(timespec="seconds"),
        "experiment_dir": str(experiment_dir),
        "domain": experiment_dir.parent.name,
        "experiment_name": experiment_dir.name,
        "target_name": "gt",
        "device": str(device),
        "batch_size": batch_size,
        "num_workers": num_workers,
        **stats,
        "variants": {},
    }

    if not variant_pairs:
        raise ValueError(
            f"No supported image variants found under experiment directory: {experiment_dir}"
        )

    for variant_name in sorted(variant_pairs, key=variant_sort_key):
        fake_paths = variant_pairs[variant_name]["generated_paths"]
        real_paths = variant_pairs[variant_name]["gt_paths"]
        num_pairs = len(fake_paths)
        variant_result: dict[str, Any] = {
            "num_pairs": num_pairs,
            "missing_against_gt": stats["sample_dirs_with_gt"] - num_pairs,
        }

        if len(fake_paths) < 2 or len(real_paths) < 2:
            variant_result["status"] = "skipped"
            variant_result["reason"] = "FID requires at least 2 images in each set."
            results["variants"][variant_name] = variant_result
            continue

        variant_result["status"] = "completed"
        variant_result["fid"] = compute_fid(
            metric,
            fake_paths,
            real_paths,
            batch_size=batch_size,
            num_workers=num_workers,
            device=device,
        )
        results["variants"][variant_name] = variant_result

    return results


def choose_items(
    items: list[T],
    count: int,
    *,
    selection: str,
    seed: int,
    sort_key: Any,
) -> list[T]:
    if count > len(items):
        raise ValueError(f"Requested {count} items but only {len(items)} are available.")
    if selection == "fixed":
        return items[:count]
    rng = random.Random(seed)
    chosen = rng.sample(items, count)
    return sorted(chosen, key=sort_key)


def build_sample_id_map(items: list[T], item_label: str) -> dict[str, T]:
    mapping: dict[str, T] = {}
    for item in items:
        sample_id = getattr(item, "sample_id")
        if sample_id in mapping:
            raise ValueError(f"Duplicate sample_id {sample_id!r} found in {item_label}.")
        mapping[sample_id] = item
    return mapping


def intersect_sample_id_lists(sample_id_lists: list[set[str]]) -> list[str]:
    if not sample_id_lists:
        return []
    common_ids = set(sample_id_lists[0])
    for sample_ids in sample_id_lists[1:]:
        common_ids &= sample_ids
    return sorted(common_ids, key=sample_name_sort_key)


def prepare_batch_settings(
    loaded_settings: list[tuple[dict[str, Any], EvalSetting]],
    args: argparse.Namespace,
) -> list[ResolvedBatchSetting]:
    records_cache: dict[Path, tuple[list[SampleRecord], dict[str, int]]] = {}
    prepared_settings: list[ResolvedBatchSetting] = []

    for setting_index, (raw_setting, setting) in enumerate(loaded_settings):
        experiment_dir = resolve_setting_experiment_dir(setting, args)
        cache_key = experiment_dir.resolve()
        cached_records = records_cache.get(cache_key)
        if cached_records is None:
            cached_records = collect_sample_records(cache_key)
            records_cache[cache_key] = cached_records

        records, stats = cached_records
        fake_available, real_available, paired_available = build_available_selections(records, setting.variant)
        prepared_settings.append(
            ResolvedBatchSetting(
                raw_setting=raw_setting,
                setting_index=setting_index,
                setting=setting,
                experiment_dir=cache_key,
                domain_name=cache_key.parent.name,
                stats=dict(stats),
                fake_available=fake_available,
                real_available=real_available,
                paired_available=paired_available,
            )
        )

    return prepared_settings


def validate_shared_sample_group(
    group_name: str,
    experiment_dir: Path,
    grouped_settings: list[ResolvedBatchSetting],
) -> tuple[int | None, int | None]:
    reference = grouped_settings[0].setting
    reference_counts = resolve_requested_counts(reference)

    for context in grouped_settings[1:]:
        current = context.setting
        if current.mode != reference.mode:
            raise ValueError(
                f"Shared sample group {group_name!r} under {experiment_dir} mixes mode={reference.mode!r} "
                f"and mode={current.mode!r}."
            )
        if current.pair_by_sample != reference.pair_by_sample:
            raise ValueError(
                f"Shared sample group {group_name!r} under {experiment_dir} mixes "
                f"pair_by_sample={reference.pair_by_sample} and {current.pair_by_sample}."
            )
        if resolve_requested_counts(current) != reference_counts:
            raise ValueError(
                f"Shared sample group {group_name!r} under {experiment_dir} must use the same "
                "sample_size / fake_sample_size / real_sample_size across all settings."
            )
        if current.mode == "sample" and current.selection != reference.selection:
            raise ValueError(
                f"Shared sample group {group_name!r} under {experiment_dir} mixes "
                f"selection={reference.selection!r} and selection={current.selection!r}."
            )
        if (
            current.mode == "sample"
            and current.selection == "random"
            and current.seed != reference.seed
        ):
            raise ValueError(
                f"Shared sample group {group_name!r} under {experiment_dir} must use the same seed "
                "across all random-sample settings."
            )

    return reference_counts


def build_shared_sample_plans(
    prepared_settings: list[ResolvedBatchSetting],
) -> dict[tuple[Path, str], SharedSamplePlan]:
    grouped_settings: dict[tuple[Path, str], list[ResolvedBatchSetting]] = {}
    for context in prepared_settings:
        group_name = context.setting.shared_sample_group
        if group_name is None:
            continue
        group_key = (context.experiment_dir, group_name)
        grouped_settings.setdefault(group_key, []).append(context)

    plans: dict[tuple[Path, str], SharedSamplePlan] = {}
    for (experiment_dir, group_name), contexts in grouped_settings.items():
        requested_fake_count, requested_real_count = validate_shared_sample_group(
            group_name,
            experiment_dir,
            contexts,
        )
        reference = contexts[0].setting

        if reference.pair_by_sample:
            common_ids = intersect_sample_id_lists(
                [{item.sample_id for item in context.paired_available} for context in contexts]
            )
            selected_paired_ids = common_ids
            if reference.mode == "sample":
                if requested_fake_count is None:
                    raise ValueError("sample mode must resolve requested counts.")
                selected_paired_ids = choose_items(
                    common_ids,
                    requested_fake_count,
                    selection=reference.selection,
                    seed=reference.seed,
                    sort_key=sample_name_sort_key,
                )

            selected_ids = tuple(selected_paired_ids)
            plans[(experiment_dir, group_name)] = SharedSamplePlan(
                group_name=group_name,
                mode=reference.mode,
                selection=reference.selection,
                pair_by_sample=True,
                seed=reference.seed,
                fake_sample_ids=selected_ids,
                real_sample_ids=selected_ids,
                paired_sample_ids=selected_ids,
            )
            continue

        common_fake_ids = intersect_sample_id_lists(
            [{item.sample_id for item in context.fake_available} for context in contexts]
        )
        common_real_ids = intersect_sample_id_lists(
            [{item.sample_id for item in context.real_available} for context in contexts]
        )

        selected_fake_ids = common_fake_ids
        selected_real_ids = common_real_ids
        if reference.mode == "sample":
            if requested_fake_count is None or requested_real_count is None:
                raise ValueError("sample mode must resolve requested counts.")
            selected_fake_ids = choose_items(
                common_fake_ids,
                requested_fake_count,
                selection=reference.selection,
                seed=reference.seed,
                sort_key=sample_name_sort_key,
            )
            selected_real_ids = choose_items(
                common_real_ids,
                requested_real_count,
                selection=reference.selection,
                seed=reference.seed + 1 if reference.selection == "random" else reference.seed,
                sort_key=sample_name_sort_key,
            )

        plans[(experiment_dir, group_name)] = SharedSamplePlan(
            group_name=group_name,
            mode=reference.mode,
            selection=reference.selection,
            pair_by_sample=False,
            seed=reference.seed,
            fake_sample_ids=tuple(selected_fake_ids),
            real_sample_ids=tuple(selected_real_ids),
            paired_sample_ids=(),
        )

    return plans


def apply_shared_sample_plan(
    context: ResolvedBatchSetting,
    plan: SharedSamplePlan,
) -> tuple[list[ImageSelection], list[ImageSelection], list[PairedSelection]]:
    if context.setting.pair_by_sample:
        paired_map = build_sample_id_map(context.paired_available, "paired selections")
        selected_pairs = [paired_map[sample_id] for sample_id in plan.paired_sample_ids]
        selected_fake = [
            ImageSelection(sample_id=item.sample_id, path=item.fake_path)
            for item in selected_pairs
        ]
        selected_real = [
            ImageSelection(sample_id=item.sample_id, path=item.real_path)
            for item in selected_pairs
        ]
        return selected_fake, selected_real, selected_pairs

    fake_map = build_sample_id_map(context.fake_available, "fake selections")
    real_map = build_sample_id_map(context.real_available, "real selections")
    selected_fake = [fake_map[sample_id] for sample_id in plan.fake_sample_ids]
    selected_real = [real_map[sample_id] for sample_id in plan.real_sample_ids]
    return selected_fake, selected_real, []


def resolve_setting_experiment_dir(
    setting: EvalSetting,
    args: argparse.Namespace,
) -> Path:
    if setting.experiment_dir is not None:
        return normalize_experiment_dir(Path(setting.experiment_dir))

    assert setting.domain is not None
    domain_dir = Path("outputs") / args.baseline_name / args.test_split / setting.domain
    if not domain_dir.is_dir():
        raise FileNotFoundError(f"Domain directory not found: {domain_dir.resolve()}")

    resolved_exp_name = setting.exp_name or args.default_exp_name
    if resolved_exp_name is not None:
        exp_dir = domain_dir / resolved_exp_name
        if not exp_dir.is_dir():
            raise FileNotFoundError(f"Experiment directory not found: {exp_dir.resolve()}")
        return exp_dir.resolve()

    candidate_exp_dirs = sorted(
        [child for child in domain_dir.iterdir() if child.is_dir() and child.name.startswith("exp_")],
        key=lambda path: path.name,
    )
    if len(candidate_exp_dirs) == 1:
        return candidate_exp_dirs[0].resolve()

    candidate_names = ", ".join(path.name for path in candidate_exp_dirs)
    raise ValueError(
        f"Could not resolve a unique experiment directory for domain {setting.domain}. "
        f"Available exp dirs: {candidate_names or 'none'}. "
        "Provide exp_name in the setting or use --default-exp-name."
    )


def resolve_requested_counts(setting: EvalSetting) -> tuple[int | None, int | None]:
    if setting.mode == "all":
        return None, None

    if setting.pair_by_sample:
        if setting.sample_size is not None:
            return setting.sample_size, setting.sample_size
        if (
            setting.fake_sample_size is not None
            and setting.real_sample_size is not None
            and setting.fake_sample_size == setting.real_sample_size
        ):
            return setting.fake_sample_size, setting.real_sample_size
        raise ValueError(
            "Paired sample mode requires sample_size, or equal fake_sample_size and real_sample_size."
        )

    fake_count = setting.fake_sample_size or setting.sample_size
    real_count = setting.real_sample_size or setting.sample_size
    if fake_count is None or real_count is None:
        raise ValueError(
            "Unpaired sample mode requires sample_size, or both fake_sample_size and real_sample_size."
        )
    return fake_count, real_count


def build_available_selections(
    records: list[SampleRecord],
    variant: str,
) -> tuple[list[ImageSelection], list[ImageSelection], list[PairedSelection]]:
    fake_images: list[ImageSelection] = []
    real_images: list[ImageSelection] = []
    paired_images: list[PairedSelection] = []

    for record in records:
        if record.gt_path is not None:
            real_images.append(ImageSelection(sample_id=record.sample_id, path=record.gt_path))

        fake_path = record.variant_paths.get(variant)
        if fake_path is not None:
            fake_images.append(ImageSelection(sample_id=record.sample_id, path=fake_path))
            if record.gt_path is not None:
                paired_images.append(
                    PairedSelection(
                        sample_id=record.sample_id,
                        fake_path=fake_path,
                        real_path=record.gt_path,
                    )
                )

    fake_images.sort(key=lambda item: sample_name_sort_key(item.sample_id))
    real_images.sort(key=lambda item: sample_name_sort_key(item.sample_id))
    paired_images.sort(key=lambda item: sample_name_sort_key(item.sample_id))
    return fake_images, real_images, paired_images


def selection_to_dict(selection: ImageSelection, workspace_root: Path) -> dict[str, str]:
    return {
        "sample_id": selection.sample_id,
        "path": format_path(selection.path, workspace_root),
    }


def paired_selection_to_dict(selection: PairedSelection, workspace_root: Path) -> dict[str, str]:
    return {
        "sample_id": selection.sample_id,
        "fake_path": format_path(selection.fake_path, workspace_root),
        "real_path": format_path(selection.real_path, workspace_root),
    }


def variant_filename_token(variant: str) -> str:
    if variant == "baseline":
        return "baseline"
    revise_match = re.fullmatch(r"revise_(\d+)", variant)
    if revise_match:
        return f"revise{int(revise_match.group(1))}"
    ablation_match = re.fullmatch(r"ablation_revise_(\d+)", variant)
    if ablation_match:
        return f"ablation_revise{int(ablation_match.group(1))}"
    return re.sub(r"[^A-Za-z0-9_]+", "", variant)


def sanitize_filename_token(token: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]+", "", token)


def build_batch_output_name(setting: EvalSetting) -> str:
    if setting.output_name is not None:
        output_name = setting.output_name
        if not output_name.endswith(".json"):
            output_name = f"{output_name}.json"
        return output_name

    tokens = [variant_filename_token(setting.variant)]
    if setting.mode == "all":
        tokens.append("all")
    else:
        requested_fake_count, requested_real_count = resolve_requested_counts(setting)
        if requested_fake_count is None or requested_real_count is None:
            raise ValueError("sample mode must resolve requested counts.")
        if requested_fake_count == requested_real_count:
            tokens.append(f"sample{requested_fake_count}")
        else:
            tokens.extend([f"fake{requested_fake_count}", f"real{requested_real_count}"])
        if setting.selection == "random":
            tokens.extend(["random", f"seed{setting.seed}"])
        else:
            tokens.append("fix")
    tokens.append("paired" if setting.pair_by_sample else "unpaired")
    return "_".join(tokens) + ".json"


def resolve_batch_output_path(
    setting: EvalSetting,
    *,
    domain_name: str,
    output_root: Path,
) -> Path:
    output_name = build_batch_output_name(setting)
    domain_dir = output_root / sanitize_filename_token(domain_name)
    return (domain_dir / output_name).resolve()


def evaluate_setting(
    *,
    context: ResolvedBatchSetting,
    total_settings: int,
    args: argparse.Namespace,
    metric: FrechetInceptionDistance,
    batch_size: int,
    num_workers: int,
    device: torch.device,
    workspace_root: Path,
    shared_sample_plans: dict[tuple[Path, str], SharedSamplePlan],
) -> tuple[dict[str, Any], Path]:
    raw_setting = context.raw_setting
    setting_index = context.setting_index
    setting = context.setting
    experiment_dir = context.experiment_dir
    stats = context.stats
    fake_available = context.fake_available
    real_available = context.real_available
    paired_available = context.paired_available

    shared_plan: SharedSamplePlan | None = None
    if setting.shared_sample_group is not None:
        shared_plan = shared_sample_plans[(experiment_dir, setting.shared_sample_group)]

    if shared_plan is not None:
        selected_fake, selected_real, selected_pairs = apply_shared_sample_plan(
            context,
            shared_plan,
        )
    elif setting.mode == "all":
        if setting.pair_by_sample:
            selected_pairs = paired_available
            selected_fake = [
                ImageSelection(sample_id=item.sample_id, path=item.fake_path)
                for item in selected_pairs
            ]
            selected_real = [
                ImageSelection(sample_id=item.sample_id, path=item.real_path)
                for item in selected_pairs
            ]
        else:
            selected_pairs = []
            selected_fake = fake_available
            selected_real = real_available
    else:
        requested_fake_count, requested_real_count = resolve_requested_counts(setting)
        if requested_fake_count is None or requested_real_count is None:
            raise ValueError("sample mode must resolve requested counts.")

        if setting.pair_by_sample:
            selected_pairs = choose_items(
                paired_available,
                requested_fake_count,
                selection=setting.selection,
                seed=setting.seed,
                sort_key=lambda item: sample_name_sort_key(item.sample_id),
            )
            selected_fake = [
                ImageSelection(sample_id=item.sample_id, path=item.fake_path)
                for item in selected_pairs
            ]
            selected_real = [
                ImageSelection(sample_id=item.sample_id, path=item.real_path)
                for item in selected_pairs
            ]
        else:
            selected_pairs = []
            selected_fake = choose_items(
                fake_available,
                requested_fake_count,
                selection=setting.selection,
                seed=setting.seed,
                sort_key=lambda item: sample_name_sort_key(item.sample_id),
            )
            selected_real = choose_items(
                real_available,
                requested_real_count,
                selection=setting.selection,
                seed=setting.seed + 1 if setting.selection == "random" else setting.seed,
                sort_key=lambda item: sample_name_sort_key(item.sample_id),
            )

    domain_name = context.domain_name
    output_path = resolve_batch_output_path(
        setting,
        domain_name=domain_name,
        output_root=args.output_root,
    )
    setting_label = f"Setting {setting_index + 1}/{total_settings}"
    shared_label = (
        f", shared_group={setting.shared_sample_group}"
        if setting.shared_sample_group is not None
        else ""
    )
    print_progress(
        f"{setting_label}: {domain_name}/{experiment_dir.name} {setting.variant} vs gt, "
        f"mode={setting.mode}, selection={setting.selection}, paired={setting.pair_by_sample}"
        f"{shared_label}"
    )
    print_progress(
        f"{setting_label}: selected fake={len(selected_fake)}, real={len(selected_real)}, paired={len(selected_pairs)}"
    )

    result: dict[str, Any] = {
        "evaluated_at": datetime.now().isoformat(timespec="seconds"),
        "setting_index": setting_index,
        "setting_name": setting.name,
        "requested_setting": raw_setting,
        "resolved_setting": {
            "domain": domain_name,
            "experiment_name": experiment_dir.name,
            "experiment_dir": format_path(experiment_dir, workspace_root),
            "variant": setting.variant,
            "mode": setting.mode,
            "selection": setting.selection,
            "pair_by_sample": setting.pair_by_sample,
            "seed": setting.seed,
            "sample_size": setting.sample_size,
            "fake_sample_size": setting.fake_sample_size,
            "real_sample_size": setting.real_sample_size,
            "shared_sample_group": setting.shared_sample_group,
            "output_path": format_path(output_path, workspace_root),
        },
        "available_counts": {
            **stats,
            "fake_images": len(fake_available),
            "real_images": len(real_available),
            "paired_images": len(paired_available),
        },
        "selected_counts": {
            "fake_images": len(selected_fake),
            "real_images": len(selected_real),
            "paired_images": len(selected_pairs),
        },
        "fake_images": [selection_to_dict(item, workspace_root) for item in selected_fake],
        "real_images": [selection_to_dict(item, workspace_root) for item in selected_real],
    }

    if selected_pairs:
        result["paired_images"] = [
            paired_selection_to_dict(item, workspace_root)
            for item in selected_pairs
        ]

    if len(selected_fake) < 2 or len(selected_real) < 2:
        result["status"] = "skipped"
        result["reason"] = "FID requires at least 2 images in each set."
        return result, output_path

    fid_value = compute_fid(
        metric,
        [item.path for item in selected_fake],
        [item.path for item in selected_real],
        batch_size=batch_size,
        num_workers=num_workers,
        device=device,
        progress_prefix=f"{setting_label} {domain_name}/{setting.variant}",
    )
    result["status"] = "completed"
    result["fid"] = fid_value
    return result, output_path


def print_legacy_summary(result: dict[str, Any]) -> None:
    print(f"\n[{result['domain']}/{result['experiment_name']}]")
    print(
        "sample_dirs_scanned="
        f"{result['sample_dirs_scanned']}, "
        "sample_dirs_with_gt="
        f"{result['sample_dirs_with_gt']}, "
        "sample_dirs_missing_gt="
        f"{result['sample_dirs_missing_gt']}"
    )
    print(f"{'variant':<20} {'pairs':>8} {'FID':>14} {'status':>12}")
    for variant_name in sorted(result["variants"], key=variant_sort_key):
        variant_result = result["variants"][variant_name]
        fid_value = (
            f"{variant_result['fid']:.6f}"
            if "fid" in variant_result
            else variant_result.get("reason", "-")
        )
        print(
            f"{variant_name:<20} "
            f"{variant_result['num_pairs']:>8} "
            f"{fid_value:>14} "
            f"{variant_result['status']:>12}"
        )


def print_batch_summary(result: dict[str, Any]) -> None:
    resolved = result["resolved_setting"]
    summary = (
        f"[{resolved['domain']}] {resolved['variant']} vs gt, "
        f"mode={resolved['mode']}, selection={resolved['selection']}, "
        f"paired={resolved['pair_by_sample']}, "
        f"fake={result['selected_counts']['fake_images']}, "
        f"real={result['selected_counts']['real_images']}"
    )
    if result.get("status") == "completed":
        summary += f", FID={result['fid']:.6f}"
    else:
        summary += f", status={result['status']}, reason={result.get('reason', '-') }"
    print(summary)
    print(f"saved: {resolved['output_path']}")


def run_legacy_mode(args: argparse.Namespace, device: torch.device) -> None:
    experiment_dirs = discover_experiment_dirs(args)
    metric = FrechetInceptionDistance(normalize=False).to(device)

    for experiment_dir in experiment_dirs:
        output_path = experiment_dir / args.output_filename if args.output_filename else None
        if output_path and output_path.exists() and not args.overwrite:
            raise FileExistsError(
                f"Output file already exists: {output_path}. "
                "Use --overwrite to replace it or set --output-filename '' to disable saving."
            )

        result = evaluate_experiment(
            experiment_dir,
            metric=metric,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            limit=args.limit,
            device=device,
        )
        print_legacy_summary(result)

        if output_path:
            write_json_atomic(output_path, result)
            print(f"saved: {output_path}")


def run_settings_mode(args: argparse.Namespace, device: torch.device) -> None:
    loaded_settings = load_settings_json(args.settings_json)
    total_settings = len(loaded_settings)
    workspace_root = Path.cwd().resolve()
    metric = FrechetInceptionDistance(normalize=False).to(device)
    prepared_settings = prepare_batch_settings(loaded_settings, args)
    shared_sample_plans = build_shared_sample_plans(prepared_settings)
    seen_output_paths: set[Path] = set()
    overall_started_at = perf_counter()

    for context in prepared_settings:
        setting_index = context.setting_index
        setting_started_at = perf_counter()
        result, output_path = evaluate_setting(
            context=context,
            total_settings=total_settings,
            args=args,
            metric=metric,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            device=device,
            workspace_root=workspace_root,
            shared_sample_plans=shared_sample_plans,
        )

        if output_path in seen_output_paths:
            raise ValueError(f"Duplicate batch output path generated: {output_path}")
        seen_output_paths.add(output_path)

        if output_path.exists() and not args.overwrite:
            raise FileExistsError(
                f"Output file already exists: {output_path}. Use --overwrite to replace it."
            )

        write_json_atomic(output_path, result)
        print_batch_summary(result)

        completed_settings = setting_index + 1
        elapsed_setting = perf_counter() - setting_started_at
        elapsed_total = perf_counter() - overall_started_at
        avg_setting_time = elapsed_total / completed_settings
        remaining = max(total_settings - completed_settings, 0) * avg_setting_time
        print_progress(
            f"Completed setting {completed_settings}/{total_settings} in {format_duration(elapsed_setting)}; "
            f"overall elapsed {format_duration(elapsed_total)}, remaining eta {format_duration(remaining)}"
        )


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)

    has_legacy_selection = bool(args.experiment_dir or args.domains or args.exp_name)
    if args.settings_json is None and not has_legacy_selection and DEFAULT_SETTINGS_JSON.is_file():
        args.settings_json = DEFAULT_SETTINGS_JSON

    if args.settings_json is not None and not has_legacy_selection:
        run_settings_mode(args, device)
    else:
        run_legacy_mode(args, device)


if __name__ == "__main__":
    main()
