#!/usr/bin/env python3

# Quick start:
# 1) Generate split dataset with defaults:
#    python3 split_dataset.py
# 2) Preview only (no file copy):
#    python3 split_dataset.py --dry-run
# 3) Override key args:
#    python3 split_dataset.py --mode random --split-ratio 7 2 1
#
# Note: default output folder name includes dataset-name/mode/ratio/size.

from __future__ import annotations

import argparse
import random
import re
import shutil
from datetime import datetime
from pathlib import Path

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None

# main config
DEFAULT_MODE = "fix"
DEFAULT_SPLIT_RATIO = (2, 2, 6)

# remain config
DEFAULT_INPUT_DATASET_PATH = "./dataset/sampled/DomainNet_fix_cat345_img35_size70978"
DEFAULT_OUTPUT_DATASET_PATH = (
    "./dataset/split/{dataset_name}_{mode}_"
    "ratio{train_ratio}-{val_ratio}-{test_ratio}_size{size}"
)
DEFAULT_DOMAINS = ("Clipart", "Infograph", "Painting", "Quickdraw", "Real", "Sketch")
DEFAULT_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".gif")
DEFAULT_ADD_SIZE_SUFFIX = True
DEFAULT_DRY_RUN = False
DEFAULT_PROGRESS = True
SPLIT_NAMES = ("train", "val", "test")
SIZE_SUFFIX_PATTERN = re.compile(r"_size\d+$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Split a sampled DomainNet-style dataset into train/val/test sets."
        )
    )
    parser.add_argument(
        "--input-dataset-path",
        type=Path,
        default=Path(DEFAULT_INPUT_DATASET_PATH),
        help=(
            "Path to the sampled dataset root (domain/category/image). "
            f"Default: {DEFAULT_INPUT_DATASET_PATH}"
        ),
    )
    parser.add_argument(
        "--output-dataset-path",
        type=Path,
        default=Path(DEFAULT_OUTPUT_DATASET_PATH),
        help=(
            "Path to the output split dataset folder. "
            f"Default: {DEFAULT_OUTPUT_DATASET_PATH}. "
            "Supported placeholders: {dataset_name}, {mode}, {train_ratio}, "
            "{val_ratio}, {test_ratio}, {size}"
        ),
    )
    parser.add_argument(
        "--size-suffix",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_ADD_SIZE_SUFFIX,
        help=(
            "Append '_size{N}' to output folder name when no '{size}' placeholder "
            "is provided. Use --no-size-suffix to disable."
        ),
    )
    parser.add_argument(
        "--mode",
        choices=("fix", "random"),
        default=DEFAULT_MODE,
        help=(
            "Split mode. 'fix' is deterministic, 'random' is stochastic. "
            f"Default: {DEFAULT_MODE}"
        ),
    )
    parser.add_argument(
        "--split-ratio",
        nargs=3,
        type=int,
        default=list(DEFAULT_SPLIT_RATIO),
        metavar=("TRAIN", "VAL", "TEST"),
        help=(
            "Split ratio for train/val/test. "
            f"Default: {DEFAULT_SPLIT_RATIO[0]} {DEFAULT_SPLIT_RATIO[1]} {DEFAULT_SPLIT_RATIO[2]}"
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help=(
            "Random seed for random mode. "
            "If omitted in random mode, a non-deterministic seed is used."
        ),
    )
    parser.add_argument(
        "--domains",
        nargs="+",
        default=list(DEFAULT_DOMAINS),
        help=(
            "Domain folders to include. "
            "Default: Clipart Infograph Painting Quickdraw Real Sketch"
        ),
    )
    parser.add_argument(
        "--extensions",
        nargs="+",
        default=list(DEFAULT_EXTENSIONS),
        help=(
            "Image extensions to include (case-insensitive). "
            "Default: .jpg .jpeg .png .bmp .webp .gif"
        ),
    )
    parser.add_argument(
        "--dry-run",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_DRY_RUN,
        help=(
            "Preview split result without copying files. "
            f"Default: {DEFAULT_DRY_RUN}"
        ),
    )
    parser.add_argument(
        "--progress",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_PROGRESS,
        help=(
            "Show progress while indexing/splitting/copying. "
            f"Default: {DEFAULT_PROGRESS}"
        ),
    )
    return parser.parse_args()


def validate_paths(input_dataset_path: Path, output_dataset_path: Path) -> None:
    if not input_dataset_path.is_dir():
        raise ValueError(
            f"Input dataset path does not exist or is not a directory: {input_dataset_path}"
        )

    input_resolved = input_dataset_path.resolve()
    output_resolved = output_dataset_path.resolve()

    if output_resolved == input_resolved or input_resolved in output_resolved.parents:
        raise ValueError(
            "Output dataset path cannot be the same as, or inside, input dataset path."
        )

    if output_dataset_path.exists():
        if not output_dataset_path.is_dir():
            raise ValueError(
                f"Output path exists and is not a directory: {output_dataset_path}"
            )
        if any(output_dataset_path.iterdir()):
            raise ValueError(
                f"Output directory already exists and is not empty: {output_dataset_path}"
            )


def normalize_extensions(extensions: list[str]) -> set[str]:
    return {
        ext.lower() if ext.startswith(".") else f".{ext.lower()}"
        for ext in extensions
    }


def dedupe_keep_order(items: list[str]) -> list[str]:
    seen = set()
    deduped: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            deduped.append(item)
    return deduped


def progress_iter(
    items,
    *,
    enabled: bool,
    desc: str,
    total: int | None = None,
    unit: str = "item",
):
    if not enabled:
        return items

    if tqdm is not None:
        return tqdm(items, total=total, desc=desc, unit=unit)

    if total is None or total <= 0:
        return items

    step = max(1, total // 20)

    def _fallback():
        for index, item in enumerate(items, start=1):
            if index == 1 or index % step == 0 or index == total:
                print(f"{desc}: {index}/{total}")
            yield item

    return _fallback()


def resolve_output_dataset_path(
    output_dataset_path: Path,
    total_split_images: int,
    add_size_suffix: bool,
    dataset_name: str,
    mode: str,
    train_ratio: int,
    val_ratio: int,
    test_ratio: int,
) -> Path:
    name_template = output_dataset_path.name
    resolved_name = name_template
    replacements = {
        "{dataset_name}": dataset_name,
        "{mode}": mode,
        "{train_ratio}": str(train_ratio),
        "{val_ratio}": str(val_ratio),
        "{test_ratio}": str(test_ratio),
        "{size}": str(total_split_images),
    }
    for placeholder, value in replacements.items():
        resolved_name = resolved_name.replace(placeholder, value)

    if not add_size_suffix:
        return output_dataset_path.with_name(resolved_name)

    if "{size}" in name_template:
        final_name = resolved_name
    elif SIZE_SUFFIX_PATTERN.search(resolved_name):
        final_name = SIZE_SUFFIX_PATTERN.sub(f"_size{total_split_images}", resolved_name)
    else:
        final_name = f"{resolved_name}_size{total_split_images}"
    return output_dataset_path.with_name(final_name)


def immediate_subdirs(path: Path) -> list[Path]:
    return sorted([p for p in path.iterdir() if p.is_dir()], key=lambda p: p.name)


def build_domain_category_index(
    input_dataset_path: Path,
    domains: list[str],
    progress_enabled: bool,
) -> dict[str, dict[str, Path]]:
    index: dict[str, dict[str, Path]] = {}

    for domain in progress_iter(
        domains,
        enabled=progress_enabled,
        desc="Indexing domains",
        total=len(domains),
        unit="domain",
    ):
        domain_dir = input_dataset_path / domain
        if not domain_dir.is_dir():
            raise ValueError(
                f"Domain folder '{domain}' not found in input dataset path: {input_dataset_path}"
            )

        category_dirs = immediate_subdirs(domain_dir)
        if not category_dirs:
            raise ValueError(f"No categories found in domain: {domain}")

        index[domain] = {category_dir.name: category_dir for category_dir in category_dirs}

    return index


def collect_images_in_category(category_dir: Path, extensions: set[str]) -> list[Path]:
    images = [
        p for p in category_dir.rglob("*") if p.is_file() and p.suffix.lower() in extensions
    ]
    return sorted(images, key=lambda p: p.as_posix())


def split_counts(total: int, train_ratio: int, val_ratio: int, test_ratio: int) -> tuple[int, int, int]:
    ratio_sum = train_ratio + val_ratio + test_ratio
    train_count = (total * train_ratio) // ratio_sum
    val_count = (total * val_ratio) // ratio_sum
    test_count = total - train_count - val_count
    return train_count, val_count, test_count


def split_images(
    image_paths: list[Path],
    mode: str,
    rng: random.Random,
    train_ratio: int,
    val_ratio: int,
    test_ratio: int,
) -> dict[str, list[Path]]:
    ordered_images = list(image_paths)
    if mode == "random":
        rng.shuffle(ordered_images)

    train_count, val_count, _ = split_counts(
        len(ordered_images),
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
    )

    train_images = ordered_images[:train_count]
    val_images = ordered_images[train_count : train_count + val_count]
    test_images = ordered_images[train_count + val_count :]
    return {"train": train_images, "val": val_images, "test": test_images}


def build_split_records(
    input_dataset_path: Path,
    category_index: dict[str, dict[str, Path]],
    mode: str,
    rng: random.Random,
    train_ratio: int,
    val_ratio: int,
    test_ratio: int,
    extensions: set[str],
    progress_enabled: bool,
) -> tuple[
    dict[str, list[tuple[Path, str, str]]],
    dict[str, dict[str, dict[str, int]]],
]:
    split_records: dict[str, list[tuple[Path, str, str]]] = {
        split: [] for split in SPLIT_NAMES
    }
    split_category_counts: dict[str, dict[str, dict[str, int]]] = {
        split: {domain: {} for domain in category_index.keys()} for split in SPLIT_NAMES
    }

    domain_category_pairs = [
        (domain, category)
        for domain in category_index.keys()
        for category in category_index[domain].keys()
    ]

    for domain, category in progress_iter(
        domain_category_pairs,
        enabled=progress_enabled,
        desc="Splitting categories",
        total=len(domain_category_pairs),
        unit="pair",
    ):
        category_dir = category_index[domain][category]
        image_paths = collect_images_in_category(category_dir, extensions)

        split_to_images = split_images(
            image_paths=image_paths,
            mode=mode,
            rng=rng,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
        )

        for split_name in SPLIT_NAMES:
            selected_images = split_to_images[split_name]
            split_category_counts[split_name][domain][category] = len(selected_images)
            split_records[split_name].extend(
                (
                    image_path.relative_to(input_dataset_path),
                    domain,
                    category,
                )
                for image_path in selected_images
            )

    return split_records, split_category_counts


def copy_split_files(
    input_dataset_path: Path,
    output_dataset_path: Path,
    split_records: dict[str, list[tuple[Path, str, str]]],
    progress_enabled: bool,
) -> dict[str, list[tuple[Path, str, str]]]:
    output_records: dict[str, list[tuple[Path, str, str]]] = {
        split: [] for split in SPLIT_NAMES
    }

    flattened_records: list[tuple[str, Path, str, str]] = []
    for split_name in SPLIT_NAMES:
        for rel_path, domain, category in split_records[split_name]:
            flattened_records.append((split_name, rel_path, domain, category))

    for split_name, rel_path, domain, category in progress_iter(
        flattened_records,
        enabled=progress_enabled,
        desc="Copying images",
        total=len(flattened_records),
        unit="image",
    ):
        src = input_dataset_path / rel_path
        output_rel_path = Path(split_name) / rel_path
        dst = output_dataset_path / output_rel_path
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        output_records[split_name].append((output_rel_path, domain, category))

    return output_records


def write_manifest(
    output_dataset_path: Path,
    input_dataset_path: Path,
    generated_at: str,
    generated_date: str,
    mode: str,
    seed: int | None,
    domains: list[str],
    train_ratio: int,
    val_ratio: int,
    test_ratio: int,
    category_index: dict[str, dict[str, Path]],
    split_category_counts: dict[str, dict[str, dict[str, int]]],
    split_records: dict[str, list[tuple[Path, str, str]]],
    output_records: dict[str, list[tuple[Path, str, str]]],
) -> None:
    manifest_path = output_dataset_path / "split_manifest.txt"
    total_images = sum(len(split_records[split_name]) for split_name in SPLIT_NAMES)

    with manifest_path.open("w", encoding="utf-8") as f:
        f.write(f"generated_at={generated_at}\n")
        f.write(f"generated_date={generated_date}\n")
        f.write(f"input_dataset_path={input_dataset_path}\n")
        f.write(f"mode={mode}\n")
        f.write(f"seed={seed}\n")
        f.write(f"domains={','.join(domains)}\n")
        f.write(f"split_ratio={train_ratio}:{val_ratio}:{test_ratio}\n")
        f.write(f"total_images={total_images}\n")
        f.write(f"train_images={len(split_records['train'])}\n")
        f.write(f"val_images={len(split_records['val'])}\n")
        f.write(f"test_images={len(split_records['test'])}\n")

        f.write("per_split_domain_totals:\n")
        for split_name in SPLIT_NAMES:
            for domain in domains:
                domain_total = sum(split_category_counts[split_name][domain].values())
                f.write(f"{split_name}/{domain}={domain_total}\n")

        f.write("per_split_domain_category_counts:\n")
        for split_name in SPLIT_NAMES:
            for domain in domains:
                for category in category_index[domain].keys():
                    count = split_category_counts[split_name][domain][category]
                    f.write(f"{split_name}/{domain}/{category}={count}\n")

        f.write("split_input_files:\n")
        for split_name in SPLIT_NAMES:
            for rel_path, domain, category in split_records[split_name]:
                f.write(
                    f"{split_name}|{rel_path.as_posix()}|domain={domain}|category={category}\n"
                )

        f.write("split_output_files:\n")
        for split_name in SPLIT_NAMES:
            for output_rel_path, domain, category in output_records[split_name]:
                f.write(
                    f"{split_name}|{output_rel_path.as_posix()}|domain={domain}|category={category}\n"
                )


def main() -> None:
    args = parse_args()

    train_ratio, val_ratio, test_ratio = args.split_ratio
    if min(train_ratio, val_ratio, test_ratio) < 0:
        raise ValueError("--split-ratio values must be non-negative integers.")

    ratio_sum = train_ratio + val_ratio + test_ratio
    if ratio_sum <= 0:
        raise ValueError("--split-ratio sum must be greater than 0.")

    input_dataset_path = args.input_dataset_path
    output_dataset_path = args.output_dataset_path
    mode = args.mode
    domains = dedupe_keep_order(args.domains)
    if not domains:
        raise ValueError("At least one domain is required.")

    progress_enabled = args.progress
    extensions = normalize_extensions(args.extensions)

    if progress_enabled and tqdm is None:
        print("tqdm not installed. Using simple text progress.")

    category_index = build_domain_category_index(
        input_dataset_path=input_dataset_path,
        domains=domains,
        progress_enabled=progress_enabled,
    )

    rng = random.Random(args.seed) if args.seed is not None else random.Random()
    split_records, split_category_counts = build_split_records(
        input_dataset_path=input_dataset_path,
        category_index=category_index,
        mode=mode,
        rng=rng,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        extensions=extensions,
        progress_enabled=progress_enabled,
    )

    total_split_images = sum(len(split_records[split_name]) for split_name in SPLIT_NAMES)
    final_output_dataset_path = resolve_output_dataset_path(
        output_dataset_path=output_dataset_path,
        total_split_images=total_split_images,
        add_size_suffix=args.size_suffix,
        dataset_name=input_dataset_path.name,
        mode=mode,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
    )

    validate_paths(input_dataset_path, final_output_dataset_path)

    generated_at = datetime.now().astimezone().isoformat(timespec="seconds")
    generated_date = generated_at.split("T", maxsplit=1)[0]

    print(f"Mode: {mode}")
    print(f"Domains: {', '.join(domains)}")
    print(f"Split ratio (train:val:test): {train_ratio}:{val_ratio}:{test_ratio}")
    print(f"Total images: {total_split_images}")
    print(f"Train images: {len(split_records['train'])}")
    print(f"Val images: {len(split_records['val'])}")
    print(f"Test images: {len(split_records['test'])}")
    print(f"Input dataset path: {input_dataset_path}")
    print(f"Output dataset path: {final_output_dataset_path}")

    if args.dry_run:
        print("Dry run enabled. No files were copied.")
        return

    final_output_dataset_path.mkdir(parents=True, exist_ok=True)
    output_records = copy_split_files(
        input_dataset_path=input_dataset_path,
        output_dataset_path=final_output_dataset_path,
        split_records=split_records,
        progress_enabled=progress_enabled,
    )

    write_manifest(
        output_dataset_path=final_output_dataset_path,
        input_dataset_path=input_dataset_path,
        generated_at=generated_at,
        generated_date=generated_date,
        mode=mode,
        seed=args.seed,
        domains=domains,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        category_index=category_index,
        split_category_counts=split_category_counts,
        split_records=split_records,
        output_records=output_records,
    )

    print("Split completed.")
    print(f"Split dataset saved to: {final_output_dataset_path}")
    print(f"Manifest file: {final_output_dataset_path / 'split_manifest.txt'}")


if __name__ == "__main__":
    main()
