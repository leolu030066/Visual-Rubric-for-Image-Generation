#!/usr/bin/env python3

# Quick start:
# 1) Generate final dataset with defaults:
#    python3 sample_dataset.py
# 2) Preview only (no file copy):
#    python3 sample_dataset.py --dry-run
# 3) Override key args:
#    python3 sample_dataset.py --mode random --num-categories 30 --images-per-category 10
#
# Note: default output folder name includes mode/category/image-per-category/size.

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
DEFAULT_NUM_CATEGORIES = 345
DEFAULT_IMAGES_PER_CATEGORY = 35

# remain config
DEFAULT_RAW_DATASET_PATH = "./dataset/raw/DomainNet"
DEFAULT_OUTPUT_DATASET_PATH = (
    "./dataset/sampled/DomainNet_{mode}_cat{num_categories}_"
    "img{images_per_category}_size{size}"
)
DEFAULT_DOMAINS = ("Clipart", "Infograph", "Painting", "Quickdraw", "Real", "Sketch")
DEFAULT_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".gif")
DEFAULT_ADD_SIZE_SUFFIX = True
DEFAULT_DRY_RUN = False
DEFAULT_PROGRESS = True
# Dry-run behavior:
# - False (default): directly generate the final sampled dataset.
# - True: preview sampling result only; do not copy files.
SIZE_SUFFIX_PATTERN = re.compile(r"_size\d+$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build a sampled DomainNet-style dataset with shared categories across domains."
        )
    )
    parser.add_argument(
        "--raw-dataset-path",
        type=Path,
        default=Path(DEFAULT_RAW_DATASET_PATH),
        help=f"Path to the raw dataset root. Default: {DEFAULT_RAW_DATASET_PATH}",
    )
    parser.add_argument(
        "--output-dataset-path",
        type=Path,
        default=Path(DEFAULT_OUTPUT_DATASET_PATH),
        help=(
            "Path to the output sampled dataset folder. "
            f"Default: {DEFAULT_OUTPUT_DATASET_PATH}. "
            "Supported placeholders: {mode}, {num_categories}, "
            "{images_per_category}, {size}"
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
            "Sampling mode. 'fix' is deterministic, 'random' is stochastic. "
            f"Default: {DEFAULT_MODE}"
        ),
    )
    parser.add_argument(
        "--num-categories",
        type=int,
        default=DEFAULT_NUM_CATEGORIES,
        help=(
            "How many shared categories to sample across selected domains. "
            f"Default: {DEFAULT_NUM_CATEGORIES}"
        ),
    )
    parser.add_argument(
        "--images-per-category",
        type=int,
        default=DEFAULT_IMAGES_PER_CATEGORY,
        help=(
            "How many images to sample per category per domain. "
            f"Default: {DEFAULT_IMAGES_PER_CATEGORY}"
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
            "Preview the sample result without copying files. "
            f"Default: {DEFAULT_DRY_RUN}"
        ),
    )
    parser.add_argument(
        "--progress",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_PROGRESS,
        help=(
            "Show progress while indexing/sampling/copying. "
            f"Default: {DEFAULT_PROGRESS}"
        ),
    )
    return parser.parse_args()


def validate_paths(raw_dataset_path: Path, output_dataset_path: Path) -> None:
    if not raw_dataset_path.is_dir():
        raise ValueError(
            f"Raw dataset path does not exist or is not a directory: {raw_dataset_path}"
        )

    raw_resolved = raw_dataset_path.resolve()
    output_resolved = output_dataset_path.resolve()

    if output_resolved == raw_resolved or raw_resolved in output_resolved.parents:
        raise ValueError(
            "Output dataset path cannot be the same as, or inside, raw dataset path."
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
    total_selected_images: int,
    add_size_suffix: bool,
    mode: str,
    num_categories: int,
    images_per_category: int,
) -> Path:
    name_template = output_dataset_path.name
    resolved_name = name_template
    replacements = {
        "{mode}": mode,
        "{num_categories}": str(num_categories),
        "{images_per_category}": str(images_per_category),
        "{size}": str(total_selected_images),
    }
    for placeholder, value in replacements.items():
        resolved_name = resolved_name.replace(placeholder, value)

    if not add_size_suffix:
        return output_dataset_path.with_name(resolved_name)

    if "{size}" in name_template:
        final_name = resolved_name
    elif SIZE_SUFFIX_PATTERN.search(resolved_name):
        final_name = SIZE_SUFFIX_PATTERN.sub(f"_size{total_selected_images}", resolved_name)
    else:
        final_name = f"{resolved_name}_size{total_selected_images}"
    return output_dataset_path.with_name(final_name)


def immediate_subdirs(path: Path) -> list[Path]:
    return sorted([p for p in path.iterdir() if p.is_dir()], key=lambda p: p.name)


def pick_category_root(domain_dir: Path) -> Path:
    candidates = [domain_dir] + immediate_subdirs(domain_dir)
    best_root: Path | None = None
    best_category_count = -1

    for candidate in candidates:
        category_count = len(immediate_subdirs(candidate))
        if category_count > best_category_count:
            best_category_count = category_count
            best_root = candidate

    if best_root is None or best_category_count <= 0:
        raise ValueError(f"No category folders found under domain: {domain_dir}")

    return best_root


def build_category_index(
    raw_dataset_path: Path,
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
        domain_dir = raw_dataset_path / domain
        if not domain_dir.is_dir():
            raise ValueError(
                f"Domain folder '{domain}' not found in raw dataset path: {raw_dataset_path}"
            )

        category_root = pick_category_root(domain_dir)
        category_dirs = immediate_subdirs(category_root)
        if not category_dirs:
            raise ValueError(f"No categories found in domain: {domain}")

        index[domain] = {category_dir.name: category_dir for category_dir in category_dirs}

    return index


def select_categories(
    category_index: dict[str, dict[str, Path]],
    requested_num_categories: int,
    mode: str,
    rng: random.Random,
) -> tuple[list[str], int]:
    category_sets = [set(categories.keys()) for categories in category_index.values()]
    shared_categories = set.intersection(*category_sets)
    sorted_shared_categories = sorted(shared_categories)
    total_shared_categories = len(sorted_shared_categories)

    if total_shared_categories == 0:
        raise ValueError("No shared categories across selected domains.")

    actual_num_categories = min(requested_num_categories, total_shared_categories)
    if mode == "fix":
        selected_categories = sorted_shared_categories[:actual_num_categories]
    else:
        selected_categories = rng.sample(sorted_shared_categories, k=actual_num_categories)

    return selected_categories, total_shared_categories


def collect_images_in_category(category_dir: Path, extensions: set[str]) -> list[Path]:
    images = [
        p for p in category_dir.rglob("*") if p.is_file() and p.suffix.lower() in extensions
    ]
    return sorted(images, key=lambda p: p.as_posix())


def build_selected_rel_paths(
    raw_dataset_path: Path,
    category_index: dict[str, dict[str, Path]],
    selected_categories: list[str],
    images_per_category: int,
    mode: str,
    rng: random.Random,
    extensions: set[str],
    progress_enabled: bool,
) -> tuple[list[Path], dict[str, dict[str, int]]]:
    selected_rel_paths: list[Path] = []
    category_counts: dict[str, dict[str, int]] = {
        domain: {} for domain in category_index.keys()
    }
    domain_category_pairs = [
        (domain, category)
        for domain in category_index.keys()
        for category in selected_categories
    ]

    for domain, category in progress_iter(
        domain_category_pairs,
        enabled=progress_enabled,
        desc="Sampling categories",
        total=len(domain_category_pairs),
        unit="pair",
    ):
        category_dir = category_index[domain][category]
        image_paths = collect_images_in_category(category_dir, extensions)
        if mode == "fix":
            selected_images = image_paths[:images_per_category]
        else:
            sample_count = min(images_per_category, len(image_paths))
            selected_images = rng.sample(image_paths, k=sample_count)

        category_counts[domain][category] = len(selected_images)
        selected_rel_paths.extend(
            image_path.relative_to(raw_dataset_path) for image_path in selected_images
        )

    return selected_rel_paths, category_counts


def write_manifest(
    output_dataset_path: Path,
    raw_dataset_path: Path,
    generated_at: str,
    generated_date: str,
    mode: str,
    domains: list[str],
    requested_num_categories: int,
    selected_categories: list[str],
    images_per_category: int,
    total_shared_categories: int,
    category_counts: dict[str, dict[str, int]],
    selected_rel_paths: list[Path],
    output_rel_paths: list[Path],
    seed: int | None,
) -> None:
    manifest_path = output_dataset_path / "sample_manifest.txt"
    with manifest_path.open("w", encoding="utf-8") as f:
        f.write(f"generated_at={generated_at}\n")
        f.write(f"generated_date={generated_date}\n")
        f.write(f"raw_dataset_path={raw_dataset_path}\n")
        f.write(f"mode={mode}\n")
        f.write(f"seed={seed}\n")
        f.write(f"domains={','.join(domains)}\n")
        f.write(f"shared_categories={total_shared_categories}\n")
        f.write(f"requested_num_categories={requested_num_categories}\n")
        f.write(f"selected_num_categories={len(selected_categories)}\n")
        f.write(f"images_per_category={images_per_category}\n")
        f.write(f"total_selected_images={len(selected_rel_paths)}\n")
        f.write("selected_categories:\n")
        for category in selected_categories:
            f.write(f"{category}\n")
        f.write("per_domain_category_counts:\n")
        for domain in domains:
            for category in selected_categories:
                count = category_counts[domain][category]
                f.write(f"{domain}/{category}={count}\n")
        f.write("raw_files:\n")
        for rel_path in selected_rel_paths:
            f.write(f"{rel_path.as_posix()}\n")
        f.write("output_files:\n")
        for rel_path in output_rel_paths:
            f.write(f"{rel_path.as_posix()}\n")


def copy_samples(
    raw_dataset_path: Path,
    output_dataset_path: Path,
    selected_rel_paths: list[Path],
    progress_enabled: bool,
) -> list[Path]:
    output_rel_paths: list[Path] = []
    for rel_path in progress_iter(
        selected_rel_paths,
        enabled=progress_enabled,
        desc="Copying images",
        total=len(selected_rel_paths),
        unit="image",
    ):
        src = raw_dataset_path / rel_path
        rel_parts = rel_path.parts
        if len(rel_parts) >= 3 and rel_parts[0].lower() == rel_parts[1].lower():
            output_rel_path = Path(rel_parts[0], *rel_parts[2:])
        else:
            output_rel_path = rel_path

        dst = output_dataset_path / output_rel_path
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        output_rel_paths.append(output_rel_path)

    return output_rel_paths


def main() -> None:
    args = parse_args()

    if args.num_categories <= 0:
        raise ValueError("--num-categories must be a positive integer.")
    if args.images_per_category <= 0:
        raise ValueError("--images-per-category must be a positive integer.")

    raw_dataset_path = args.raw_dataset_path
    output_dataset_path = args.output_dataset_path
    mode = args.mode
    domains = dedupe_keep_order(args.domains)
    if not domains:
        raise ValueError("At least one domain is required.")
    progress_enabled = args.progress

    extensions = normalize_extensions(args.extensions)
    if progress_enabled and tqdm is None:
        print("tqdm not installed. Using simple text progress.")

    category_index = build_category_index(
        raw_dataset_path=raw_dataset_path,
        domains=domains,
        progress_enabled=progress_enabled,
    )

    rng = random.Random(args.seed) if args.seed is not None else random.Random()
    selected_categories, total_shared_categories = select_categories(
        category_index=category_index,
        requested_num_categories=args.num_categories,
        mode=mode,
        rng=rng,
    )
    selected_rel_paths, category_counts = build_selected_rel_paths(
        raw_dataset_path=raw_dataset_path,
        category_index=category_index,
        selected_categories=selected_categories,
        images_per_category=args.images_per_category,
        mode=mode,
        rng=rng,
        extensions=extensions,
        progress_enabled=progress_enabled,
    )
    total_selected_images = len(selected_rel_paths)
    final_output_dataset_path = resolve_output_dataset_path(
        output_dataset_path=output_dataset_path,
        total_selected_images=total_selected_images,
        add_size_suffix=args.size_suffix,
        mode=mode,
        num_categories=args.num_categories,
        images_per_category=args.images_per_category,
    )
    validate_paths(raw_dataset_path, final_output_dataset_path)
    generated_at = datetime.now().astimezone().isoformat(timespec="seconds")
    generated_date = generated_at.split("T", maxsplit=1)[0]

    if args.num_categories > total_shared_categories:
        print(
            f"Requested categories ({args.num_categories}) exceed shared categories "
            f"({total_shared_categories}). Using {len(selected_categories)} categories."
        )

    print(f"Mode: {mode}")
    print(f"Domains: {', '.join(domains)}")
    print(f"Shared categories across domains: {total_shared_categories}")
    print(f"Selected categories: {len(selected_categories)}")
    print(f"Images per category target: {args.images_per_category}")
    print(f"Total selected images: {total_selected_images}")
    print(f"Raw dataset path: {raw_dataset_path}")
    print(f"Output dataset path: {final_output_dataset_path}")

    if args.dry_run:
        print("Dry run enabled. No files were copied.")
        return

    final_output_dataset_path.mkdir(parents=True, exist_ok=True)
    output_rel_paths = copy_samples(
        raw_dataset_path,
        final_output_dataset_path,
        selected_rel_paths,
        progress_enabled=progress_enabled,
    )
    write_manifest(
        output_dataset_path=final_output_dataset_path,
        raw_dataset_path=raw_dataset_path,
        generated_at=generated_at,
        generated_date=generated_date,
        mode=mode,
        domains=domains,
        requested_num_categories=args.num_categories,
        selected_categories=selected_categories,
        images_per_category=args.images_per_category,
        total_shared_categories=total_shared_categories,
        category_counts=category_counts,
        selected_rel_paths=selected_rel_paths,
        output_rel_paths=output_rel_paths,
        seed=args.seed,
    )

    print("Sampling completed.")
    print(f"Sampled dataset saved to: {final_output_dataset_path}")
    print(f"Manifest file: {final_output_dataset_path / 'sample_manifest.txt'}")


if __name__ == "__main__":
    main()
