from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional, Union

import torch

DEFAULT_MODEL_ID = "stabilityai/stable-diffusion-3-medium-diffusers"
PathLike = Union[str, Path]

if TYPE_CHECKING:
    from diffusers import DiffusionPipeline

_PIPELINE_CACHE: dict[tuple[str, str, str, bool, Optional[str], bool], Any] = {}


def _get_diffusion_pipeline_cls():
    try:
        from diffusers import DiffusionPipeline
    except Exception as exc:
        raise ImportError(
            "Unable to import diffusers.DiffusionPipeline. "
            "Please ensure compatible versions of diffusers/transformers/huggingface_hub are installed."
        ) from exc
    return DiffusionPipeline


def _is_writable_dir(path: Path) -> bool:
    try:
        path.mkdir(parents=True, exist_ok=True)
        probe = path / ".write_test"
        probe.touch(exist_ok=True)
        probe.unlink(missing_ok=True)
        return True
    except OSError:
        return False


def configure_hf_cache(cache_root: Optional[PathLike] = None) -> Path:
    user = os.environ.get("USER", "user")
    project_cache = Path(__file__).resolve().parent / ".hf-cache"
    nas_cache = Path("/mnt/NAS/home") / user / ".cache" / "huggingface"

    candidates = [Path(cache_root)] if cache_root else [nas_cache, project_cache]
    selected: Optional[Path] = None
    for candidate in candidates:
        if _is_writable_dir(candidate):
            selected = candidate
            break
    if selected is None:
        raise RuntimeError("No writable cache directory available for Hugging Face.")

    hub_cache = selected / "hub"
    xet_cache = selected / "xet"
    assets_cache = selected / "assets"
    transformers_cache = selected / "transformers"
    tmp_dir = selected / "tmp"
    for path in (hub_cache, xet_cache, assets_cache, transformers_cache, tmp_dir):
        path.mkdir(parents=True, exist_ok=True)

    os.environ["HF_HOME"] = str(selected)
    os.environ["HF_HUB_CACHE"] = str(hub_cache)
    os.environ["HUGGINGFACE_HUB_CACHE"] = str(hub_cache)
    os.environ["HF_XET_CACHE"] = str(xet_cache)
    os.environ["HF_ASSETS_CACHE"] = str(assets_cache)
    os.environ["TRANSFORMERS_CACHE"] = str(transformers_cache)
    os.environ["TMPDIR"] = str(tmp_dir)
    return selected


def _resolve_hf_token(hf_token: Optional[str]) -> Optional[str]:
    if hf_token:
        return hf_token
    return os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN")


def _resolve_device(device: Optional[str]) -> str:
    if device:
        return device
    return "cuda" if torch.cuda.is_available() else "cpu"


def _resolve_dtype(dtype: Optional[Union[str, torch.dtype]], device: str) -> torch.dtype:
    if isinstance(dtype, torch.dtype):
        return dtype
    if isinstance(dtype, str):
        mapping = {
            "float16": torch.float16,
            "fp16": torch.float16,
            "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16,
            "float32": torch.float32,
            "fp32": torch.float32,
        }
        key = dtype.lower().strip()
        if key not in mapping:
            raise ValueError(f"Unsupported torch dtype string: {dtype}")
        return mapping[key]
    return torch.float16 if device.startswith("cuda") else torch.float32


def load_sd_pipeline(
    model_id: str = DEFAULT_MODEL_ID,
    torch_dtype: Optional[Union[str, torch.dtype]] = None,
    device: Optional[str] = None,
    use_safetensors: bool = True,
    variant: Optional[str] = None,
    cache_root: Optional[PathLike] = None,
    local_files_only: bool = False,
    hf_token: Optional[str] = None,
    reuse_pipeline: bool = True,
) -> DiffusionPipeline:
    configure_hf_cache(cache_root=cache_root)
    resolved_device = _resolve_device(device)
    resolved_dtype = _resolve_dtype(torch_dtype, resolved_device)
    resolved_variant = variant if variant is not None else ("fp16" if resolved_dtype == torch.float16 else None)
    resolved_token = _resolve_hf_token(hf_token)

    cache_key = (
        model_id,
        str(resolved_dtype),
        resolved_device,
        use_safetensors,
        resolved_variant,
        local_files_only,
    )
    if reuse_pipeline and cache_key in _PIPELINE_CACHE:
        return _PIPELINE_CACHE[cache_key]

    diffusion_pipeline_cls = _get_diffusion_pipeline_cls()
    kwargs: dict[str, Any] = {
        "torch_dtype": resolved_dtype,
        "use_safetensors": use_safetensors,
        "local_files_only": local_files_only,
        "token": resolved_token,
    }
    if resolved_variant:
        kwargs["variant"] = resolved_variant

    try:
        pipe = diffusion_pipeline_cls.from_pretrained(model_id, **kwargs)
    except Exception as exc:
        message = str(exc)
        message_lower = message.lower()
        if "gated repo" in message_lower or "cannot access gated repo" in message_lower:
            raise RuntimeError(
                f"Access denied for gated model '{model_id}'. "
                "Please request/accept access on Hugging Face and authenticate with HF_TOKEN or huggingface-cli login."
            ) from exc
        raise

    pipe = pipe.to(resolved_device)
    if reuse_pipeline:
        _PIPELINE_CACHE[cache_key] = pipe
    return pipe


def generate_sd_image(
    prompt: str,
    pipe: Optional["DiffusionPipeline"] = None,
    model_id: str = DEFAULT_MODEL_ID,
    negative_prompt: Optional[str] = None,
    height: Optional[int] = None,
    width: Optional[int] = None,
    guidance_scale: Optional[float] = None,
    num_inference_steps: Optional[int] = None,
    seed: Optional[int] = None,
    generator_device: str = "cpu",
    output_path: Optional[PathLike] = None,
    torch_dtype: Optional[Union[str, torch.dtype]] = None,
    device: Optional[str] = None,
    use_safetensors: bool = True,
    variant: Optional[str] = None,
    cache_root: Optional[PathLike] = None,
    local_files_only: bool = False,
    hf_token: Optional[str] = None,
) -> "Image.Image":
    pipeline = pipe or load_sd_pipeline(
        model_id=model_id,
        torch_dtype=torch_dtype,
        device=device,
        use_safetensors=use_safetensors,
        variant=variant,
        cache_root=cache_root,
        local_files_only=local_files_only,
        hf_token=hf_token,
    )

    generation_kwargs: dict[str, Any] = {"prompt": prompt}
    if negative_prompt:
        generation_kwargs["negative_prompt"] = negative_prompt
    if height is not None:
        generation_kwargs["height"] = height
    if width is not None:
        generation_kwargs["width"] = width
    if guidance_scale is not None:
        generation_kwargs["guidance_scale"] = guidance_scale
    if num_inference_steps is not None:
        generation_kwargs["num_inference_steps"] = num_inference_steps
    if seed is not None:
        generation_kwargs["generator"] = torch.Generator(generator_device).manual_seed(seed)

    image = pipeline(**generation_kwargs).images[0]

    if output_path is not None:
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        image.save(output_file)
    return image


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate an image with Stable Diffusion.")
    parser.add_argument("--prompt", required=True, help="Text prompt.")
    parser.add_argument("--negative-prompt", default=None, help="Optional negative prompt.")
    parser.add_argument("--output", default="sdxl-output.png", help="Output image path.")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID, help="HF model id.")
    parser.add_argument("--height", type=int, default=None)
    parser.add_argument("--width", type=int, default=None)
    parser.add_argument("--guidance-scale", type=float, default=None)
    parser.add_argument("--num-inference-steps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", default=None, help="e.g. cuda, cuda:0, cpu")
    parser.add_argument("--dtype", default=None, help="float16, bfloat16, float32")
    parser.add_argument("--variant", default=None, help='e.g. "fp16"')
    parser.add_argument("--cache-root", default=None, help="Override Hugging Face cache root.")
    parser.add_argument("--hf-token", default=None, help="HF access token; fallback: HF_TOKEN env.")
    parser.add_argument(
        "--no-safetensors",
        action="store_true",
        help="Disable use_safetensors.",
    )
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Do not access network; only use local model cache.",
    )
    return parser


def main() -> None:
    args = _build_arg_parser().parse_args()
    cache_path = configure_hf_cache(cache_root=args.cache_root)
    print(f"Using Hugging Face cache: {cache_path}")
    generate_sd_image(
        prompt=args.prompt,
        model_id=args.model_id,
        negative_prompt=args.negative_prompt,
        height=args.height,
        width=args.width,
        guidance_scale=args.guidance_scale,
        num_inference_steps=args.num_inference_steps,
        seed=args.seed,
        output_path=args.output,
        torch_dtype=args.dtype,
        device=args.device,
        use_safetensors=not args.no_safetensors,
        variant=args.variant,
        cache_root=args.cache_root,
        local_files_only=args.local_files_only,
        hf_token=args.hf_token,
    )
    print(f"Saved image: {args.output}")


if __name__ == "__main__":
    main()
