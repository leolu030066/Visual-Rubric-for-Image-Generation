from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional, Sequence, Union
from urllib.parse import unquote, urlparse

import torch

DEFAULT_MODEL_ID = "Qwen/Qwen2.5-VL-7B-Instruct"
PathLike = Union[str, Path]

if TYPE_CHECKING:
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

_MODEL_CACHE: dict[tuple[str, str, str, Optional[str], Optional[str], bool], Any] = {}
_PROCESSOR_CACHE: dict[tuple[str, Optional[int], Optional[int], bool], Any] = {}


def _get_qwen_model_cls():
    try:
        from transformers import Qwen2_5_VLForConditionalGeneration
    except Exception as exc:
        raise ImportError(
            "Unable to import transformers.Qwen2_5_VLForConditionalGeneration. "
            "Please install a compatible transformers version."
        ) from exc
    return Qwen2_5_VLForConditionalGeneration


def _get_auto_processor_cls():
    try:
        from transformers import AutoProcessor
    except Exception as exc:
        raise ImportError(
            "Unable to import transformers.AutoProcessor. "
            "Please install a compatible transformers version."
        ) from exc
    return AutoProcessor


def _get_auto_tokenizer_cls():
    try:
        from transformers import AutoTokenizer
    except Exception as exc:
        raise ImportError(
            "Unable to import transformers.AutoTokenizer. "
            "Please install a compatible transformers version."
        ) from exc
    return AutoTokenizer


def _get_auto_image_processor_cls():
    try:
        from transformers import AutoImageProcessor
    except Exception as exc:
        raise ImportError(
            "Unable to import transformers.AutoImageProcessor. "
            "Please install a compatible transformers version."
        ) from exc
    return AutoImageProcessor


def _get_batch_feature_cls():
    try:
        from transformers.feature_extraction_utils import BatchFeature
    except Exception as exc:
        raise ImportError(
            "Unable to import transformers.feature_extraction_utils.BatchFeature. "
            "Please install a compatible transformers version."
        ) from exc
    return BatchFeature


class QwenImageTextProcessor:
    """
    Minimal processor for Qwen-VL image+text / pure-text inference.
    This avoids loading a video processor (and therefore avoids requiring torchvision).
    """

    def __init__(self, image_processor: Any, tokenizer: Any):
        self.image_processor = image_processor
        self.tokenizer = tokenizer
        self.chat_template = getattr(tokenizer, "chat_template", None)
        self.image_token = (
            tokenizer.image_token
            if hasattr(tokenizer, "image_token")
            else "<|image_pad|>"
        )
        image_token_id = getattr(tokenizer, "image_token_id", None)
        if image_token_id is None:
            image_token_id = tokenizer.convert_tokens_to_ids(self.image_token)
        self.image_token_id = image_token_id

    def apply_chat_template(self, conversation: Any, **kwargs: Any) -> str:
        return self.tokenizer.apply_chat_template(conversation, **kwargs)

    def __call__(
        self,
        text: Union[str, list[str], None] = None,
        images: Any = None,
        videos: Any = None,
        **kwargs: Any,
    ) -> Any:
        if videos is not None:
            raise ValueError("Video inputs are not supported in image-only mode.")
        if text is None:
            raise ValueError("text must be provided.")

        return_tensors = kwargs.pop("return_tensors", None)
        return_mm_token_type_ids = kwargs.pop("return_mm_token_type_ids", True)
        padding = kwargs.pop("padding", True)

        text_list = [text] if isinstance(text, str) else list(text)
        image_inputs: dict[str, Any] = {}
        image_grid_thw = None

        if images is not None:
            image_inputs = self.image_processor(images=images, **kwargs)
            image_grid_thw = image_inputs["image_grid_thw"]
            merge_length = self.image_processor.merge_size ** 2
            index = 0
            for i in range(len(text_list)):
                while self.image_token in text_list[i]:
                    num_image_tokens = int(image_grid_thw[index].prod()) // merge_length
                    text_list[i] = text_list[i].replace(
                        self.image_token, "<|placeholder|>" * num_image_tokens, 1
                    )
                    index += 1
                text_list[i] = text_list[i].replace("<|placeholder|>", self.image_token)

        text_inputs = self.tokenizer(
            text_list,
            padding=padding,
            return_tensors=return_tensors,
        )

        if return_mm_token_type_ids:
            input_ids = text_inputs["input_ids"]
            mm_token_type_ids = torch.zeros_like(input_ids)
            mm_token_type_ids[input_ids == self.image_token_id] = 1
            text_inputs["mm_token_type_ids"] = mm_token_type_ids

        batch_feature_cls = _get_batch_feature_cls()
        return batch_feature_cls(
            data={**text_inputs, **image_inputs},
            tensor_type=return_tensors,
        )

    def batch_decode(self, *args: Any, **kwargs: Any) -> list[str]:
        return self.tokenizer.batch_decode(*args, **kwargs)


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


def _resolve_dtype(dtype: Optional[Union[str, torch.dtype]]) -> Union[str, torch.dtype]:
    if isinstance(dtype, torch.dtype):
        return dtype
    if dtype is None:
        return "auto"
    if not isinstance(dtype, str):
        raise ValueError(f"Unsupported torch dtype value: {dtype}")

    mapping: dict[str, Union[str, torch.dtype]] = {
        "auto": "auto",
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


def _resolve_device_map(device_map: Optional[str], device: str) -> Optional[str]:
    if device_map is not None:
        return device_map
    return "auto" if device.startswith("cuda") else None


def _normalize_media_value(path_or_url: PathLike) -> str:
    value = str(path_or_url)
    if "://" in value:
        return value
    return str(Path(value))


def _build_messages(
    prompt: str,
    images: Optional[Sequence[PathLike]] = None,
) -> list[dict[str, Any]]:
    if not prompt or not prompt.strip():
        raise ValueError("prompt must be a non-empty string when messages is not provided.")

    content: list[dict[str, str]] = []
    if images:
        for image in images:
            content.append({"type": "image", "image": _normalize_media_value(image)})
    content.append({"type": "text", "text": prompt})

    return [{"role": "user", "content": content}]


def _to_local_path_if_file_uri(value: str) -> str:
    parsed = urlparse(value)
    if parsed.scheme != "file":
        return value
    return unquote(parsed.path)


def _extract_image_inputs_from_messages(messages: list[dict[str, Any]]) -> Optional[list[Any]]:
    images: list[Any] = []
    for message in messages:
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if not isinstance(part, dict):
                continue
            part_type = part.get("type")
            if part_type == "video":
                raise ValueError("Video inputs are not supported in image-only mode.")
            if part_type != "image":
                continue
            image_value = part.get("image")
            if image_value is None:
                image_value = part.get("url")
            if image_value is None:
                raise ValueError("Image content item must include `image` or `url`.")
            if isinstance(image_value, str):
                image_value = _to_local_path_if_file_uri(image_value)
            images.append(image_value)
    return images or None


def _resolve_input_device(model: Any, fallback_device: str) -> str:
    hf_device_map = getattr(model, "hf_device_map", None)
    if isinstance(hf_device_map, dict):
        for mapped_device in hf_device_map.values():
            if isinstance(mapped_device, str) and mapped_device not in {"cpu", "disk"}:
                return mapped_device

    try:
        param_device = next(model.parameters()).device
        if str(param_device) != "meta":
            return str(param_device)
    except Exception:
        pass

    return fallback_device


def load_qwen_model(
    model_id: str = DEFAULT_MODEL_ID,
    torch_dtype: Optional[Union[str, torch.dtype]] = None,
    device: Optional[str] = None,
    device_map: Optional[str] = None,
    attn_implementation: Optional[str] = None,
    cache_root: Optional[PathLike] = None,
    local_files_only: bool = False,
    hf_token: Optional[str] = None,
    reuse_model: bool = True,
) -> Qwen2_5_VLForConditionalGeneration:
    configure_hf_cache(cache_root=cache_root)
    resolved_device = _resolve_device(device)
    resolved_dtype = _resolve_dtype(torch_dtype)
    resolved_device_map = _resolve_device_map(device_map, resolved_device)
    resolved_token = _resolve_hf_token(hf_token)

    cache_key = (
        model_id,
        str(resolved_dtype),
        resolved_device,
        resolved_device_map,
        attn_implementation,
        local_files_only,
    )
    if reuse_model and cache_key in _MODEL_CACHE:
        return _MODEL_CACHE[cache_key]

    qwen_model_cls = _get_qwen_model_cls()
    kwargs: dict[str, Any] = {
        "torch_dtype": resolved_dtype,
        "local_files_only": local_files_only,
    }
    if resolved_token is not None:
        kwargs["token"] = resolved_token
    if resolved_device_map is not None:
        kwargs["device_map"] = resolved_device_map
    if attn_implementation:
        kwargs["attn_implementation"] = attn_implementation

    try:
        model = qwen_model_cls.from_pretrained(model_id, **kwargs)
    except TypeError as exc:
        if "token" in kwargs and "token" in str(exc):
            kwargs["use_auth_token"] = kwargs.pop("token")
            model = qwen_model_cls.from_pretrained(model_id, **kwargs)
        else:
            raise
    except Exception as exc:
        message = str(exc).lower()
        if "gated repo" in message or "cannot access gated repo" in message:
            raise RuntimeError(
                f"Access denied for gated model '{model_id}'. "
                "Please request/accept access on Hugging Face and authenticate with HF_TOKEN or huggingface-cli login."
            ) from exc
        raise

    if resolved_device_map is None:
        model = model.to(resolved_device)

    if reuse_model:
        _MODEL_CACHE[cache_key] = model
    return model


def load_qwen_processor(
    model_id: str = DEFAULT_MODEL_ID,
    min_pixels: Optional[int] = None,
    max_pixels: Optional[int] = None,
    cache_root: Optional[PathLike] = None,
    local_files_only: bool = False,
    hf_token: Optional[str] = None,
    reuse_processor: bool = True,
) -> Any:
    configure_hf_cache(cache_root=cache_root)
    resolved_token = _resolve_hf_token(hf_token)

    cache_key = (model_id, min_pixels, max_pixels, local_files_only)
    if reuse_processor and cache_key in _PROCESSOR_CACHE:
        return _PROCESSOR_CACHE[cache_key]

    auto_processor_cls = _get_auto_processor_cls()
    kwargs: dict[str, Any] = {
        "local_files_only": local_files_only,
    }
    if resolved_token is not None:
        kwargs["token"] = resolved_token
    if min_pixels is not None:
        kwargs["min_pixels"] = min_pixels
    if max_pixels is not None:
        kwargs["max_pixels"] = max_pixels

    processor: Any
    try:
        processor = auto_processor_cls.from_pretrained(model_id, **kwargs)
    except TypeError as exc:
        if "token" in kwargs and "token" in str(exc):
            kwargs["use_auth_token"] = kwargs.pop("token")
            processor = auto_processor_cls.from_pretrained(model_id, **kwargs)
        else:
            raise
    except ImportError as exc:
        message = str(exc).lower()
        # transformers>=5 can require Qwen2VLVideoProcessor at load time.
        if "qwen2vlvideoprocessor" in message or "torchvision library" in message:
            auto_tokenizer_cls = _get_auto_tokenizer_cls()
            auto_image_processor_cls = _get_auto_image_processor_cls()
            tokenizer_kwargs: dict[str, Any] = {"local_files_only": local_files_only}
            image_processor_kwargs: dict[str, Any] = {"local_files_only": local_files_only}
            if resolved_token is not None:
                tokenizer_kwargs["token"] = resolved_token
                image_processor_kwargs["token"] = resolved_token
            if min_pixels is not None:
                image_processor_kwargs["min_pixels"] = min_pixels
            if max_pixels is not None:
                image_processor_kwargs["max_pixels"] = max_pixels
            tokenizer = auto_tokenizer_cls.from_pretrained(model_id, **tokenizer_kwargs)
            image_processor = auto_image_processor_cls.from_pretrained(
                model_id,
                **image_processor_kwargs,
            )
            processor = QwenImageTextProcessor(
                image_processor=image_processor,
                tokenizer=tokenizer,
            )
        else:
            raise

    if reuse_processor:
        _PROCESSOR_CACHE[cache_key] = processor
    return processor


def generate_qwen_response(
    prompt: Optional[str] = None,
    images: Optional[Sequence[PathLike]] = None,
    messages: Optional[list[dict[str, Any]]] = None,
    model: Optional["Qwen2_5_VLForConditionalGeneration"] = None,
    processor: Optional["AutoProcessor"] = None,
    model_id: str = DEFAULT_MODEL_ID,
    max_new_tokens: int = 128,
    output_path: Optional[PathLike] = None,
    torch_dtype: Optional[Union[str, torch.dtype]] = None,
    device: Optional[str] = None,
    device_map: Optional[str] = None,
    attn_implementation: Optional[str] = None,
    min_pixels: Optional[int] = None,
    max_pixels: Optional[int] = None,
    cache_root: Optional[PathLike] = None,
    local_files_only: bool = False,
    hf_token: Optional[str] = None,
    clean_up_tokenization_spaces: bool = False,
) -> list[str]:
    if messages is None:
        if prompt is None:
            raise ValueError("prompt is required when messages is not provided.")
        resolved_messages = _build_messages(prompt=prompt, images=images)
    else:
        resolved_messages = messages

    resolved_device = _resolve_device(device)
    resolved_model = model or load_qwen_model(
        model_id=model_id,
        torch_dtype=torch_dtype,
        device=resolved_device,
        device_map=device_map,
        attn_implementation=attn_implementation,
        cache_root=cache_root,
        local_files_only=local_files_only,
        hf_token=hf_token,
    )
    resolved_processor = processor or load_qwen_processor(
        model_id=model_id,
        min_pixels=min_pixels,
        max_pixels=max_pixels,
        cache_root=cache_root,
        local_files_only=local_files_only,
        hf_token=hf_token,
    )

    text = resolved_processor.apply_chat_template(
        resolved_messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    image_inputs = _extract_image_inputs_from_messages(resolved_messages)
    inputs = resolved_processor(
        text=[text],
        images=image_inputs,
        padding=True,
        return_tensors="pt",
    )

    input_device = _resolve_input_device(resolved_model, resolved_device)
    inputs = inputs.to(input_device)

    generated_ids = resolved_model.generate(**inputs, max_new_tokens=max_new_tokens)
    generated_ids_trimmed = [
        out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    output_text = resolved_processor.batch_decode(
        generated_ids_trimmed,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=clean_up_tokenization_spaces,
    )

    if output_path is not None:
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        output_file.write_text("\n".join(output_text), encoding="utf-8")

    return output_text


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run Qwen2.5-VL inference.")
    parser.add_argument("--prompt", required=True, help="Text prompt.")
    parser.add_argument("--image", action="append", default=None, help="Image path or URL. Repeat for multi-image.")
    parser.add_argument("--output", default=None, help="Optional output text file path.")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID, help="HF model id.")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--device", default=None, help="e.g. cuda, cuda:0, cpu")
    parser.add_argument("--device-map", default=None, help='e.g. "auto"')
    parser.add_argument("--dtype", default=None, help="auto, float16, bfloat16, float32")
    parser.add_argument("--attn-implementation", default=None, help='e.g. "flash_attention_2"')
    parser.add_argument("--min-pixels", type=int, default=None)
    parser.add_argument("--max-pixels", type=int, default=None)
    parser.add_argument("--cache-root", default=None, help="Override Hugging Face cache root.")
    parser.add_argument("--hf-token", default=None, help="HF access token; fallback: HF_TOKEN env.")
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

    outputs = generate_qwen_response(
        prompt=args.prompt,
        images=args.image,
        model_id=args.model_id,
        max_new_tokens=args.max_new_tokens,
        output_path=args.output,
        torch_dtype=args.dtype,
        device=args.device,
        device_map=args.device_map,
        attn_implementation=args.attn_implementation,
        min_pixels=args.min_pixels,
        max_pixels=args.max_pixels,
        cache_root=args.cache_root,
        local_files_only=args.local_files_only,
        hf_token=args.hf_token,
    )

    for idx, output in enumerate(outputs, start=1):
        print(f"Output {idx}: {output}")

    if args.output:
        print(f"Saved output text: {args.output}")


if __name__ == "__main__":
    main()
