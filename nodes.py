"""ComfyUI nodes that run native ComfyUI diffusion models with block streaming.

The model file, quantization format, text encoder and VAE all stay ComfyUI's
own: this pack only replaces the residency policy with a WeeLLM-style
disk/RAM -> VRAM block pipeline (see streaming.py).

MiniMax-H3 is wired as a whole pipeline: DiT, Qwen3-VL text encoder, video VAE
and audio VAE each stream their own blocks, and a LoRA can be folded into the
same patchers before the first forward.
"""
from __future__ import annotations

import logging
import os

import torch

import folder_paths
import comfy.model_detection
import comfy.model_management
import comfy.model_patcher
import comfy.sd
import comfy.storage
import comfy.utils

from .streaming import (
    StreamRuntime,
    WeeLLMStreamPatcher,
    bind_runtime_methods,
)

LOG = logging.getLogger("weellm.stream")

GGUF_LOADER_NAMES = ("UnetLoaderGGUF", "UnetLoaderGGUFAdvanced")
WEIGHT_DTYPES = ["default", "fp16", "fp8_e4m3fn", "fp8_e4m3fn_fast", "fp8_e5m2"]
H3_DIT_PREFERRED = "minimax_h3_fl2va_pruned_int8_convrot.safetensors"
H3_CLIP_PREFERRED = "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"
H3_VIDEO_VAE_PREFERRED = "minimax_h3_video_vae_int8_convrot.safetensors"
H3_AUDIO_VAE_PREFERRED = "minimax_h3_audio_vae_fp32.safetensors"
H3_VRAM_SPLIT = "85,8,4,3"
H3_RAM_SPLIT = (0.55, 0.35, 0.08, 0.02)
H3_IMAGE_DIT_PREFERRED = "minimax_h3_image_pruned_int8_convrot.safetensors"
# The image model uses the same Qwen3-VL MiniMax TE as the video checkpoints.
H3_IMAGE_CLIP_PREFERRED = H3_CLIP_PREFERRED
H3_IMAGE_VAE_PREFERRED = "minimax_h3_image_vae_fp16.safetensors"
H3_IMAGE_VRAM_SPLIT = "88,8,4"
H3_IMAGE_RAM_SPLIT = (0.60, 0.28, 0.12)


def _model_options(weight_dtype):
    options = {}
    if weight_dtype == "fp16":
        options["dtype"] = torch.float16
    elif weight_dtype == "fp8_e4m3fn":
        options["dtype"] = torch.float8_e4m3fn
    elif weight_dtype == "fp8_e4m3fn_fast":
        options["dtype"] = torch.float8_e4m3fn
        options["fp8_optimizations"] = True
    elif weight_dtype == "fp8_e5m2":
        options["dtype"] = torch.float8_e5m2
    return options


def _h3_model_options(weight_dtype):
    options = _model_options(weight_dtype)
    if weight_dtype != "default":
        return options
    device = comfy.model_management.get_torch_device()
    if not comfy.model_management.is_device_cuda(device):
        return options
    try:
        if not torch.cuda.is_bf16_supported(device):
            options["dtype"] = torch.float16
    except (AttributeError, RuntimeError):
        options["dtype"] = torch.float16
    return options


def _total_vram_bytes(device):
    try:
        total = comfy.model_management.get_total_memory(torch.device(device))
    except Exception:
        total = 0
    if not total:
        try:
            total = torch.cuda.get_device_properties(device).total_memory
        except Exception:
            total = 0
    return total


def _auto_budget_bytes(device, override_mb):
    total = _total_vram_bytes(device)
    if override_mb and override_mb > 0:
        budget = int(override_mb) * 2**20
        if total and budget >= total:
            LOG.warning(
                "WeeLLM stream: vram_budget_mb=%d does not fit in %.0f MB of VRAM; "
                "using 50%% of total instead", override_mb, total / 2**20,
            )
            return int(total * 0.5)
        return budget
    if not total:
        return 2 * 2**30
    # Video transformers need several GB of working memory for activations
    # even when every weight is streamed. Half the card is a safe default;
    # the old 80% left a 16 GB T4 with no room for the H3 working set.
    return int(total * 0.5)


def _ram_budget_bytes(override_mb):
    return max(int(override_mb or 0), 0) * 2**20


def _cap_budget_for_activations(budget, device):
    """Keep the resident-weight budget from crowding out the working set.

    MiniMax-H3's fp32 activations need several GB even when every weight is
    streamed. A 13312 MB budget on a 16 GB T4 leaves only ~1.2 GB free and
    fails on the first 1.9 GB SwiGLU allocation, so cap the weight cache at
    total VRAM minus a 45% / 6 GB reserve.
    """
    total = _total_vram_bytes(device)
    if not total:
        return budget
    reserve = min(int(total * 0.45), 6 * 2**30)
    max_budget = max(2 * 2**30, total - reserve)
    if budget > max_budget:
        LOG.warning(
            "WeeLLM stream: vram_budget_mb=%.0f leaves too little room for "
            "activations on a %.0f MB card; capping the resident weight budget "
            "at %.0f MB",
            budget / 2**20, total / 2**20, max_budget / 2**20,
        )
        return max_budget
    return budget


def _resolve_model_path(unet_name, override):
    override = (override or "").strip()
    name = override or unet_name
    path = folder_paths.get_full_path("diffusion_models", name)
    if path is None and os.path.isabs(name) and os.path.isfile(name):
        path = name
    if path is None:
        raise FileNotFoundError(
            f"WeeLLM stream: no diffusion model '{name}' under models/diffusion_models"
        )
    return path


def _folder_files(folder):
    try:
        return list(folder_paths.get_filename_list(folder))
    except Exception:
        return []


def _preferred_first(files, preferred):
    if preferred in files:
        return [preferred] + [name for name in files if name != preferred]
    return files


def _vram_split(spec, default):
    values = []
    for token in str(spec or "").replace(":", ",").split(","):
        token = token.strip()
        if token:
            try:
                values.append(max(0.0, float(token)))
            except ValueError:
                pass
    if len(values) != len(default) or sum(values) <= 0:
        return list(default)
    total = sum(values)
    return [value / total for value in values]


def _split_bytes(total_bytes, fractions):
    total = max(int(total_bytes), 0)
    parts = [int(total * fraction) for fraction in fractions]
    parts[-1] = max(0, total - sum(parts[:-1]))
    return parts


def _attach_bytes(patcher, budget_bytes, ram_budget_bytes, prefetch, pin_small,
                  verbose, sd=None, label="model"):
    runtime = getattr(patcher, "_weellm_runtime", None)
    if runtime is not None:
        runtime.bind(patcher)
        return patcher
    if getattr(patcher, "_weellm_config", None) is not None:
        return patcher
    if type(patcher) is comfy.model_patcher.ModelPatcher:
        patcher.__class__ = WeeLLMStreamPatcher
        patcher.weellm_stream_setup(
            budget_bytes=budget_bytes,
            ram_budget_bytes=ram_budget_bytes,
            prefetch=prefetch,
            pin_small=pin_small,
            sd=sd,
            verbose=verbose,
        )
    else:
        runtime = StreamRuntime(
            patcher,
            budget_bytes=budget_bytes,
            ram_budget_bytes=ram_budget_bytes,
            prefetch=prefetch,
            pin_small=pin_small,
            sd=sd,
            verbose=verbose,
        )
        bind_runtime_methods(patcher, runtime, original_detach=patcher.detach)
        patcher._weellm_runtime = runtime
    LOG.info(
        "WeeLLM stream: attached %s (%s), VRAM budget %.0f MB, RAM budget %.0f MB",
        label, type(patcher).__name__, budget_bytes / 2**20,
        ram_budget_bytes / 2**20,
    )
    return patcher


def _attach_streaming(patcher, vram_budget_mb, ram_budget_mb, prefetch, pin_small,
                      verbose, sd=None, label="model"):
    budget = _auto_budget_bytes(patcher.load_device, vram_budget_mb)
    return _attach_bytes(
        patcher, budget, _ram_budget_bytes(ram_budget_mb), prefetch, pin_small,
        verbose, sd=sd, label=label,
    )


def _install_now(patcher, device):
    """Slim a fresh component to its source file before the workflow runs.

    Without this the loader would keep every component's first heap copy of
    the weights until its first forward; on a 12 GB Colab host the unet, TE
    and two VAEs cannot all do that at once.
    """
    runtime = getattr(patcher, "_weellm_runtime", None)
    if runtime is None and isinstance(patcher, WeeLLMStreamPatcher):
        runtime = patcher._runtime()
    if runtime is None:
        return
    with patcher.use_ejected():
        runtime.install(device)


def _gguf_loader_node():
    try:
        import nodes as comfy_nodes
    except Exception as exc:
        raise RuntimeError("WeeLLM stream: ComfyUI node registry is unavailable") from exc
    for name in GGUF_LOADER_NAMES:
        loader_class = comfy_nodes.NODE_CLASS_MAPPINGS.get(name)
        if loader_class is not None:
            return loader_class
    raise RuntimeError(
        "This is a .gguf model. ComfyUI has no native GGUF support; install "
        "ComfyUI-GGUF (https://github.com/city96/ComfyUI-GGUF), restart, and retry."
    )


class WeeLLMStreamLoader:
    """Load a diffusion model from models/diffusion_models and stream its blocks."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "unet_name": (folder_paths.get_filename_list("diffusion_models"),),
                "weight_dtype": (WEIGHT_DTYPES, {"advanced": True}),
                "vram_budget_mb": ("INT", {
                    "default": 0, "min": 0, "max": 262144, "step": 256,
                    "tooltip": "Resident transformer weight budget in MB. 0 = auto "
                               "(50% of total VRAM, leaving room for activations); "
                               "values above the card fall back to 50%.",
                }),
                "ram_budget_mb": ("INT", {
                    "default": 7168, "min": 0, "max": 262144, "step": 256,
                    "tooltip": "Host RAM budget for streamed block weights. Blocks "
                               "restored from the model file stay mmap-backed and count "
                               "0; quantized/GGUF blocks stay on the heap and are "
                               "reported if they exceed this. 0 = no limit.",
                }),
                "prefetch": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Warm the next block in the page cache on a worker thread "
                               "while the current block reads from disk. Does not "
                               "touch CUDA outside the sampling thread.",
                }),
                "pin_small_modules": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Keep small embeddings/norms permanently resident.",
                }),
                "verbose": ("BOOLEAN", {"default": False}),
            },
            "optional": {
                "model_path_override": ("STRING", {
                    "default": "",
                    "tooltip": "Optional filename or absolute path inside models/diffusion_models.",
                }),
            },
        }

    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "load"
    CATEGORY = "WeeLLM"

    def load(self, unet_name, weight_dtype, vram_budget_mb, ram_budget_mb, prefetch,
             pin_small_modules, verbose, model_path_override=""):
        name = (model_path_override or "").strip() or unet_name
        if name.lower().endswith(".gguf"):
            loader_class = _gguf_loader_node()
            loader = loader_class()
            function_name = getattr(loader_class, "FUNCTION", "load_unet")
            result = getattr(loader, function_name)(name)
            model = result[0] if isinstance(result, tuple) else result
            return (_attach_streaming(
                model, vram_budget_mb, ram_budget_mb, prefetch, pin_small_modules,
                verbose,
            ),)

        path = _resolve_model_path(unet_name, model_path_override)
        sd, metadata = comfy.utils.load_torch_file(path, return_metadata=True)
        # Keep the mmap-backed tensors so evicted blocks can be restored without
        # growing a heap copy (load_diffusion_model_state_dict consumes sd).
        sd_mmap = dict(sd)
        patcher = comfy.sd.load_diffusion_model_state_dict(
            sd,
            model_options=_model_options(weight_dtype),
            metadata=metadata,
            disable_dynamic=True,
        )
        if patcher is None:
            raise RuntimeError(f"WeeLLM stream: unsupported diffusion model {path}")
        _attach_streaming(
            patcher, vram_budget_mb, ram_budget_mb, prefetch, pin_small_modules,
            verbose, sd=sd_mmap,
        )
        return (patcher,)


class WeeLLMStreamPatcherNode:
    """Apply block streaming to a MODEL produced by any other loader node."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "vram_budget_mb": ("INT", {
                    "default": 0, "min": 0, "max": 262144, "step": 256,
                    "tooltip": "Resident transformer weight budget in MB. 0 = auto "
                               "(50% of total VRAM, leaving room for activations); "
                               "values above the card fall back to 50%.",
                }),
                "ram_budget_mb": ("INT", {
                    "default": 7168, "min": 0, "max": 262144, "step": 256,
                    "tooltip": "Host RAM budget for streamed block weights. Blocks "
                               "restored from the model file stay mmap-backed and count "
                               "0; quantized/GGUF blocks stay on the heap and are "
                               "reported if they exceed this. 0 = no limit.",
                }),
                "prefetch": ("BOOLEAN", {"default": True}),
                "pin_small_modules": ("BOOLEAN", {"default": True}),
                "verbose": ("BOOLEAN", {"default": False}),
            },
        }

    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "apply"
    CATEGORY = "WeeLLM"

    def apply(self, model, vram_budget_mb, ram_budget_mb, prefetch, pin_small_modules,
              verbose):
        patcher = model
        if isinstance(patcher, WeeLLMStreamPatcher) or getattr(
            patcher, "_weellm_runtime", None,
        ) is not None:
            return (patcher,)

        if patcher.is_dynamic():
            if getattr(patcher, "cached_patcher_init", None) is None:
                raise RuntimeError(
                    "WeeLLM stream: this dynamic ModelPatcher cannot be converted. "
                    "Load the model with the WeeLLM Stream Model Loader instead."
                )
            patcher = patcher.clone(disable_dynamic=True)

        _attach_streaming(
            patcher, vram_budget_mb, ram_budget_mb, prefetch, pin_small_modules,
            verbose,
        )
        return (patcher,)


class WeeLLMStreamClipNode:
    """Stream an existing CLIP/text encoder's layers without its own loader."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "clip": ("CLIP",),
                "vram_budget_mb": ("INT", {
                    "default": 4096, "min": 0, "max": 262144, "step": 256,
                    "tooltip": "Resident text-encoder weight budget in MB. 0 = auto.",
                }),
                "ram_budget_mb": ("INT", {
                    "default": 7168, "min": 0, "max": 262144, "step": 256,
                }),
                "prefetch": ("BOOLEAN", {"default": True}),
                "pin_small_modules": ("BOOLEAN", {"default": True}),
                "verbose": ("BOOLEAN", {"default": False}),
            },
        }

    RETURN_TYPES = ("CLIP",)
    RETURN_NAMES = ("clip",)
    FUNCTION = "apply"
    CATEGORY = "WeeLLM"

    def apply(self, clip, vram_budget_mb, ram_budget_mb, prefetch, pin_small_modules,
              verbose):
        patcher = getattr(clip, "patcher", None)
        if patcher is None:
            raise RuntimeError("WeeLLM stream: CLIP has no patcher to stream")
        _attach_streaming(
            patcher, vram_budget_mb, ram_budget_mb, prefetch, pin_small_modules,
            verbose, label="text encoder",
        )
        return (clip,)


class WeeLLMStreamVaeNode:
    """Stream an existing VAE's encoder/decoder blocks without its own loader."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "vae": ("VAE",),
                "vram_budget_mb": ("INT", {
                    "default": 1024, "min": 0, "max": 262144, "step": 256,
                    "tooltip": "Resident VAE weight budget in MB. 0 = auto.",
                }),
                "ram_budget_mb": ("INT", {
                    "default": 7168, "min": 0, "max": 262144, "step": 256,
                }),
                "prefetch": ("BOOLEAN", {"default": True}),
                "pin_small_modules": ("BOOLEAN", {"default": True}),
                "verbose": ("BOOLEAN", {"default": False}),
            },
        }

    RETURN_TYPES = ("VAE",)
    RETURN_NAMES = ("vae",)
    FUNCTION = "apply"
    CATEGORY = "WeeLLM"

    def apply(self, vae, vram_budget_mb, ram_budget_mb, prefetch, pin_small_modules,
              verbose):
        patcher = getattr(vae, "patcher", None)
        if patcher is None:
            raise RuntimeError("WeeLLM stream: VAE has no patcher to stream")
        _attach_streaming(
            patcher, vram_budget_mb, ram_budget_mb, prefetch, pin_small_modules,
            verbose, label="VAE",
        )
        return (vae,)


def _bind_runtime(patcher):
    if patcher is None:
        return
    runtime = getattr(patcher, "_weellm_runtime", None)
    if runtime is None:
        return
    runtime.bind(patcher)
    if runtime.installed:
        runtime.sync_patches()


def _apply_lora(model, clip, lora_name, strength_model, strength_clip):
    if not lora_name or lora_name.lower() == "none":
        return model, clip
    if strength_model == 0 and strength_clip == 0:
        return model, clip
    path = folder_paths.get_full_path_or_raise("loras", lora_name)
    lora, metadata = comfy.utils.load_torch_file(
        path, safe_load=True, return_metadata=True,
    )
    clip_target = clip if (clip is not None and strength_clip != 0) else None
    new_model, new_clip = comfy.sd.load_lora_for_models(
        model, clip_target, lora, strength_model, strength_clip,
        lora_metadata=metadata,
    )
    _bind_runtime(new_model)
    if new_clip is not None:
        _bind_runtime(new_clip.patcher)
    return new_model, new_clip if new_clip is not None else clip


class WeeLLMLoraLoader:
    """Apply a LoRA while preserving the streamed patchers' residency."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "clip": ("CLIP",),
                "lora_name": (["None"] + _folder_files("loras"),),
                "strength_model": ("FLOAT", {
                    "default": 1.0, "min": -100.0, "max": 100.0, "step": 0.01,
                }),
                "strength_clip": ("FLOAT", {
                    "default": 1.0, "min": -100.0, "max": 100.0, "step": 0.01,
                }),
            },
        }

    RETURN_TYPES = ("MODEL", "CLIP")
    RETURN_NAMES = ("model", "clip")
    FUNCTION = "load"
    CATEGORY = "WeeLLM"

    def load(self, model, clip, lora_name, strength_model, strength_clip):
        new_model, new_clip = _apply_lora(
            model, clip, lora_name, strength_model, strength_clip,
        )
        return (new_model, new_clip)


def _load_h3_dit(dit_name, weight_dtype):
    path = folder_paths.get_full_path_or_raise("diffusion_models", dit_name)
    sd, metadata = comfy.utils.load_torch_file(path, return_metadata=True)
    model_options = _h3_model_options(weight_dtype)
    custom_operations = model_options.get("custom_operations")
    if custom_operations is None:
        sd, metadata = comfy.utils.convert_old_quants(sd, "", metadata=metadata)

    prefix = comfy.model_detection.unet_prefix_from_state_dict(sd)
    stripped_sd = comfy.utils.state_dict_prefix_replace(
        sd, {prefix: ""}, filter_keys=True,
    )
    # Some H3 checkpoints (for example the pruned Ref2VA build) have no
    # common prefix. ``unet_prefix_from_state_dict`` still reports "model.",
    # so keep the original state dict when stripping would remove everything.
    if stripped_sd:
        sd = stripped_sd
    if custom_operations is None:
        sd, metadata = comfy.utils.convert_old_quants(sd, "", metadata=metadata)

    model_config = comfy.model_detection.model_config_from_unet(sd, "", metadata=metadata)
    if model_config is None:
        raise RuntimeError(f"WeeLLM stream: unsupported MiniMax-H3 DiT {path}")

    parameters = comfy.utils.calculate_parameters(sd)
    source_dtype = comfy.utils.weight_dtype(sd)
    dtype = model_options.get("dtype")
    load_device = model_options.get("load_device", comfy.model_management.get_torch_device())
    offload_device = model_options.get("offload_device", comfy.model_management.unet_offload_device())
    supported_dtypes = list(model_config.supported_inference_dtypes)
    if model_config.quant_config is not None:
        source_dtype = None
    if dtype is None:
        unet_dtype = comfy.model_management.unet_dtype(
            model_params=parameters,
            supported_dtypes=supported_dtypes,
            weight_dtype=source_dtype,
        )
    else:
        unet_dtype = dtype
    if model_config.quant_config is not None:
        manual_cast_dtype = comfy.model_management.unet_manual_cast(
            None, load_device, supported_dtypes,
        )
    else:
        manual_cast_dtype = comfy.model_management.unet_manual_cast(
            unet_dtype, load_device, supported_dtypes,
        )
    model_config.set_inference_dtype(unet_dtype, manual_cast_dtype, device=load_device)
    if custom_operations is not None:
        model_config.custom_operations = custom_operations
    if model_options.get("fp8_optimizations", False):
        model_config.optimizations["fp8"] = True

    sd_mmap = dict(sd)
    load_sd = dict(sd)
    model = model_config.get_model(load_sd, "", device=torch.device("meta"))
    if model is None:
        raise RuntimeError(f"WeeLLM stream: unsupported MiniMax-H3 DiT {path}")
    for name, module in model.diffusion_model.named_modules():
        factory_kwargs = getattr(module, "factory_kwargs", None)
        if not isinstance(factory_kwargs, dict):
            continue
        factory_kwargs["device"] = offload_device
        prefix = f"{name}." if name else ""
        # Avoid expanding unquantized BF16 weights to the FP32 compute dtype.
        if f"{prefix}comfy_quant" not in load_sd:
            factory_kwargs["dtype"] = None
    model.device = offload_device
    patcher = comfy.model_patcher.ModelPatcher(
        model,
        load_device=load_device,
        offload_device=offload_device,
        fast_disk=comfy.storage.state_dict_fast_disk(sd_mmap),
    )
    model.load_model_weights(load_sd, "", assign=True)
    LOG.info("WeeLLM stream: loaded %s on meta with assign=True", path)
    return patcher, sd_mmap


def _load_h3_clip(clip_name):
    from comfy.text_encoders.minimax import MiniMaxH3ClipModel

    class MetaAssignH3ClipModel(MiniMaxH3ClipModel):
        def load_sd(self, sd):
            for module in self.modules():
                factory_kwargs = getattr(module, "factory_kwargs", None)
                if isinstance(factory_kwargs, dict):
                    factory_kwargs["device"] = torch.device("cpu")
            return self.transformer.load_state_dict(sd, strict=False, assign=True)

    path = folder_paths.get_full_path_or_raise("text_encoders", clip_name)
    sd, metadata = comfy.utils.load_torch_file(
        path, safe_load=True, return_metadata=True,
    )
    sd, metadata = comfy.utils.convert_old_quants(
        sd, model_prefix="", metadata=metadata,
    )
    sd_mmap = dict(sd)
    tokenizer_data = {}
    for key, value in (metadata or {}).items():
        if key.endswith("_tokenizer_json"):
            tokenizer_data[key] = value
    clip = comfy.sd.load_text_encoder_state_dicts(
        [sd],
        embedding_directory=folder_paths.get_folder_paths("embeddings"),
        clip_type=comfy.sd.CLIPType.MINIMAX,
        model_options={
            "initial_device": torch.device("meta"),
            "qwen3vl_32b_class": MetaAssignH3ClipModel,
        },
        disable_dynamic=True,
        tokenizer_data=tokenizer_data,
    )
    return clip, sd_mmap


def _load_streamed_vae(vae_name, dtype, device, vram_budget, ram_budget, prefetch,
                       verbose, label):
    path = folder_paths.get_full_path_or_raise("vae", vae_name)
    sd, metadata = comfy.utils.load_torch_file(path, return_metadata=True)
    sd_mmap = dict(sd)
    vae = comfy.sd.VAE(
        sd=sd, metadata=metadata, device=torch.device("cpu"), dtype=dtype,
    )
    vae.throw_exception_if_invalid()
    vae.device = device
    vae.patcher.load_device = device
    vae.patcher.offload_device = comfy.model_management.vae_offload_device()
    _attach_bytes(
        vae.patcher, vram_budget, ram_budget, prefetch, False, verbose,
        sd=sd_mmap, label=label,
    )
    return vae


class WeeLLMMiniMaxH3Pipeline:
    """MiniMax-H3 DiT + Qwen3-VL TE + video VAE + audio VAE, all streamed."""

    @classmethod
    def INPUT_TYPES(cls):
        dits = _preferred_first(_folder_files("diffusion_models"), H3_DIT_PREFERRED)
        clips = _preferred_first(_folder_files("text_encoders"), H3_CLIP_PREFERRED)
        vaes = _folder_files("vae")
        loras = _folder_files("loras")
        return {
            "required": {
                "dit_name": (dits, {
                    "tooltip": "MiniMax-H3 DiT from models/diffusion_models.",
                }),
                "clip_name": (clips, {
                    "tooltip": "Qwen3-VL-32B MiniMax-H3 text encoder from "
                               "models/text_encoders.",
                }),
                "video_vae_name": (
                    _preferred_first(vaes, H3_VIDEO_VAE_PREFERRED), {
                        "tooltip": "MiniMax-H3 video VAE from models/vae.",
                    },
                ),
                "audio_vae_name": (
                    _preferred_first(vaes, H3_AUDIO_VAE_PREFERRED), {
                        "tooltip": "MiniMax-H3 audio VAE from models/vae.",
                    },
                ),
                "weight_dtype": (WEIGHT_DTYPES, {"advanced": True}),
                "vram_budget_mb": ("INT", {
                    "default": 0, "min": 0, "max": 262144, "step": 256,
                    "tooltip": "Total resident weight budget for all four components "
                               "in MB. 0 = auto (50% of total VRAM); 8192 fits a "
                               "16 GB Colab T4 at 864x480 with 124 frames.",
                }),
                "ram_budget_mb": ("INT", {
                    "default": 7168, "min": 0, "max": 262144, "step": 256,
                    "tooltip": "Host RAM budget for all four components. File-backed "
                               "safetensors blocks count 0; only heap copies do.",
                }),
                "prefetch": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Warm the next block in the page cache on a worker "
                               "thread while the current block reads from disk. "
                               "Does not touch CUDA outside the sampling thread.",
                }),
                "pin_small_modules": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Keep small embeddings/norms of the DiT resident.",
                }),
                "verbose": ("BOOLEAN", {"default": False}),
            },
            "optional": {
                "lora_name": (["None"] + loras, {
                    "tooltip": "Optional H3 LoRA, e.g. the 8-step or 4-step turbo LoRA.",
                }),
                "lora_strength": ("FLOAT", {
                    "default": 1.0, "min": -100.0, "max": 100.0, "step": 0.01,
                }),
                "lora_strength_clip": ("FLOAT", {
                    "default": 0.0, "min": -100.0, "max": 100.0, "step": 0.01,
                    "tooltip": "Most video LoRAs only target the DiT; keep 0 unless "
                               "the LoRA card says it also patches the text encoder.",
                }),
                "budget_split": ("STRING", {
                    "default": H3_VRAM_SPLIT,
                    "advanced": True,
                    "tooltip": "Percent of vram_budget_mb for DiT,TE,video VAE,audio "
                               "VAE. Default 85,8,4,3: the DiT runs every sampling "
                               "step, while the TE and VAEs run once, so most of the "
                               "cache should go to the DiT.",
                }),
            },
        }

    RETURN_TYPES = ("MODEL", "CLIP", "VAE", "VAE")
    RETURN_NAMES = ("model", "clip", "video_vae", "audio_vae")
    FUNCTION = "load"
    CATEGORY = "WeeLLM"

    def load(self, dit_name, clip_name, video_vae_name, audio_vae_name, weight_dtype,
             vram_budget_mb, ram_budget_mb, prefetch, pin_small_modules, verbose,
             lora_name="None", lora_strength=1.0, lora_strength_clip=0.0,
             budget_split=H3_VRAM_SPLIT):
        model, dit_sd = _load_h3_dit(dit_name, weight_dtype)

        device = model.load_device
        vram_budget = _auto_budget_bytes(device, vram_budget_mb)
        vram_budget = _cap_budget_for_activations(vram_budget, device)
        ram_budget = _ram_budget_bytes(ram_budget_mb)
        vram_parts = _split_bytes(vram_budget, _vram_split(budget_split, [0.85, 0.08, 0.04, 0.03]))
        ram_parts = _split_bytes(ram_budget, H3_RAM_SPLIT)

        _attach_bytes(
            model, vram_parts[0], ram_parts[0], prefetch, pin_small_modules,
            verbose, sd=dit_sd, label="MiniMax-H3 DiT",
        )
        _install_now(model, device)

        clip, clip_sd = _load_h3_clip(clip_name)
        _attach_bytes(
            clip.patcher, vram_parts[1], ram_parts[1], prefetch, False, verbose,
            sd=clip_sd, label="H3 text encoder",
        )
        _install_now(clip.patcher, device)

        video_dtype = comfy.model_management.vae_dtype(
            device, [torch.float16, torch.float32],
        )
        video_vae = _load_streamed_vae(
            video_vae_name, video_dtype, device, vram_parts[2], ram_parts[2],
            prefetch, verbose, "H3 video VAE",
        )
        _install_now(video_vae.patcher, device)
        audio_vae = _load_streamed_vae(
            audio_vae_name, torch.float32, device, vram_parts[3], ram_parts[3],
            prefetch, verbose, "H3 audio VAE",
        )
        _install_now(audio_vae.patcher, device)

        model, clip = _apply_lora(
            model, clip, lora_name, lora_strength, lora_strength_clip,
        )
        return (model, clip, video_vae, audio_vae)


class WeeLLMMiniMaxH3ImagePipeline:
    """MiniMax-H3-Image DiT + Qwen3-VL TE + image VAE, all streamed.

    Image-only variant of the video pipeline: the image DiT denoises a single
    latent frame and there is no audio stream or audio VAE. Pair it with the
    native MiniMaxH3ImageConditioning node for edits and multi-reference
    image generation.
    """

    @classmethod
    def INPUT_TYPES(cls):
        dits = _preferred_first(_folder_files("diffusion_models"), H3_IMAGE_DIT_PREFERRED)
        clips = _preferred_first(_folder_files("text_encoders"), H3_IMAGE_CLIP_PREFERRED)
        vaes = _preferred_first(_folder_files("vae"), H3_IMAGE_VAE_PREFERRED)
        loras = _folder_files("loras")
        return {
            "required": {
                "dit_name": (dits, {
                    "tooltip": "MiniMax-H3-Image DiT from models/diffusion_models.",
                }),
                "clip_name": (clips, {
                    "tooltip": "Qwen3-VL-32B MiniMax-H3 text encoder from "
                               "models/text_encoders. Same encoder family as the "
                               "video checkpoints.",
                }),
                "image_vae_name": (
                    vaes, {
                        "tooltip": "MiniMax-H3-Image VAE from models/vae. Encodes "
                                   "the reference pictures and decodes the result.",
                    },
                ),
                "weight_dtype": (WEIGHT_DTYPES, {"advanced": True}),
                "vram_budget_mb": ("INT", {
                    "default": 0, "min": 0, "max": 262144, "step": 256,
                    "tooltip": "Total resident weight budget for all three "
                               "components in MB. 0 = auto (50% of total VRAM); "
                               "8192 fits a 16 GB Colab T4.",
                }),
                "ram_budget_mb": ("INT", {
                    "default": 7168, "min": 0, "max": 262144, "step": 256,
                    "tooltip": "Host RAM budget for all three components. "
                               "File-backed safetensors blocks count 0; only heap "
                               "copies do.",
                }),
                "prefetch": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Warm the next block in the page cache on a worker "
                               "thread while the current block reads from disk. "
                               "Does not touch CUDA outside the sampling thread.",
                }),
                "pin_small_modules": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Keep small embeddings/norms of the DiT resident.",
                }),
                "verbose": ("BOOLEAN", {"default": False}),
            },
            "optional": {
                "lora_name": (["None"] + loras, {
                    "tooltip": "Optional MiniMax-H3-Image LoRA, e.g. an image edit "
                               "or character adapter.",
                }),
                "lora_strength": ("FLOAT", {
                    "default": 1.0, "min": -100.0, "max": 100.0, "step": 0.01,
                }),
                "lora_strength_clip": ("FLOAT", {
                    "default": 0.0, "min": -100.0, "max": 100.0, "step": 0.01,
                    "tooltip": "Image LoRAs only target the DiT; keep 0 unless the "
                               "LoRA card says it also patches the text encoder.",
                }),
                "budget_split": ("STRING", {
                    "default": H3_IMAGE_VRAM_SPLIT,
                    "advanced": True,
                    "tooltip": "Percent of vram_budget_mb for DiT,TE,image VAE. "
                               "Default 88,8,4: the DiT runs every sampling step, "
                               "while the TE and VAE run once, so most of the cache "
                               "should go to the DiT.",
                }),
            },
        }

    RETURN_TYPES = ("MODEL", "CLIP", "VAE")
    RETURN_NAMES = ("model", "clip", "image_vae")
    FUNCTION = "load"
    CATEGORY = "WeeLLM"

    def load(self, dit_name, clip_name, image_vae_name, weight_dtype, vram_budget_mb,
             ram_budget_mb, prefetch, pin_small_modules, verbose,
             lora_name="None", lora_strength=1.0, lora_strength_clip=0.0,
             budget_split=H3_IMAGE_VRAM_SPLIT):
        model, dit_sd = _load_h3_dit(dit_name, weight_dtype)

        device = model.load_device
        vram_budget = _auto_budget_bytes(device, vram_budget_mb)
        vram_budget = _cap_budget_for_activations(vram_budget, device)
        ram_budget = _ram_budget_bytes(ram_budget_mb)
        vram_parts = _split_bytes(
            vram_budget, _vram_split(budget_split, [0.88, 0.08, 0.04]))
        ram_parts = _split_bytes(ram_budget, H3_IMAGE_RAM_SPLIT)

        _attach_bytes(
            model, vram_parts[0], ram_parts[0], prefetch, pin_small_modules,
            verbose, sd=dit_sd, label="MiniMax-H3-Image DiT",
        )
        _install_now(model, device)

        clip, clip_sd = _load_h3_clip(clip_name)
        _attach_bytes(
            clip.patcher, vram_parts[1], ram_parts[1], prefetch, False, verbose,
            sd=clip_sd, label="H3 text encoder",
        )
        _install_now(clip.patcher, device)

        vae_dtype = comfy.model_management.vae_dtype(
            device, [torch.float16, torch.float32],
        )
        image_vae = _load_streamed_vae(
            image_vae_name, vae_dtype, device, vram_parts[2], ram_parts[2],
            prefetch, verbose, "H3 image VAE",
        )
        _install_now(image_vae.patcher, device)

        model, clip = _apply_lora(
            model, clip, lora_name, lora_strength, lora_strength_clip,
        )
        return (model, clip, image_vae)


NODE_CLASS_MAPPINGS = {
    "WeeLLMStreamLoader": WeeLLMStreamLoader,
    "WeeLLMStreamPatcherNode": WeeLLMStreamPatcherNode,
    "WeeLLMStreamClipNode": WeeLLMStreamClipNode,
    "WeeLLMStreamVaeNode": WeeLLMStreamVaeNode,
    "WeeLLMLoraLoader": WeeLLMLoraLoader,
    "WeeLLMMiniMaxH3Pipeline": WeeLLMMiniMaxH3Pipeline,
    "WeeLLMMiniMaxH3ImagePipeline": WeeLLMMiniMaxH3ImagePipeline,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "WeeLLMStreamLoader": "WeeLLM Stream Model Loader",
    "WeeLLMStreamPatcherNode": "WeeLLM Stream Patcher",
    "WeeLLMStreamClipNode": "WeeLLM Stream CLIP",
    "WeeLLMStreamVaeNode": "WeeLLM Stream VAE",
    "WeeLLMLoraLoader": "WeeLLM LoRA Loader",
    "WeeLLMMiniMaxH3Pipeline": "WeeLLM MiniMax H3 Pipeline",
    "WeeLLMMiniMaxH3ImagePipeline": "WeeLLM MiniMax H3 Image Pipeline",
}
