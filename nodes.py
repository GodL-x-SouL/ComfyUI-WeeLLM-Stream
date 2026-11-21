"""ComfyUI nodes that run native ComfyUI diffusion models with block streaming.

The model file, quantization format, text encoder and VAE all stay ComfyUI's
own: this pack only replaces the residency policy with a WeeLLM-style
disk/RAM -> VRAM block pipeline (see streaming.py).
"""
from __future__ import annotations

import logging
import os

import torch

import folder_paths
import comfy.model_management
import comfy.model_patcher
import comfy.sd
import comfy.utils

from .streaming import (
    StreamRuntime,
    WeeLLMStreamPatcher,
    bind_runtime_methods,
)

LOG = logging.getLogger("weellm.stream")

GGUF_LOADER_NAMES = ("UnetLoaderGGUF", "UnetLoaderGGUFAdvanced")
WEIGHT_DTYPES = ["default", "fp8_e4m3fn", "fp8_e4m3fn_fast", "fp8_e5m2"]


def _model_options(weight_dtype):
    options = {}
    if weight_dtype == "fp8_e4m3fn":
        options["dtype"] = torch.float8_e4m3fn
    elif weight_dtype == "fp8_e4m3fn_fast":
        options["dtype"] = torch.float8_e4m3fn
        options["fp8_optimizations"] = True
    elif weight_dtype == "fp8_e5m2":
        options["dtype"] = torch.float8_e5m2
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
                "using 90%% of total instead", override_mb, total / 2**20,
            )
            return int(total * 0.9)
        return budget
    if not total:
        return 2 * 2**30
    return int(total * 0.8)


def _ram_budget_bytes(override_mb):
    return max(int(override_mb or 0), 0) * 2**20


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


def _attach_streaming(patcher, vram_budget_mb, ram_budget_mb, prefetch, pin_small,
                      verbose, sd=None):
    if getattr(patcher, "_weellm_config", None) is not None:
        return patcher
    if type(patcher) is not comfy.model_patcher.ModelPatcher:
        raise RuntimeError(
            "WeeLLM stream: expected a plain ModelPatcher. Use the WeeLLM Stream "
            "Patcher node for models loaded by other loader nodes."
        )
    budget = _auto_budget_bytes(patcher.load_device, vram_budget_mb)
    patcher.__class__ = WeeLLMStreamPatcher
    patcher.weellm_stream_setup(
        budget_bytes=budget,
        ram_budget_bytes=_ram_budget_bytes(ram_budget_mb),
        prefetch=prefetch,
        pin_small=pin_small,
        sd=sd,
        verbose=verbose,
    )
    LOG.info("WeeLLM stream: attached to %s, VRAM budget %.0f MB, RAM budget %.0f MB",
             type(patcher.model).__name__, budget / 2**20,
             _ram_budget_bytes(ram_budget_mb) / 2**20)
    return patcher


def _attach_foreign_streaming(patcher, vram_budget_mb, ram_budget_mb, prefetch,
                              pin_small, verbose):
    if getattr(patcher, "_weellm_runtime", None) is not None:
        return patcher
    budget = _auto_budget_bytes(patcher.load_device, vram_budget_mb)
    runtime = StreamRuntime(
        patcher,
        budget_bytes=budget,
        ram_budget_bytes=_ram_budget_bytes(ram_budget_mb),
        prefetch=prefetch,
        pin_small=pin_small,
        sd=None,
        verbose=verbose,
    )
    original_detach = patcher.detach
    bind_runtime_methods(patcher, runtime, original_detach=original_detach)
    patcher._weellm_runtime = runtime
    LOG.info("WeeLLM stream: attached (foreign patcher %s), VRAM budget %.0f MB, "
             "RAM budget %.0f MB", type(patcher).__name__, budget / 2**20,
             _ram_budget_bytes(ram_budget_mb) / 2**20)
    return patcher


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
                    "default": 14336, "min": 0, "max": 262144, "step": 256,
                    "tooltip": "Resident transformer weight budget in MB. 14336 is a "
                               "Colab T4. 0 = auto (80% of total VRAM); values above "
                               "the card fall back to 90% of total VRAM.",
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
                    "tooltip": "Copy the next block to VRAM on a side CUDA stream.",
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
            return (_attach_foreign_streaming(
                model, vram_budget_mb, ram_budget_mb, prefetch, pin_small_modules, verbose,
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
                    "default": 14336, "min": 0, "max": 262144, "step": 256,
                    "tooltip": "Resident transformer weight budget in MB. 14336 is a "
                               "Colab T4. 0 = auto (80% of total VRAM); values above "
                               "the card fall back to 90% of total VRAM.",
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

        if type(patcher) is comfy.model_patcher.ModelPatcher:
            _attach_streaming(
                patcher, vram_budget_mb, ram_budget_mb, prefetch, pin_small_modules,
                verbose,
            )
        else:
            _attach_foreign_streaming(
                patcher, vram_budget_mb, ram_budget_mb, prefetch, pin_small_modules,
                verbose,
            )
        return (patcher,)


NODE_CLASS_MAPPINGS = {
    "WeeLLMStreamLoader": WeeLLMStreamLoader,
    "WeeLLMStreamPatcherNode": WeeLLMStreamPatcherNode,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "WeeLLMStreamLoader": "WeeLLM Stream Model Loader",
    "WeeLLMStreamPatcherNode": "WeeLLM Stream Patcher",
}
