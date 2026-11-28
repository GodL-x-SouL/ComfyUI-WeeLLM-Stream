import json
import os
import re
import shutil
import time
from pathlib import Path
from urllib.parse import urlencode

import folder_paths
import psutil
import torch
from aiohttp import web
from comfy import model_management
from server import PromptServer

import nodes as comfy_nodes

from . import nodes as weellm_nodes
from .streaming import _RUNTIMES

ROOT = Path(__file__).resolve().parent
WEB_DIR = ROOT / "web"
WORKFLOW_DIR = ROOT / "workflows"
MEDIA_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".mp4", ".webm", ".mov", ".mkv"}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}
MODEL_EXTENSIONS = {".safetensors", ".gguf", ".ckpt", ".pt", ".pth", ".bin"}
OUTPUT_NODE_TYPES = {"SaveImage", "SaveVideo", "PreviewImage", "PreviewVideo"}

MODES = {
    "t2v": {
        "label": "Text to Video",
        "short": "T2V",
        "engine": "h3",
        "workflow": "minimax_h3_text_to_video.json",
        "description": "Joint video and audio generation from a prompt.",
        "inputs": [],
        "default_prefix": "video/WeeLLM_Stream/T2V",
        "defaults": {"width": 864, "height": 480, "length": 124, "steps": 20, "sampler": "res_multistep"},
    },
    "i2v": {
        "label": "Image to Video",
        "short": "I2V",
        "engine": "h3",
        "workflow": "minimax_h3_image_to_video.json",
        "description": "Animate a first frame, optionally landing on a last frame.",
        "inputs": [
            {"key": "first", "label": "First frame", "required": True},
            {"key": "last", "label": "Last frame", "required": False},
        ],
        "default_prefix": "video/WeeLLM_Stream/I2V",
        "defaults": {"width": 864, "height": 480, "length": 124, "steps": 20, "sampler": "res_multistep"},
    },
    "i2v_turbo": {
        "label": "Image to Video · Turbo 6",
        "short": "I2V TURBO",
        "engine": "h3",
        "workflow": "minimax_h3_image_to_video_turbo6.json",
        "description": "Single-reference six-step I2V with the EMA Turbo v4 LoRA.",
        "inputs": [{"key": "first", "label": "Reference frame", "required": True}],
        "default_prefix": "video/WeeLLM_Stream/Turbo6_I2V",
        "defaults": {"width": 864, "height": 480, "length": 73, "steps": 6, "sampler": "res_multistep"},
        "requires": ["MiniMaxH3TurboLoRA", "MiniMaxH3TurboSampler"],
        "requires_loras": ["minimax_h3_turbo_v4_step600_ema.safetensors"],
    },
    "ref2v": {
        "label": "Reference to Video",
        "short": "REF2V",
        "engine": "h3",
        "workflow": "minimax_h3_reference_to_video_ref2va_turbo4.json",
        "description": "Native Ref2VA with one or two references and optional Fusion Turbo.",
        "inputs": [
            {"key": "first", "label": "Reference 01", "required": True},
            {"key": "second", "label": "Reference 02", "required": False},
        ],
        "default_prefix": "video/WeeLLM_Stream/Ref2VA",
        "defaults": {"width": 864, "height": 480, "length": 124, "steps": 20, "sampler": "res_multistep"},
        "requires": ["MiniMaxH3ReferenceToVideo", "ComfySwitchNode"],
    },
    "ref2v_turbo": {
        "label": "Reference to Video · TenStrip",
        "short": "REF2V 4",
        "engine": "h3",
        "workflow": "minimax_h3_reference_to_video_turbo4.json",
        "description": "Four-step TenStrip hybrid checkpoint with one reference.",
        "inputs": [{"key": "first", "label": "Reference frame", "required": True}],
        "default_prefix": "video/WeeLLM_Stream/TenStrip_Ref2VA",
        "defaults": {"width": 864, "height": 480, "length": 141, "steps": 4, "sampler": "lcm"},
        "requires": ["MiniMaxH3ReferenceToVideo", "ComfyMathExpression"],
    },
    "i2i": {
        "label": "Image Edit / Image to Image",
        "short": "H3 IMAGE",
        "engine": "h3_image",
        "workflow": "minimax_h3_image_edit_i2i.json",
        "description": "Edit the first image and compose up to four visual references.",
        "inputs": [
            {"key": "first", "label": "Image to edit", "required": True},
            {"key": "second", "label": "Reference 02", "required": False},
            {"key": "third", "label": "Reference 03", "required": False},
            {"key": "fourth", "label": "Reference 04", "required": False},
        ],
        "default_prefix": "image/WeeLLM_Stream/ImageEdit",
        "defaults": {"width": 0, "height": 0, "steps": 6, "sampler": "euler", "cfg": 1.0},
        "requires": ["MiniMaxH3ImageConditioning"],
    },
}

FUSION_LORAS = {
    4: "minimax_h3_ref2v_turbo_fusion_4step_v1.0_lite_r32_pruned_comfyui.safetensors",
    8: "minimax_h3_ref2v_turbo_fusion_8step_v1.0_lite_r32_pruned_comfyui.safetensors",
}

PRESETS = [
    {
        "id": "cinematic",
        "label": "Cinematic",
        "prompt": "Cinematic live-action shot, deliberate camera movement, realistic materials, soft volumetric light, restrained film grain, detailed reflections. Audio: subtle ambience and a low atmospheric score.",
    },
    {
        "id": "mecha",
        "label": "Mecha / Anime",
        "prompt": "Premium mechanical design, angular armor panels, emissive accents, dynamic anime cinematography, crisp linework, dramatic rim light, intricate greebles. Audio: servo motion, low engine rumble, restrained impact.",
    },
    {
        "id": "product",
        "label": "Product",
        "prompt": "High-end product film, precise studio lighting, slow orbital camera, macro material detail, clean reflections, subtle atmospheric haze. Audio: quiet room tone and a minimal sonic logo.",
    },
]


def _json_error(message, status=400, **extra):
    return web.json_response({"error": message, **extra}, status=status)


def _request_json(request):
    if request.content_length and request.content_length > 1_000_000:
        raise ValueError("Request is too large")
    return request.json()


def _model_files(category):
    files = []
    for name in folder_paths.get_filename_list(category):
        path = folder_paths.get_full_path(category, name)
        if not path or Path(path).suffix.lower() not in MODEL_EXTENSIONS:
            continue
        try:
            size = os.path.getsize(path)
        except OSError:
            continue
        if size:
            files.append({"name": name, "size": size, "available": True})
    return files


def _model_inventory(category, preferred=()):
    files = _model_files(category)
    by_name = {item["name"]: item for item in files}
    for name in preferred:
        if name not in by_name:
            by_name[name] = {"name": name, "size": 0, "available": False, "recommended": True}
        else:
            by_name[name]["recommended"] = True
    return sorted(
        by_name.values(),
        key=lambda item: (not item.get("recommended", False), not item["available"], item["name"].lower()),
    )


def _available_node_types():
    return set(comfy_nodes.NODE_CLASS_MAPPINGS)


def _mode_availability(mode_id, node_types, loras):
    mode = MODES[mode_id]
    missing_nodes = [name for name in mode.get("requires", []) if name not in node_types]
    available_loras = {item["name"] for item in loras}
    missing_loras = [name for name in mode.get("requires_loras", []) if name not in available_loras]
    return not missing_nodes and not missing_loras, missing_nodes, missing_loras


def _media_url(item):
    query = urlencode({
        "filename": item["filename"],
        "subfolder": item["subfolder"],
        "type": item["type"],
    })
    return f"/view?{query}"


def _scan_media(kind, limit=60):
    if kind not in {"input", "output"}:
        raise ValueError("Unknown media library")
    directory = Path(folder_paths.get_directory_by_type(kind))
    if not directory.exists():
        return []
    items = []
    for root, dirs, files in os.walk(directory, followlinks=False):
        dirs[:] = sorted(name for name in dirs if not name.startswith("."))
        for name in files:
            path = Path(root) / name
            if path.suffix.lower() not in MEDIA_EXTENSIONS or path.is_symlink():
                continue
            try:
                stat = path.stat()
            except OSError:
                continue
            if not stat.st_size:
                continue
            subfolder = os.path.relpath(root, directory)
            if subfolder == ".":
                subfolder = ""
            items.append({
                "filename": name,
                "subfolder": subfolder.replace(os.sep, "/"),
                "type": kind,
                "size": stat.st_size,
                "modified": stat.st_mtime,
                "kind": "video" if path.suffix.lower() in {".mp4", ".webm", ".mov", ".mkv"} else "image",
                "url": _media_url({
                    "filename": name,
                    "subfolder": subfolder.replace(os.sep, "/"),
                    "type": kind,
                }),
            })
    items.sort(key=lambda item: item["modified"], reverse=True)
    return items[:limit]


def _schema_for(class_type):
    cls = comfy_nodes.NODE_CLASS_MAPPINGS.get(class_type)
    if cls is None or not hasattr(cls, "INPUT_TYPES"):
        return {}
    return cls.INPUT_TYPES()


def _is_widget_input(spec):
    if not isinstance(spec, (list, tuple)) or not spec:
        return False
    kind = spec[0]
    if isinstance(kind, (list, tuple)):
        return True
    if kind == "BOOLEAN":
        return True
    if kind in {"COMBO", "COMFY_DYNAMICCOMBO_V3"}:
        return True
    if kind not in {"INT", "FLOAT", "STRING"}:
        return False
    options = spec[1] if len(spec) > 1 and isinstance(spec[1], dict) else {}
    widget_keys = {"default", "min", "max", "step", "multiline", "dynamicPrompts", "control_after_generate", "round"}
    return bool(widget_keys.intersection(options))


def _widget_entries(schema):
    entries = []
    for section in ("required", "optional"):
        for name, spec in schema.get(section, {}).items():
            if not _is_widget_input(spec):
                continue
            options = spec[1] if len(spec) > 1 and isinstance(spec[1], dict) else {}
            entries.append((name, bool(options.get("control_after_generate"))))
    return entries


def _ui_workflow_to_prompt(graph):
    link_map = {}
    for link in graph.get("links", []):
        if len(link) >= 5:
            link_map[link[0]] = (link[1], link[2])

    prompt = {}
    for node in graph.get("nodes", []):
        class_type = node.get("type")
        if not class_type or class_type == "MarkdownNote" or node.get("mode") == 4:
            continue
        schema = _schema_for(class_type)
        if not schema:
            raise ValueError(f"Node '{class_type}' is not installed")
        inputs = {}
        values = node.get("widgets_values") or []
        value_index = 0
        for name, has_generate_control in _widget_entries(schema):
            if value_index < len(values):
                inputs[name] = values[value_index]
            value_index += 1 + int(has_generate_control)
        for socket in node.get("inputs", []):
            link_id = socket.get("link")
            if link_id is None:
                continue
            if link_id not in link_map:
                raise ValueError(f"Broken workflow link {link_id} in '{class_type}'")
            origin_id, origin_slot = link_map[link_id]
            inputs[socket["name"]] = [str(origin_id), origin_slot]
        for name in schema.get("required", {}):
            if name in inputs:
                continue
            if any(key.startswith(f"{name}.") for key in inputs):
                continue
            raise ValueError(f"Workflow node '{class_type}' is missing required input '{name}'")
        prompt[str(node["id"])] = {
            "class_type": class_type,
            "inputs": inputs,
            "_meta": {"title": node.get("title", class_type)},
        }
    return prompt


def _prune_prompt(prompt):
    output_ids = [node_id for node_id, node in prompt.items() if node["class_type"] in OUTPUT_NODE_TYPES]
    if not output_ids:
        raise ValueError("Workflow has no output node")
    keep = set()
    stack = list(output_ids)
    while stack:
        node_id = stack.pop()
        if node_id in keep:
            continue
        keep.add(node_id)
        for value in prompt[node_id]["inputs"].values():
            if isinstance(value, list) and len(value) == 2 and isinstance(value[0], str) and isinstance(value[1], int):
                if value[0] in prompt:
                    stack.append(value[0])
    return {node_id: node for node_id, node in prompt.items() if node_id in keep}


def _nodes_of_type(prompt, class_type):
    return [(node_id, node) for node_id, node in prompt.items() if node["class_type"] == class_type]


def _patch_nodes(prompt, class_type, values):
    for _, node in _nodes_of_type(prompt, class_type):
        node["inputs"].update(values)


def _snap_frames(length):
    return max(5, 5 + 17 * max(0, round((int(length) - 5) / 17)))


def _safe_prefix(value):
    value = str(value or "").strip().replace("\\", "/")
    if not value or value.startswith("/") or ".." in value.split("/"):
        raise ValueError("Output prefix must stay inside the ComfyUI output folder")
    if not re.fullmatch(r"[A-Za-z0-9._ /-]+", value):
        raise ValueError("Output prefix contains unsupported characters")
    return value


def _reference_name(reference):
    if not isinstance(reference, dict):
        raise ValueError("Invalid reference image")
    filename = str(reference.get("name") or "").strip().replace("\\", "/")
    subfolder = str(reference.get("subfolder") or "").strip().replace("\\", "/").strip("/")
    if subfolder:
        filename = f"{subfolder}/{filename}"
    parts = filename.split("/")
    if not filename or filename.startswith("/") or any(part in {"", ".", ".."} for part in parts):
        raise ValueError("Invalid reference image path")
    if Path(filename).suffix.lower() not in IMAGE_EXTENSIONS:
        raise ValueError("References must be PNG, JPEG or WebP images")
    input_root = Path(folder_paths.get_input_directory()).resolve()
    path = (input_root / Path(*parts)).resolve()
    if not path.is_relative_to(input_root) or not path.is_file():
        raise ValueError(f"Reference image not found: {filename}")
    return filename


def _model_name(category, value):
    name = str(value or "").strip()
    path = folder_paths.get_full_path(category, name) if name else None
    if not name or not path or not os.path.isfile(path) or not os.path.getsize(path):
        raise ValueError(f"Select an available {category.replace('_', ' ')} model")
    return name


def _lora_name(value, loras):
    name = str(value or "None")
    if name != "None" and name not in loras:
        raise ValueError(f"LoRA not found: {name}")
    return name


def _number(config, key, default, minimum, maximum, cast=float):
    value = config.get(key, default)
    if isinstance(value, bool):
        raise ValueError(f"Invalid {key}")
    try:
        value = cast(value)
    except (TypeError, ValueError):
        raise ValueError(f"Invalid {key}") from None
    if value < minimum or value > maximum:
        raise ValueError(f"{key} must be between {minimum} and {maximum}")
    return value


def _build_prompt(config):
    mode_id = config.get("mode")
    if mode_id not in MODES:
        raise ValueError("Unknown generation mode")
    mode = MODES[mode_id]
    node_types = _available_node_types()
    loras = [item["name"] for item in _model_files("loras")]
    available, missing_nodes, missing_loras = _mode_availability(mode_id, node_types, loras)
    if not available:
        details = missing_nodes + missing_loras
        raise ValueError("This mode is unavailable. Missing: " + ", ".join(details))

    prompt_text = str(config.get("prompt") or "").strip()
    if not prompt_text:
        raise ValueError("Enter a prompt")
    if len(prompt_text) > 12_000:
        raise ValueError("Prompt is too long")

    models = config.get("models") or {}
    dit = _model_name("diffusion_models", models.get("dit"))
    clip = _model_name("text_encoders", models.get("clip"))
    if mode["engine"] == "h3":
        vae = _model_name("vae", models.get("vae"))
        audio_vae = _model_name("vae", models.get("audio_vae"))
        pipeline_type = "WeeLLMMiniMaxH3Pipeline"
        pipeline_values = {
            "dit_name": dit,
            "clip_name": clip,
            "video_vae_name": vae,
            "audio_vae_name": audio_vae,
        }
    else:
        vae = _model_name("vae", models.get("vae"))
        pipeline_type = "WeeLLMMiniMaxH3ImagePipeline"
        pipeline_values = {"dit_name": dit, "clip_name": clip, "image_vae_name": vae}

    weight_dtype = str(config.get("weight_dtype") or "fp16")
    if weight_dtype not in weellm_nodes.WEIGHT_DTYPES:
        raise ValueError("Unsupported weight dtype")
    pipeline_values.update({
        "weight_dtype": weight_dtype,
        "vram_budget_mb": _number(config, "vram_budget_mb", 8192, 0, 262144, int),
        "ram_budget_mb": _number(config, "ram_budget_mb", 7168, 0, 262144, int),
        "prefetch": bool(config.get("prefetch", True)),
        "pin_small_modules": bool(config.get("pin_small_modules", True)),
        "verbose": bool(config.get("verbose", False)),
    })

    fusion = bool(config.get("fusion", False)) and mode_id == "ref2v"
    fusion_steps = int(config.get("fusion_steps", 4))
    if fusion_steps not in FUSION_LORAS:
        raise ValueError("Fusion Turbo must use 4 or 8 steps")
    if fusion and FUSION_LORAS[fusion_steps] not in loras:
        raise ValueError(f"Fusion LoRA not found: {FUSION_LORAS[fusion_steps]}")
    lora = "None" if mode_id in {"i2v_turbo", "ref2v"} else _lora_name(config.get("lora"), loras)
    pipeline_values.update({
        "lora_name": lora,
        "lora_strength": _number(config, "lora_strength", 1.0, -100.0, 100.0),
        "lora_strength_clip": _number(config, "lora_strength_clip", 0.0, -100.0, 100.0),
    })

    references = [_reference_name(item) for item in config.get("references", []) if item]
    slots = mode["inputs"]
    if len(references) > len(slots):
        raise ValueError(f"This mode accepts at most {len(slots)} reference images")
    for index, slot in enumerate(slots):
        if slot["required"] and index >= len(references):
            raise ValueError(f"Add the {slot['label'].lower()} image")

    seed = _number(config, "seed", 42, 0, 18_446_744_073_709_551_615, int)
    width = _number(config, "width", mode["defaults"]["width"], 0 if mode["engine"] == "h3_image" else 32, 8192, int)
    height = _number(config, "height", mode["defaults"]["height"], 0 if mode["engine"] == "h3_image" else 32, 8192, int)
    if mode["engine"] == "h3":
        if width % 32 or height % 32:
            raise ValueError("Video dimensions must be multiples of 32")
        length = _snap_frames(_number(config, "length", mode["defaults"]["length"], 5, 1021, int))
        fps = _number(config, "fps", 24, 1, 60)
    else:
        if (width == 0) != (height == 0):
            raise ValueError("Set both image dimensions to 0 for automatic sizing, or use multiples of 32")
        if width % 32 or height % 32:
            raise ValueError("Image dimensions must be multiples of 32 or 0 for automatic sizing")
        length = 0
        fps = 0

    steps = _number(config, "steps", mode["defaults"]["steps"], 1, 100, int)
    sampler = str(config.get("sampler") or mode["defaults"]["sampler"])
    scheduler = str(config.get("scheduler") or "simple")
    cfg = _number(config, "cfg", mode["defaults"].get("cfg", 1.0), 0.0, 100.0)
    denoise = _number(config, "denoise", 1.0, 0.0, 1.0)
    if mode_id == "i2v_turbo":
        steps, sampler = 6, "res_multistep"
    elif mode_id == "ref2v_turbo":
        steps, sampler = 4, "lcm"
    elif fusion:
        steps, sampler = fusion_steps, "euler"

    prefix = _safe_prefix(config.get("output_prefix") or mode["default_prefix"])
    graph = json.loads((WORKFLOW_DIR / mode["workflow"]).read_text())
    prompt = _ui_workflow_to_prompt(graph)
    _patch_nodes(prompt, pipeline_type, pipeline_values)

    load_images = _nodes_of_type(prompt, "LoadImage")
    for index, (_, node) in enumerate(load_images):
        if index < len(references):
            node["inputs"]["image"] = references[index]

    if mode_id in {"t2v", "i2v", "i2v_turbo"}:
        values = {"prompt": prompt_text, "width": width, "height": height, "length": length}
        if mode_id == "i2v" and len(references) < 2:
            values["last_frame"] = None
        if mode_id == "t2v":
            values["first_frame"] = None
            values["last_frame"] = None
        _patch_nodes(prompt, "MiniMaxH3ImageToVideo", values)
    elif mode_id in {"ref2v", "ref2v_turbo"}:
        _patch_nodes(prompt, "MiniMaxH3ReferenceToVideo", {
            "prompt": prompt_text,
            "width": width,
            "height": height,
            "length": length,
            "ref_image_size": str(config.get("ref_image_size") or "match"),
        })
        for _, node in _nodes_of_type(prompt, "MiniMaxH3ReferenceToVideo"):
            for key in list(node["inputs"]):
                if key.startswith("ref_images.ref_image_") and int(key.rsplit("_", 1)[1]) >= len(references):
                    del node["inputs"][key]
        if mode_id == "ref2v":
            if "141" in prompt:
                prompt["141"]["inputs"]["switch"] = fusion
            if "153" in prompt:
                prompt["153"]["inputs"]["switch"] = fusion and fusion_steps == 8
    else:
        _patch_nodes(prompt, "MiniMaxH3ImageConditioning", {
            "prompt": prompt_text,
            "width": width,
            "height": height,
        })
        for _, node in _nodes_of_type(prompt, "MiniMaxH3ImageConditioning"):
            for key in list(node["inputs"]):
                if key.startswith("images.image_") and int(key.rsplit("_", 1)[1]) >= len(references):
                    del node["inputs"][key]

    _patch_nodes(prompt, "RandomNoise", {"noise_seed": seed})
    _patch_nodes(prompt, "BasicScheduler", {"scheduler": scheduler, "steps": steps, "denoise": denoise})
    _patch_nodes(prompt, "KSamplerSelect", {"sampler_name": sampler})
    _patch_nodes(prompt, "KSampler", {
        "seed": seed,
        "steps": steps,
        "cfg": cfg,
        "sampler_name": sampler,
        "scheduler": scheduler,
        "denoise": denoise,
    })
    _patch_nodes(prompt, "CreateVideo", {"fps": fps})
    _patch_nodes(prompt, "SaveVideo", {"filename_prefix": prefix})
    _patch_nodes(prompt, "SaveImage", {"filename_prefix": prefix})
    _patch_nodes(prompt, "MiniMaxH3SigmaShift", {
        "shift_video": _number(config, "sigma_video", 12.0, 0.01, 100.0),
        "shift_audio": _number(config, "sigma_audio", 3.0, 0.01, 100.0),
    })
    _patch_nodes(prompt, "WeeLLMLoraLoader", {
        "strength_model": _number(config, "lora_strength", 1.0, -100.0, 100.0),
        "strength_clip": _number(config, "lora_strength_clip", 0.0, -100.0, 100.0),
    })

    prompt = _prune_prompt(prompt)
    labels = {node_id: node["class_type"] for node_id, node in prompt.items()}
    return {
        "prompt": prompt,
        "node_labels": labels,
        "mode": mode_id,
        "effective": {"steps": steps, "sampler": sampler, "frames": length, "seed": seed},
        "warnings": ["WeeLLM weight streaming is active on CUDA devices; this server is running on CPU."]
        if not model_management.is_device_cuda(model_management.get_torch_device()) else [],
    }


def _runtime_snapshots():
    snapshots = []
    for runtime in list(_RUNTIMES):
        try:
            with runtime._lock:
                model = runtime.patcher.model
                snapshots.append({
                    "model": type(model).__name__,
                    "device": str(runtime.device) if runtime.device else None,
                    "budget": runtime.budget,
                    "resident_bytes": runtime._resident_bytes,
                    "cpu_heap_bytes": runtime._cpu_heap_bytes,
                    "cpu_file_bytes": runtime._cpu_file_bytes,
                    "units": len(runtime.units),
                    "resident_units": len(runtime._resident),
                    "current_unit": runtime._current_name,
                    "hits": runtime._hits,
                    "misses": runtime._misses,
                    "installed": runtime.installed,
                    "prefetch": runtime.prefetch,
                })
        except (RuntimeError, AttributeError):
            continue
    return snapshots


def _resources():
    process = psutil.Process()
    memory = psutil.virtual_memory()
    swap = psutil.swap_memory()
    device = model_management.get_torch_device()
    gpu = None
    if model_management.is_device_cuda(device):
        index = device.index if device.index is not None else torch.cuda.current_device()
        properties = torch.cuda.get_device_properties(index)
        gpu = {
            "name": properties.name,
            "total": properties.total_memory,
            "allocated": torch.cuda.memory_allocated(index),
            "reserved": torch.cuda.memory_reserved(index),
            "utilization": None,
        }
    runtimes = _runtime_snapshots()
    return {
        "timestamp": time.time(),
        "uptime": time.time() - process.create_time(),
        "cpu": {"percent": psutil.cpu_percent(interval=None), "cores": psutil.cpu_count(logical=True)},
        "ram": {"total": memory.total, "used": memory.total - memory.available, "available": memory.available, "percent": memory.percent},
        "swap": {"total": swap.total, "used": swap.used, "percent": swap.percent},
        "process": {"rss": process.memory_info().rss, "threads": process.num_threads()},
        "gpu": gpu,
        "device": str(device),
        "streaming": runtimes,
        "disk": {"output_total": shutil.disk_usage(folder_paths.get_output_directory()).total,
                 "output_free": shutil.disk_usage(folder_paths.get_output_directory()).free},
    }


routes = PromptServer.instance.routes


@routes.get("/stream")
async def stream_page(request):
    response = web.FileResponse(WEB_DIR / "index.html")
    response.headers["Cache-Control"] = "no-store"
    response.headers["X-Content-Type-Options"] = "nosniff"
    return response


@routes.get("/stream/")
async def stream_page_slash(request):
    return await stream_page(request)


@routes.get("/stream/assets/{path:.*}")
async def stream_asset(request):
    relative = Path(request.match_info["path"])
    if relative.is_absolute() or ".." in relative.parts:
        raise web.HTTPNotFound()
    path = (WEB_DIR / relative).resolve()
    if WEB_DIR.resolve() not in path.parents or not path.is_file():
        raise web.HTTPNotFound()
    response = web.FileResponse(path)
    response.headers["Cache-Control"] = "no-cache"
    response.headers["X-Content-Type-Options"] = "nosniff"
    return response


@routes.get("/weellm/stream/bootstrap")
async def stream_bootstrap(request):
    node_types = _available_node_types()
    models = {
        "diffusion_models": _model_inventory("diffusion_models", [
            weellm_nodes.H3_DIT_PREFERRED,
            weellm_nodes.H3_IMAGE_DIT_PREFERRED,
            "10Eros_Max_8stepTurbo_v1.0_hybrid-int8_HQ.safetensors",
            "minimax_h3_ref2va_pruned_int8_convrot.safetensors",
        ]),
        "text_encoders": _model_inventory("text_encoders", [weellm_nodes.H3_CLIP_PREFERRED]),
        "vae": _model_inventory("vae", [
            weellm_nodes.H3_VIDEO_VAE_PREFERRED,
            weellm_nodes.H3_AUDIO_VAE_PREFERRED,
            weellm_nodes.H3_IMAGE_VAE_PREFERRED,
        ]),
        "loras": _model_inventory("loras", list(FUSION_LORAS.values()) + ["minimax_h3_turbo_v4_step600_ema.safetensors"]),
    }
    loras = [item["name"] for item in models["loras"] if item["available"]]
    modes = []
    for mode_id, mode in MODES.items():
        available, missing_nodes, missing_loras = _mode_availability(mode_id, node_types, loras)
        modes.append({
            "id": mode_id,
            "label": mode["label"],
            "short": mode["short"],
            "engine": mode["engine"],
            "description": mode["description"],
            "inputs": mode["inputs"],
            "defaults": mode["defaults"],
            "defaultPrefix": mode["default_prefix"],
            "available": available,
            "missing": missing_nodes + missing_loras,
        })
    device = model_management.get_torch_device()
    return web.json_response({
        "version": "1.0.0",
        "server": {
            "device": str(device),
            "cuda": model_management.is_device_cuda(device),
            "comfyui_version": getattr(__import__("comfyui_version"), "__version__", "unknown"),
            "python_version": os.sys.version.split()[0],
            "torch_version": torch.__version__,
        },
        "modes": modes,
        "models": models,
        "presets": PRESETS,
        "aspects": [
            {"id": "16:9", "label": "16:9 · Widescreen", "ratio": 16 / 9},
            {"id": "9:16", "label": "9:16 · Portrait", "ratio": 9 / 16},
            {"id": "1:1", "label": "1:1 · Square", "ratio": 1},
            {"id": "4:3", "label": "4:3 · Classic", "ratio": 4 / 3},
            {"id": "3:4", "label": "3:4 · Portrait", "ratio": 3 / 4},
            {"id": "21:9", "label": "21:9 · Ultrawide", "ratio": 21 / 9},
        ],
        "samplers": ["res_multistep", "euler", "euler_ancestral", "dpmpp_2m", "dpmpp_2m_sde", "heun", "lcm"],
        "schedulers": ["simple", "sgm_uniform", "karras", "exponential", "ddim_uniform", "beta", "normal", "linear_quadratic", "kl_optimal"],
        "weight_dtypes": weellm_nodes.WEIGHT_DTYPES,
        "fusion_loras": FUSION_LORAS,
        "inputs": _scan_media("input", 24),
        "outputs": _scan_media("output", 24),
    })


@routes.post("/weellm/stream/prompt")
async def stream_prompt(request):
    try:
        config = await _request_json(request)
        result = _build_prompt(config)
    except (ValueError, json.JSONDecodeError) as exc:
        return _json_error(str(exc))
    return web.json_response(result)


@routes.get("/weellm/stream/resources")
async def stream_resources(request):
    return web.json_response(_resources())


@routes.get("/weellm/stream/library/{kind}")
async def stream_library(request):
    kind = request.match_info["kind"]
    try:
        limit = int(request.query.get("limit", 60))
    except ValueError:
        return _json_error("Invalid limit")
    if kind not in {"input", "output"} or not 1 <= limit <= 200:
        return _json_error("Invalid media library")
    return web.json_response({"items": _scan_media(kind, limit)})


@routes.get("/weellm/stream/health")
async def stream_health(request):
    return web.json_response({"ok": True, "route": "/stream", "time": time.time()})
