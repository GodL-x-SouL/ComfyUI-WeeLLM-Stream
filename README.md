# ComfyUI-WeeLLM-Stream

Run ComfyUI-native diffusion models with WeeLLM's layer-by-layer residency:
only the transformer block currently executing lives in VRAM, the next block is
prefetched on a side stream, and old blocks are evicted down to a budget.

The important split of responsibilities:

* **ComfyUI owns the model.** Model detection, architecture classes, quant
  formats (`int8_convrot` / `int8_tensorwise`, `nvfp4`, `mxfp8`, `fp8`, `w4a8`,
  `w6a8`, `bf16`, ...), dtype casting, LoRA patches and kernels are all the
  stock ComfyUI backend. Any format this ComfyUI can load natively loads here
  unchanged.
* **WeeLLM owns residency only.** The pack replaces the resident-weight policy
  with per-block streaming from the original file / CPU RAM into VRAM.

No `weellm` install is required; this is a standalone implementation of the
WeeLLM-Enhanced streaming concept on top of ComfyUI's model management.

## Nodes

### WeeLLM Stream Model Loader

Loads a file from `models/diffusion_models` directly with streaming enabled.

| input | meaning |
| --- | --- |
| `unet_name` | file from `models/diffusion_models` |
| `weight_dtype` | same options as ComfyUI's UNETLoader (`default`, fp8 variants) |
| `vram_budget_mb` | resident transformer budget; default `14336` (Colab T4). `0` = 80% of total VRAM; values above the card fall back to 90% |
| `ram_budget_mb` | host RAM budget for streamed weights; default `7168`. `0` = no limit |
| `prefetch` | copy the next block on a side CUDA stream |
| `pin_small_modules` | keep small embeddings/norms/(de)coders resident |
| `model_path_override` | optional filename/path, also used for `.gguf` |

### WeeLLM Stream Patcher

Takes a `MODEL` from any other loader (stock UNETLoader, GGUF loader, ...) and
applies the same streaming policy. Use it when another node owns loading.

For a dynamic (`ModelPatcherDynamic`) model the node clones it into a plain
`ModelPatcher` first; ComfyUI may reload the file once when it does that. The
dedicated loader node avoids this.

## Formats

Everything ComfyUI itself supports works because weights are still materialized
by ComfyUI's ops:

* safetensors DiTs, including Comfy-Org split files such as
  `z_image_turbo_int8_convrot.safetensors`
* `comfy_quant` quantized tensors (int8 tensorwise/convrot, nvfp4, mxfp8,
  w4a8, w6a8) with whatever kernels/fallbacks the installed ComfyUI exposes
* `fp8` weight dtypes

### GGUF

ComfyUI has no native GGUF support. Install
[ComfyUI-GGUF](https://github.com/city96/ComfyUI-GGUF) into `custom_nodes`,
restart, then pick the `.gguf` file in `WeeLLM Stream Model Loader` (the GGUF
node adds `.gguf` to the diffusion-model list) or load it with the GGUF loader
and pass the `MODEL` through `WeeLLM Stream Patcher`.

## Workflows

`workflows/` has four ready-to-use ComfyUI graphs:

| file | task | diffusion model |
| --- | --- | --- |
| `text_to_image_z_image_turbo.json` | text to image | `z_image_turbo_int8_convrot.safetensors` |
| `image_to_image_z_image_turbo.json` | image to image (denoise 0.6) | `z_image_turbo_int8_convrot.safetensors` |
| `text_to_video_wan22_5b.json` | text to video, 1280x704, 121 frames | `wan2.2_ti2v_5B_fp16.safetensors` |
| `image_to_video_wan22_5b.json` | image to video (start frame) | `wan2.2_ti2v_5B_fp16.safetensors` |

Every graph replaces ComfyUI's `UNETLoader` with **WeeLLM Stream Model Loader**
(VRAM 14336 MB, RAM 7168 MB, prefetch and small-module pinning on). The text
encoder and VAE still load through the stock `CLIPLoader`/`VAELoader`, so any
quant ComfyUI supports works unchanged.

Model files expected in `models/`:

* Z-Image Turbo: `diffusion_models/z_image_turbo_int8_convrot.safetensors`,
  `text_encoders/qwen_3_4b_fp8_mixed.safetensors` (or the fp4 file - update the
  loader), `vae/ae.safetensors`. Graphs use `lumina2` CLIP type,
  `ModelSamplingAuraFlow` shift 3, 8 steps at cfg 1.
* Wan 2.2 TI2V 5B: `diffusion_models/wan2.2_ti2v_5B_fp16.safetensors`,
  `text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors`, `vae/wan2.2_vae.safetensors`.
  Graphs use `wan` CLIP type, `ModelSamplingSD3` shift 8, 20 steps at cfg 5,
  24 fps.

If your filenames differ, change them in the loader nodes; no other rewiring is
needed. For `.gguf`, pick the file in the same loader (requires ComfyUI-GGUF).

## Install

Copy or symlink this folder into `ComfyUI/custom_nodes/` and restart ComfyUI.
There are no pip requirements.

```
ln -s /path/to/WeeLLM-Enhanced/ComfyUI-WeeLLM-Stream \
      /path/to/ComfyUI/custom_nodes/ComfyUI-WeeLLM-Stream
```

## How it works

* Direct children of the diffusion model are split into stream units.
  `ModuleList`/`ModuleDict` containers are expanded so each transformer block is
  its own unit; other modules are units as-is.
* A forward pre-hook materializes the block (`module.to(device)` after applying
  ComfyUI weight patches), and a forward post-hook evicts LRU blocks when the
  budget is exceeded.
* Prefetch runs on a dedicated CUDA stream and the block's forward waits on the
  recorded event.
* Evicted plain tensors are restored from the original safetensors mapping, so
  they stay file-backed instead of duplicating into heap RAM. Quantized blocks
  fall back to a normal CPU copy because their `QuantizedTensor` layout is owned
  by ComfyUI.
* The same restore runs once at install, so plain safetensors blocks drop their
  initial heap copy before the first forward. `ram_budget_mb` caps the bytes
  left as anonymous CPU copies: file-backed blocks count 0, quantized/GGUF
  blocks are counted and logged once when they exceed the budget (they cannot
  be paged out without losing the format's decoded layout).
* ComfyUI's `partially_load` / `partially_unload` are wired into the same
  residency manager, so model unloading from the ComfyUI UI still frees VRAM.
* LoRA and other weight patches are re-baked into resident blocks whenever
  ComfyUI's `patches_uuid` changes (every LoRA node clones the MODEL, and the
  clone shares the same residency manager). Eviction restores the unpatched
  weight before it leaves VRAM.

## Limits

* Single device per model (no multi-GPU split).
* Initial loading still uses ComfyUI's loader; the pack controls residency after
  construction, not the file-parsing step.
* Streaming a model only helps when its block weights exceed the budget. For
  small models the stock loader is faster.
* The RAM budget only pages out blocks that can be rebuilt from the source
  file. Quantized (`comfy_quant`) layouts and GGUF/foreign patchers keep one
  CPU copy per evicted block; the runtime counts them and logs once when they
  exceed `ram_budget_mb` instead of silently overshooting.
* `ON_LOAD` callbacks and forced hooks that ComfyUI's own `load()` would run are
  not re-run by the streaming load; nodes that rely on those callbacks for
  weights (not just attention patches) may need the stock loader.
