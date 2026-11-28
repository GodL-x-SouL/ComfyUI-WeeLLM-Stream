# ComfyUI-WeeLLM-Stream

Run native ComfyUI models with WeeLLM-style layer-by-layer residency. Instead of
keeping every transformer, text-encoder and VAE block in VRAM, the pack moves
blocks in immediately before use, prefetches the next block and evicts old
blocks when the resident budget is exceeded.

**You do not need WeeLLM or WeeLLM-Enhanced installed.** ComfyUI still owns model
detection, architecture classes, quantization, compute kernels and LoRA patches.
This pack only replaces their weight-residency policy.

## MiniMax-H3 pipeline

The recommended node is **WeeLLM MiniMax H3 Pipeline**. It loads and streams all
four required H3 components and returns them as one connected pipeline:

| output | component |
| --- | --- |
| `model` | MiniMax-H3 DiT transformer blocks |
| `clip` | Qwen3-VL-32B H3 text-encoder layers |
| `video_vae` | H3 video VAE encoder/decoder blocks |
| `audio_vae` | H3 audio VAE blocks |

Place these files under your ComfyUI `models/` directory:

| component | default filename | folder |
| --- | --- | --- |
| DiT | `minimax_h3_fl2va_pruned_int8_convrot.safetensors` | `models/diffusion_models/` |
| Text encoder | `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` | `models/text_encoders/` |
| Video VAE | `minimax_h3_video_vae_int8_convrot.safetensors` | `models/vae/` |
| Audio VAE | `minimax_h3_audio_vae_fp32.safetensors` | `models/vae/` |

For the TenStrip Ref2VA workflow, also place
`10Eros_Max_8stepTurbo_v1.0_hybrid-int8_HQ.safetensors` in
`models/diffusion_models/` and select it as the DiT. It is a native MiniMax-H3
INT8-ConvRot checkpoint with Turbo fused; do not add another Turbo LoRA.

For the native Ref2VA workflow, place the official
`minimax_h3_ref2va_pruned_int8_convrot.safetensors` in
`models/diffusion_models/`, plus the two LightX2V Turbo Fusion Lite r32 LoRAs in
`models/loras/`:

* `minimax_h3_ref2v_turbo_fusion_4step_v1.0_lite_r32_pruned_comfyui.safetensors`
* `minimax_h3_ref2v_turbo_fusion_8step_v1.0_lite_r32_pruned_comfyui.safetensors`

The workflow switches between the 4-step and 8-step Fusion LoRAs. Switch its
Fusion boolean off to run the 20-step base model without loading either LoRA;
if the Fusion files are not installed, also set both loader widgets to `None`.
Full 5.22 GB pruned ComfyUI Fusion files are drop-in replacements if you have
enough host RAM. Do not stack the LightX2V, Pika or Larry component LoRAs; the
Fusion files already contain those updates. The workflow's notes contain the
complete download list and folder layout.

The node has separate selectors for the DiT, text encoder, video VAE and audio
VAE. If your filenames differ, select the files in those dropdowns. Optional H3
turbo LoRAs go in `models/loras/` and are selected in the same node.

## MiniMax-H3-Image pipeline

The **WeeLLM MiniMax H3 Image Pipeline** node streams the image sibling of the
video checkpoints. It loads three components instead of four — the image DiT
denoises a single latent frame and has no audio stream, so there is no audio
VAE:

| output | component |
| --- | --- |
| `model` | MiniMax-H3-Image DiT blocks |
| `clip` | Qwen3-VL-32B H3 text-encoder layers (same encoder family as the video checkpoints) |
| `image_vae` | MiniMax-H3-Image VAE, used for the reference pictures and the result |

| component | default filename | folder |
| --- | --- | --- |
| DiT | `minimax_h3_image_pruned_int8_convrot.safetensors` | `models/diffusion_models/` |
| Text encoder | `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` | `models/text_encoders/` |
| Image VAE | `minimax_h3_image_vae_fp16.safetensors` | `models/vae/` |

The image model is image-to-image only: the pack ships no text-to-image
workflow, and the bundled graph is an edit/multi-reference graph. `image_vae`
feeds both the reference encoding and `VAEDecode`. The default `budget_split`
is `88,8,4` for DiT, text encoder and image VAE (host-RAM split
`0.60,0.28,0.12`), and everything else — budgets, prefetch, pinning, LoRA
merging, streaming behaviour — works exactly as in the video pipeline.

Pair the pipeline with the native **MiniMax H3 Image Conditioning** node. Its
image slots map to the prompt tags in order: `image_0` is `<Picture 1>`,
`image_1` is `<Picture 2>`, and so on. `<Picture 1>` is the picture to edit and
the canvas: with width/height 0 the output follows its size after reference
scaling (short edge clamped to 1024-2048, multiples of 32). Additional slots
are identity/prop/scene references that the prompt addresses as `<Picture n>`.
The distilled settings are fixed: `euler` + `simple`, 6 steps, CFG 1.0, no
sigma-shift node (the image checkpoint carries its own PDD sigma grid) and no
negative prompt — put everything in the positive prompt. Typical uses:

* *Edit* — connect only `<Picture 1>` and describe the change: "Replace the
  background of <Picture 1> with a sunny beach; keep the person, pose and
  framing identical."
* *Multi-character scene* — one image per character, prompt each as
  `<Picture n>`; the model composes them into a single image with shared scene
  lighting.
* *Character sheet* — connect only `<Picture 1>`: "Create a character sheet for
  the character in <Picture 1>: three full-body views (front, three-quarter,
  side) plus a face close-up, plain light-gray background, neutral studio
  lighting, identical outfit and proportions in every view."

### Colab defaults

* `vram_budget_mb = 0`: total resident weight budget across all four
  components. `0` uses half of the card, about 7.3 GB on a 16 GB T4. The
  bundled H3 workflows use an explicit `8192`, which leaves roughly 5-6 GB for
  H3's fp32 activations at 864x480 and 124 frames. The older 13312-14336 MB
  settings left almost no activation headroom on a 16 GB T4 and can fail with
  `CUDA out of memory` during the first denoise step.
* `ram_budget_mb = 7168`: total host-RAM accounting for streamed block copies.
* `budget_split = 85,8,4,3`: relative shares for DiT, text encoder, video VAE
  and audio VAE. The values are normalized, so they do not need to total 100.
  The DiT runs on every sampling step, so it gets most of the cache. The text
  encoder and both VAEs run once per prompt and only need enough room for one
  block plus prefetch.
* `prefetch = True`: read the next block ahead of time on a worker thread
  while the current block computes, warming the OS page cache so the main
  thread's VRAM copy hits memory instead of the drive. On a disk-bound T4
  this overlaps most of the next block's read with the current block's
  compute. The worker never touches CUDA or swaps module weights: doing
  either while the main thread samples corrupts tensors on the current
  torch 2.14 + aimdo stack (a conv3d later saw an activation as an
  inference tensor and crashed). Once the kernel page cache passes
  `max(1 GB, 25% of RAM)`, each block's just-consumed source pages are
  released back to the OS, so host RAM stays flat on small hosts; hosts
  with RAM to spare keep the cross-step cache instead.
* `weight_dtype = fp16` in the bundled workflows. The H3 loader also selects
  FP16 automatically for `default` on CUDA devices without native BF16 support,
  including the T4.
* `pin_small_modules = True`: keep small DiT embeddings and norms resident. H3
  text-encoder and VAE small modules are not permanently pinned.

For automatic VRAM sizing, set `vram_budget_mb` to `0`; the pack uses 50% of the
card. A requested budget that cannot fit on the card also falls back to 50% of
total VRAM. The MiniMax-H3 pipeline additionally caps the weight budget at total
VRAM minus a 6 GB activation reserve, so an old 13312 MB Ref2VA workflow is
reduced automatically on a 16 GB T4. If a 16 GB T4 still runs out of memory at
high resolution or frame counts, lower the budget further, for example to
`7168`, and start ComfyUI with
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` to reduce allocator
fragmentation. Set `ram_budget_mb` to `0` to disable host-RAM accounting.

On a 16 GB T4, the native Ref2VA graph is mostly disk-read bound: each sampling
step re-reads the blocks that do not fit in the weight cache. The 8192 MB budget
with the 85% DiT share keeps about 7 GB of the 19.5 GB DiT resident, using the
VRAM that a 65% split left idle. The first measured Ref2VA run peaked at about
6.5 GB of VRAM with the older 65,20,10,5 split and prefetch off; the new split
and prefetch use that headroom without touching the activation reserve.

File-backed safetensors blocks restored from the original mmap count as zero
anonymous RAM. Blocks that cannot be rebuilt from the source file, including
some quantized or foreign-loader layouts, retain a CPU copy and count against
the RAM budget. The runtime reports an over-budget condition rather than hiding
it.

### LoRA and steps

Leave `lora_name = None` for the base model workflow. For a turbo LoRA:

1. Select the LoRA in **WeeLLM MiniMax H3 Pipeline**.
2. Keep `lora_strength = 1.0`.
3. Keep `lora_strength_clip = 0.0` unless the LoRA documentation explicitly
   says it also patches the text encoder.
4. Set **BasicScheduler** to the LoRA's trained step count: 4 or 8 for the
   LightX2V Fusion files, 20 for the base model. The bundled Ref2VA graph wires
   those values through lazy switches.

The built-in LoRA selector uses ComfyUI's ordinary merge loader. Cloned
MODEL/CLIP patchers share the streaming runtime, so LoRA patching does not
silently fall back to a fully resident model. The same merge path is available as
the separate **WeeLLM LoRA Loader** node when a workflow needs to switch between
a base model and multiple LoRA adapters without editing the pipeline.

### Ref2VA Fusion LoRAs

The native Ref2VA workflow uses the
[LightX2V MiniMax-H3 Turbo Fusion](https://huggingface.co/lightx2v/Minimax-H3-Turbo-Fusion)
release. It provides separate 4-step and 8-step Ref2VA LoRAs, including pruned
variants that match this workflow's
`minimax_h3_ref2va_pruned_int8_convrot.safetensors` DiT. Both are trained for
`euler` sampling with video/audio flow shifts 12/3.

| steps | Pruned Lite r32 ComfyUI file | Pruned Full ComfyUI file |
| --- | --- | --- |
| 4 | `minimax_h3_ref2v_turbo_fusion_4step_v1.0_lite_r32_pruned_comfyui.safetensors` (819 MB) | `minimax_h3_ref2v_turbo_fusion_4step_v1.0_pruned_comfyui.safetensors` (5.22 GB) |
| 8 | `minimax_h3_ref2v_turbo_fusion_8step_v1.0_lite_r32_pruned_comfyui.safetensors` (819 MB) | `minimax_h3_ref2v_turbo_fusion_8step_v1.0_pruned_comfyui.safetensors` (5.22 GB) |

The bundled workflow defaults to the pruned Lite r32 files to keep host RAM low.
Download them from the Fusion repo's `pruned/` folder and place them directly in
`models/loras/`. Use the pruned files with the pruned ref2va DiT; if you change
the pipeline to a non-pruned checkpoint, use the regular ComfyUI files from the
repo root instead. Install both files if you want the step switch to work without
editing the graph, because ComfyUI validates both loader widgets. If you only
have one file, set the unused loader's `lora_name` to `None`. The full files are
drop-in replacements: replace the filename in each **WeeLLM LoRA Loader**. Use
strength `1.0` for the model and `0.0` for the CLIP. These are already fused
LoRAs, so do not add the LightX2V, Pika Ref2VA Flex or Larry Turbo v4 component
adapters on top.

The TenStrip Ref2VA graph is intentionally unchanged. Its
`10Eros_Max_8stepTurbo_v1.0_hybrid-int8_HQ.safetensors` checkpoint already has
Turbo fused, so adding a Fusion LoRA would stack two turbo adapters.

For the pruned-base `minimax_h3_turbo_v4_step600_ema.safetensors` checkpoint,
install [ComfyUI-MiniMax-H3-Turbo](https://github.com/Larryvrh/ComfyUI-MiniMax-H3-Turbo)
and place its `MiniMaxH3TurboLoRA` node after this pipeline. Keep this node's
`lora_name = None`. The companion node supplies the pruned-base ADALN curve
injection and fused-INT8 FC2 handling that the ordinary merge path does not.

## Workflows

Six ready-to-use graphs are included:

| workflow | task |
| --- | --- |
| `workflows/minimax_h3_image_edit_i2i.json` | recommended H3-Image edit: four reference slots (`image_0` is the picture to edit), auto-canvas from Picture 1, six-step distilled sampler |
| `workflows/minimax_h3_image_to_video_turbo6.json` | recommended I2V: six-step Turbo v4, resolution selector and automatic aspect-ratio-safe center crop — load your own reference into `LoadImage` |
| `workflows/minimax_h3_reference_to_video_turbo4.json` | recommended TenStrip Ref2VA: hybrid INT8 checkpoint, 0.4 MP / 864x480, four steps, no extra LoRA — load your own reference into `LoadImage` |
| `workflows/minimax_h3_reference_to_video_ref2va_turbo4.json` | native two-reference Ref2VA: official ref2va INT8 checkpoint, lazy 20-step base / 4-step or 8-step LightX2V Fusion LoRA switch, 864x480 / 5 s |
| `workflows/minimax_h3_image_to_video.json` | base first/last-frame-to-video with native audio |
| `workflows/minimax_h3_text_to_video.json` | base text-to-video with native audio |

The H3-Image edit graph defaults to the pruned INT8-ConvRot image DiT, the
nvfp4 AWQ text encoder (the INT8-ConvRot TE build is a drop-in replacement
selected in the pipeline dropdown), FP16, an 8192 MB resident budget, 7168 MB
host RAM, `prefetch = True`, an `88,8,4` split, six steps and seed 42. The
`<Picture 1>` and `<Picture 2>` slots are wired to two `LoadImage` nodes (any
reference pictures of yours); the notes contain the complete edit,
multi-character and character-sheet prompt recipes. There is no text-to-image graph by design —
every path in this pack's image workflow runs through the reference pictures.

The native Ref2VA graph is ComfyUI's reference-to-video template adapted to this
pack. It keeps the official `minimax_h3_ref2va_pruned_int8_convrot.safetensors`
DiT and uses two reference images in its `LoadImage` nodes — supply your own
in ComfyUI's `input/` folder or upload them in the nodes. The lazy **Boolean (Enable Fusion Turbo LoRA)**
switch selects between the base model at 20 steps and the LightX2V Fusion path.
Inside the Fusion path, **Boolean (Use 8-step Fusion LoRA)** selects the 8-step
LoRA when on and the 4-step LoRA when off. Both Fusion paths use `euler`; the
20-step base path uses `res_multistep`. It uses FP16, an 8192 MB resident
budget, 7168 MB host RAM, `prefetch = True`, an `85,8,4,3` split, 864x480,
124 frames (~5.2 s), `simple`, seed 42, and the native 12/3 H3 sigma shift. The
default files are the pruned Lite r32 ComfyUI builds; full 5.22 GB pruned files
can be selected instead. The complete model links and folder layout are in the
workflow notes. The 8192 MB budget is deliberate: at 864x480 and 124 frames the
H3 fp32 working set needs several GB, so a 13312-14336 MB weight budget OOMs on
a 16 GB T4. Within that budget, the DiT gets 85% because it is the only
component that runs on every step.

The Turbo I2V graph requires the companion node described above. Put your
reference image into ComfyUI's `input/` folder, or upload it and select it in
the `LoadImage` node. It uses FP16, an 8192 MB resident budget, 7168 MB host RAM,
`prefetch = True`, an `85,8,4,3` split, `simple`, six steps and seed 42.
`ResolutionSelector` drives
both an `ImageScale` center crop and the H3 canvas, so replacing the portrait with
another aspect ratio no longer stretches the character. The default 0.4 MP 16:9
selection is 864x480; choose another aspect ratio or pixel budget in the selector.

The TenStrip Ref2VA graph loads `10Eros_Max_8stepTurbo_v1.0_hybrid-int8_HQ.safetensors`
directly and deliberately has no LoRA node: the Turbo delta is already fused into
that checkpoint. It uses a `<Picture 1>` reference image of your own
reference, native `MiniMaxH3ReferenceToVideo`, video/audio shifts 12/3, `lcm` with
`simple`, four steps and a three-second duration. Its `ResolutionSelector` is set
to 0.4 MP, 16:9 and `multiple = 32`, which yields 864x480. H3's video VAE compresses
space by 16 and the DiT uses 2x2 spatial patches, so 32-pixel dimensions align both
stages without padding; frame counts likewise follow the `17k + 5` temporal grid.

The I2V graphs use `MiniMaxH3ImageToVideo`; the Ref2VA graph uses
`MiniMaxH3ReferenceToVideo`. All four feed the sampler and then use:

`VAEDecode` + `VAEDecodeAudio` → `CreateVideo` → `SaveVideo`

The H3 sampler produces one joint audio/video latent. `VAEDecode` reads its video
tensor, `VAEDecodeAudio` reads its audio tensor, and `CreateVideo` muxes them at
24 fps.

The two base graphs default to 1344x768, 124 frames (about 5.2 seconds), `simple`,
`res_multistep` and 20 steps. For FLF2V, upload matching 16:9 first and last
frames. H3 stretches the first frame to the requested size and center-crops the
last frame, so pre-cropping both frames consistently gives better control.

## Other nodes

The pack also exposes lower-level nodes for models outside the complete H3 path:

| node | use |
| --- | --- |
| **WeeLLM Stream Model Loader** | select a native diffusion model and stream its blocks |
| **WeeLLM Stream Patcher** | apply streaming to a MODEL from another loader |
| **WeeLLM Stream CLIP** | apply layer streaming to an existing CLIP |
| **WeeLLM Stream VAE** | apply block streaming to an existing VAE |
| **WeeLLM LoRA Loader** | apply a LoRA to an existing streamed MODEL/CLIP |

These lower-level nodes do not provide a complete pipeline-specific loader. For
MiniMax-H3 video checkpoints, use **WeeLLM MiniMax H3 Pipeline** so the DiT,
Qwen3-VL text encoder and both VAEs are loaded, budgeted and installed
together; for the image checkpoints use **WeeLLM MiniMax H3 Image Pipeline**.

Native GGUF models require a separate ComfyUI-GGUF installation; ComfyUI itself
does not parse GGUF. Safetensors formats supported by the installed ComfyUI do
not require another custom loader.

## Install

Use a current ComfyUI build that includes the native MiniMax-H3 nodes
(`MiniMaxH3ImageToVideo`, `VAEDecodeAudio`, `CreateVideo` and `SaveVideo`).

Clone this repository into `ComfyUI/custom_nodes/` and restart ComfyUI:

```bash
git clone https://github.com/GodL-x-SouL/ComfyUI-WeeLLM-Stream.git \
  ComfyUI/custom_nodes/ComfyUI-WeeLLM-Stream
```

There are no additional pip requirements and no WeeLLM runtime dependency.

## How streaming works

* Recursive block containers are expanded into stream units, including nested
  transformer layers, text-encoder layers and VAE encoder/decoder blocks.
* A pre-forward hook materializes a unit on the execution device. A worker
  thread warms the next unit's source pages in the page cache while the
  current one runs; the main thread performs every CUDA copy.
* Blocks are evicted newest-first, so the earliest blocks stay resident and act
  as a prefix cache. A transformer visits its blocks in the same order on every
  denoise step, so those early blocks are hits at the start of the next step.
  Plain LRU would evict them just before they are reused and score zero hits.
* The post-forward hook evicts the block that just ran when prefetch has pushed
  the resident set over budget. It does not evict the prefetched next block or
  the stable prefix.
* Evicted plain safetensors weights are restored from the original mmap. Packed
  ComfyUI quantized tensors retain their source-backed packed storage when
  possible; otherwise they keep a counted CPU copy.
* Fresh H3 components are slimmed immediately after construction, before the
  next component is loaded, to avoid retaining four initial heap copies.
* ComfyUI's native Aimdo allocation graph is suppressed during streamed model
  forwards because its fixed allocation trace cannot include per-block weight
  residency changes. Normal non-streamed models keep the native graph.
* `partially_load` and `partially_unload` use the same residency manager, so
  ComfyUI's normal unload path releases streamed VRAM.

Set `verbose = True` to log stream-unit installation, prefetch and eviction
activity. Each denoise forward also logs a one-line cache summary, for example:

```text
WeeLLM stream: forward cache 18/58 hits (31%), 40 misses in 214.3 s
```

The first step is all misses because the cache starts empty. Later steps should
show a stable hit count; if the count falls toward zero, the prefix is being
evicted and the budget or split is wrong.

## Validation status and limits

* Python compilation, CPU streaming regression tests and ComfyUI registry
  schema checks pass for the bundled H3 workflows.
* The H3-Image edit graph was structurally validated against the current
  ComfyUI MiniMax-H3 node schemas, including the autogrow image slots: the
  conditioning node's slots are `image_0`, `image_1`, ... (prompt tags
  `<Picture 1>`, `<Picture 2>`, ...) and a bare `image_1` input name is
  rejected by the current ComfyUI build. A full two-reference I2I edit run
  (both references encoded, 6 DiT steps, decode, save) has since completed on
  a 16 GB Colab T4 in 505 s with the bundled 8192 MB budget and `88,8,4`
  split: the first sampling step scored 0/50 cache hits in 80.7 s and steps
  2-6 a stable 14/50 (28%) in ~62 s each, and the output followed `<Picture
  1>`'s reference-scaled canvas (768x512 input -> 1536x1024 output).
  Streaming fixes that the run exercised: prefetch no longer touches CUDA
  from the worker thread, and streamed patchers report their budget instead
  of their checkpoint size, which stops ComfyUI from fully detaching one
  streamed component on every phase transition.
* The native Ref2VA graph, including its 4-step/8-step Fusion LoRA switches, was
  structurally validated against the current ComfyUI MiniMax-H3 node schemas. The
  pruned Fusion LoRA headers were also checked: they declare
  `minimax_h3_ref2va_pruned_int8_convrot.safetensors` as their base and use the
  ComfyUI generic LoRA key layout. The DiT loader now accepts the ref2va
  checkpoint's unprefixed key layout; a full generation run is still unverified.
* Full four-component MiniMax-H3 loading and repeated text-encoder GPU
  load/eviction cycles have been verified on a Colab T4.
* Older end-to-end T4 runs completed without OOM using FP16 and
  `prefetch = False`: 256x256/22-frame T2V in 172.59 s, 256x256/22-frame I2V in
  180.27 s, and 832x480/73-frame T2V in 365.52 s. Each produced H.264 video with
  stereo AAC.
* A six-step 832x480/73-frame I2V using a bundled test reference and the EMA Turbo v4
  checkpoint through `MiniMaxH3TurboLoRA` completed in 1217.9 s with a 13312 MB
  resident budget. The log confirmed 158 bypass adapters, 50 fused-INT8 FC2
  merges and 51 ADALN injections. CUDA trimmed its allocation pool during the
  run but did not OOM; native-resolution frame checks preserved the subject.
* The native Ref2VA graph at 864x480 and 124 frames is heavier than those test
  runs. On a 16 GB T4, a 13312 MB weight budget left only ~1.2 GiB free when
  the first denoise step needed a 1.9 GiB SwiGLU activation and hit CUDA OOM.
  The bundled workflows now use 8192 MB, which keeps roughly 5-6 GB free for
  activations. If it still OOMs, lower the budget further (for example 7168)
  and use `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
* The one-step I2V smoke run preserved the reference subject. One-step base-model
  T2V remained dark and low-detail, so these runs validate execution, not final
  visual quality or the recommended 20-step output.
* The first native Ref2VA T4 run at 864x480/124 frames completed four steps in
  26 min with the older 8192 MB budget, `65,20,10,5` split and
  `prefetch = False`; VRAM peaked around 6.5 GB and RAM around 8.1 GB. The
  bundled workflows now give the DiT 85% of the budget and turn prefetch on to
  overlap the next block's disk read with compute. The prefetch path was
  reworked to page-cache warming after cross-thread CUDA copies corrupted
  tensors on this build; the H3-Image I2I run above validated it. If an older
  checkout still errors, set `prefetch = False` and use `65,20,10,5` as a
  fallback.
* On a 12 GB Colab host, immediately loading another complete pipeline in the
  same ComfyUI process can OOM before the previous model objects are released.
  Free/unload models between workflows or restart ComfyUI while keeping the VM.
* Single execution device per component; there is no multi-GPU model split.
* Initial file parsing and model construction still use ComfyUI's loaders.
* Quantized and foreign-loader blocks that cannot be restored from their source
  file can exceed the requested host-RAM budget; the runtime logs this explicitly.
* `ON_LOAD` callbacks that only ComfyUI's stock `load()` would execute are not
  re-run by the streaming loader.
