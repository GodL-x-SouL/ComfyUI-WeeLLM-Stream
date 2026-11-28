"""Block-level weight streaming on top of ComfyUI's model management.

ComfyUI keeps ownership of model construction, quantization formats and compute
kernels.  This module only changes where a top-level transformer block lives
(disk/mmap or CPU RAM vs VRAM) and when it moves there:

  * a block's weights are materialized right before its forward pass,
  * the next block is prefetched on a side CUDA stream while the current one
    computes,
  * blocks are evicted newest-first, so the earliest blocks stay resident and
    become a prefix cache that is hit at the start of every denoise step.

Plain (non-quantized) weights are restored from the original safetensors
mapping on install and on eviction, so blocks stay file-backed instead of
growing a second heap copy. The RAM budget caps the block bytes that have to
stay as anonymous CPU copies (quantized layouts and foreign patchers); models
that can be restored from their source file stay far below it.
"""
from __future__ import annotations

import collections
import contextlib
import ctypes
import gc
import logging
import mmap
import os
import queue
import threading
import time
import weakref

import torch

import comfy.model_management
import comfy.model_patcher
import comfy.utils

LOG = logging.getLogger("weellm.stream")

_BLOCK_CONTAINERS = (torch.nn.ModuleList, torch.nn.ModuleDict)
_SD_PREFIXES = ("model.diffusion_model.", "diffusion_model.", "model.")


class StreamUnit:
    __slots__ = (
        "name", "module", "param_keys", "nbytes", "is_block", "pinned",
        "state", "done", "cpu_kind", "quant_snapshot", "quant_file",
    )

    def __init__(self, name, module, is_block):
        self.name = name
        self.module = module
        self.param_keys = []
        for mod_name, mod in module.named_modules():
            prefix = f"{name}.{mod_name}" if mod_name else name
            for pname, _ in mod.named_parameters(recurse=False):
                self.param_keys.append(f"{prefix}.{pname}")
        self.nbytes = comfy.model_management.module_size(module)
        self.is_block = is_block
        self.pinned = False
        self.state = "offload"
        self.done = None
        self.cpu_kind = "none"
        self.quant_snapshot = None
        self.quant_file = False


def _has_block_container(module, _depth=0):
    if _depth > 64:
        return False
    if isinstance(module, _BLOCK_CONTAINERS) and len(module) > 0:
        return True
    for _, child in module.named_children():
        if _has_block_container(child, _depth + 1):
            return True
    return False


def _collect_units(prefix, module, is_block, out):
    """Split a model into loadable units at every repeated block container.

    A text encoder nests ``layers`` under several wrappers and a VAE nests
    ``blocks``/``down``/``ups`` inside its encoder and decoder, so only
    looking at top-level containers would make one multi-gigabyte unit.
    """
    if isinstance(module, _BLOCK_CONTAINERS) and len(module) > 0:
        for child_name, child in module.named_children():
            child_prefix = f"{prefix}.{child_name}" if prefix else child_name
            _collect_units(child_prefix, child, True, out)
        return
    children = list(module.named_children())
    if not children:
        out.append(StreamUnit(prefix, module, is_block))
        return
    if any(_has_block_container(child) for _, child in children):
        for child_name, child in children:
            child_prefix = f"{prefix}.{child_name}" if prefix else child_name
            _collect_units(child_prefix, child, is_block, out)
        return
    out.append(StreamUnit(prefix, module, is_block))


def _is_cuda(device):
    return getattr(device, "type", str(device)) == "cuda"


def _is_quantized(tensor):
    return type(tensor).__name__ == "QuantizedTensor"


def _has_quantized_modules(module):
    return any(hasattr(mod, "quant_format") for mod in module.modules())


def _normalize_weight_key(key):
    for prefix in _SD_PREFIXES:
        if key.startswith(prefix):
            return key[len(prefix):]
    return key


def _model_and_prefix(model):
    diffusion_model = getattr(model, "diffusion_model", None)
    if diffusion_model is not None:
        return diffusion_model, "diffusion_model"
    return model, ""


def _module_on_device(module, device):
    for tensor in list(module.parameters(recurse=True)) + list(module.buffers(recurse=True)):
        if tensor.device == device:
            return True
    return False


def _move_module_to_device(module, device):
    for child in module.children():
        _move_module_to_device(child, device)
    parameters = list(module._parameters.items())
    if any(_is_quantized(param) for _, param in parameters):
        for name, param in parameters:
            if param is None or param.device == device:
                continue
            moved = param.to(device=device)
            module.register_parameter(
                name, torch.nn.Parameter(moved, requires_grad=param.requires_grad),
            )
        for name, buf in module._buffers.items():
            if buf is not None and buf.device != device:
                module._buffers[name] = buf.to(device=device)
        return
    module._apply(lambda tensor: tensor.to(device=device), recurse=False)


def _proc_meminfo():
    """(page_cache_bytes, total_bytes) from /proc/meminfo, or None."""
    try:
        cached = total = None
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("Cached:"):
                    cached = int(line.split()[1]) * 1024
                elif line.startswith("Shmem:"):
                    cached -= int(line.split()[1]) * 1024
                elif line.startswith("MemTotal:"):
                    total = int(line.split()[1]) * 1024
        if cached is not None and total is not None and cached > 0:
            return cached, total
    except Exception:
        pass
    return None


def _madvise_dontneed(tensor):
    """Release a file-backed tensor's cached pages back to the OS.

    Only ever called on tensors that carry a TensorFileSlice, i.e. pages of a
    real file mapping: MADV_DONTNEED drops the clean pages and they fault back
    in from the file on the next access. Anonymous (heap) memory must never be
    advised, or its contents would be lost.
    """
    if not hasattr(os, "sysconf") or not hasattr(mmap, "MADV_DONTNEED"):
        return
    info = getattr(tensor.untyped_storage(), "_comfy_tensor_file_slice", None)
    if info is None:
        return
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        addr = tensor.data_ptr()
        nbytes = tensor.numel() * tensor.element_size()
        if not addr or not nbytes:
            return
        page = os.sysconf("SC_PAGESIZE")
        start = addr - (addr % page)
        end = addr + nbytes + page - 1
        end -= end % page
        libc.madvise(ctypes.c_void_p(start), ctypes.c_size_t(end - start),
                     mmap.MADV_DONTNEED)
    except Exception:
        pass


_RUNTIMES = weakref.WeakSet()
_MALLOC_GRAPH_STATE = threading.local()
_MALLOC_GRAPH_GUARD_LOCK = threading.Lock()


def _install_malloc_graph_guard():
    import comfy.model_prefetch as model_prefetch

    with _MALLOC_GRAPH_GUARD_LOCK:
        current = model_prefetch.malloc_graph_enabled
        if getattr(current, "_weellm_stream_guard", False):
            return
        original = current

        def guarded(device):
            if getattr(_MALLOC_GRAPH_STATE, "suppressed", 0):
                return False
            return original(device)

        guarded._weellm_stream_guard = True
        model_prefetch.malloc_graph_enabled = guarded


@contextlib.contextmanager
def _without_native_malloc_graph():
    _install_malloc_graph_guard()
    depth = getattr(_MALLOC_GRAPH_STATE, "suppressed", 0)
    _MALLOC_GRAPH_STATE.suppressed = depth + 1
    try:
        yield
    finally:
        _MALLOC_GRAPH_STATE.suppressed = depth


class StreamRuntime:
    def __init__(self, patcher, budget_bytes, ram_budget_bytes=0, prefetch=True,
                 pin_small=True, sd=None, verbose=False):
        self.patcher = patcher
        self.budget = max(int(budget_bytes), 1)
        self.ram_budget = max(int(ram_budget_bytes or 0), 0)
        self.prefetch = bool(prefetch)
        self.pin_small = bool(pin_small)
        self.sd = sd
        self.verbose = bool(verbose)

        self.device = None
        self.offload_device = patcher.offload_device

        self.units = []
        self._units_by_name = {}
        self._order = []
        self._pos = {}
        self._by_module = {}

        self._resident = set()
        self._lru = collections.OrderedDict()
        self._resident_bytes = 0
        self._cpu_heap_bytes = 0
        self._cpu_file_bytes = 0
        self._sd_index = None
        self._source_storages = None
        self._ram_warned = False
        self._current_name = None
        self._synced_uuid = None
        self._hits = 0
        self._misses = 0

        self._lock = threading.RLock()
        self._load_lock = threading.Lock()
        self._stop = threading.Event()
        self._queue = queue.Queue(maxsize=2)
        self._thread = None
        self._hooks = []
        self._installed = False
        _RUNTIMES.add(self)

    @property
    def installed(self):
        return self._installed

    def bind(self, patcher):
        """Track the newest patcher in a clone chain (LoRA nodes clone)."""
        with self._lock:
            self.patcher = patcher
            self.offload_device = patcher.offload_device

    # ------------------------------------------------------------------ setup
    def install(self, device):
        device = torch.device(device)
        with self._lock:
            if self._installed:
                if self.device != device:
                    LOG.warning(
                        "WeeLLM stream: already streaming to %s, ignoring request for %s",
                        self.device, device,
                    )
                return
            self.device = device
            self._installed = True

        if not _is_cuda(device):
            LOG.warning("WeeLLM stream: device %s is not CUDA, streaming disabled", device)
            self.pin_small = False
            self.prefetch = False

        root, prefix = _model_and_prefix(self.patcher.model)
        units = []
        for name, child in root.named_children():
            full_name = f"{prefix}.{name}" if prefix else name
            _collect_units(full_name, child, False, units)

        if not units:
            LOG.warning("WeeLLM stream: no streamable modules found on %s", type(root).__name__)
            return

        self.units = units
        self._order = [u.name for u in units]
        self._pos = {u.name: i for i, u in enumerate(units)}
        self._units_by_name = {u.name: u for u in units}
        self._by_module = {id(u.module): u for u in units}

        self._eject_resident()
        self._snapshot_quantized()
        self._slim_to_source()
        pinned_bytes = self._select_pins()
        self._install_forward_guard()
        self._install_hooks()
        if _is_cuda(device):
            self._thread = threading.Thread(
                target=self._prefetch_worker, name="weellm-stream", daemon=True,
            )
            self._thread.start()

        for unit in units:
            if unit.pinned:
                self._load_unit(unit)

        LOG.info(
            "WeeLLM stream: %d units, VRAM budget %.0f MB, RAM file-backed %.0f MB / "
            "heap %.0f MB (budget %s), pinned %.0f MB, prefetch=%s, device=%s",
            len(units), self.budget / 2**20,
            self._cpu_file_bytes / 2**20, self._cpu_heap_bytes / 2**20,
            "none" if not self.ram_budget else "%.0f MB" % (self.ram_budget / 2**20),
            pinned_bytes / 2**20, self.prefetch, device,
        )

    def _eject_resident(self):
        """Free weights that a native loader already placed on the GPU.

        Generic CLIP/VAE nodes receive a fully loaded model; moving it to the
        offload device first means its first forward is streamed like every
        later one instead of leaving unseen GBs resident.
        """
        if not _is_cuda(self.device):
            return
        for unit in self.units:
            if _module_on_device(unit.module, self.device):
                _move_module_to_device(unit.module, self.offload_device)
        model = self.patcher.model
        if hasattr(model, "model_loaded_weight_memory"):
            model.model_loaded_weight_memory = 0

    def _is_source_tensor(self, tensor):
        if self.sd is None or not torch.is_tensor(tensor):
            return False
        if self._source_storages is None:
            storages = set()
            for value in self.sd.values():
                candidates = [value]
                qdata = getattr(value, "_qdata", None)
                if qdata is not None:
                    candidates.append(qdata)
                for candidate in candidates:
                    if not torch.is_tensor(candidate):
                        continue
                    try:
                        ptr = candidate.untyped_storage().data_ptr()
                    except Exception:
                        continue
                    if ptr:
                        storages.add(ptr)
            self._source_storages = storages
        try:
            return tensor.untyped_storage().data_ptr() in self._source_storages
        except Exception:
            return False

    def _snapshot_quantized(self):
        """Keep the original CPU quantized wrappers for file-backed paging.

        A quantized module's weight is a QuantizedTensor whose packed data and
        scales can point straight into the safetensors mmap. ``.to(cuda)``
        replaces that Parameter; holding the original lets eviction reattach
        the mmap-backed tensor instead of copying packed bytes into RAM.
        """
        backup = getattr(self.patcher, "backup", None) or {}
        for unit in self.units:
            if not unit.param_keys or any(k in backup for k in unit.param_keys):
                continue
            entries = []
            file_backed = True
            has_quantized = False
            quantized_seen = False
            for mod in unit.module.modules():
                if getattr(mod, "quant_format", None) is None:
                    continue
                has_quantized = True
                for name, param in mod._parameters.items():
                    if param is None:
                        continue
                    data = param
                    quantized = None
                    if type(data).__name__ == "QuantizedTensor":
                        quantized_seen = True
                        quantized = (
                            type(data), data._qdata, data._layout_cls, data._params,
                        )
                        if not self._is_source_tensor(data._qdata):
                            file_backed = False
                    entries.append((mod, name, param, True, quantized))
                for name, buf in mod._buffers.items():
                    if buf is not None:
                        entries.append((mod, name, buf, False, None))
            if has_quantized:
                unit.quant_snapshot = entries
                unit.quant_file = file_backed and quantized_seen

    def _restore_quantized(self, unit):
        if not unit.quant_snapshot:
            return False
        for mod, name, value, is_param, quantized in unit.quant_snapshot:
            if is_param:
                restored = value
                if quantized is not None:
                    tensor_type, qdata, layout, params = quantized
                    if getattr(value, "_qdata", None) is not qdata:
                        restored = torch.nn.Parameter(
                            tensor_type(qdata, layout, params), requires_grad=False,
                        )
                if getattr(mod, name, None) is not restored:
                    mod.register_parameter(name, restored)
            else:
                mod._buffers[name] = value
        return unit.quant_file

    def _slim_to_source(self):
        """Re-point block weights at the source file mapping where possible.

        ``load_diffusion_model_state_dict(assign=False)`` materializes a heap
        copy of every weight. Blocks whose source tensors can be reused are
        swapped back to the mmap-backed tensors here, which takes them off the
        RAM budget before the first forward.
        """
        backup = getattr(self.patcher, "backup", None) or {}
        for unit in self.units:
            if not unit.param_keys or not unit.nbytes:
                self._set_cpu_kind(unit, "none")
                continue
            if any(key in backup for key in unit.param_keys):
                self._set_cpu_kind(unit, "heap")
                continue
            if unit.quant_snapshot is not None:
                self._set_cpu_kind(unit, "file" if unit.quant_file else "heap")
                continue
            params = list(unit.module.parameters(recurse=True))
            on_cpu = bool(params) and all(p.device.type == "cpu" for p in params)
            if on_cpu and self.sd is not None and self._restore_from_sd(unit):
                self._set_cpu_kind(unit, "file")
            else:
                self._set_cpu_kind(unit, "heap")
        self._check_ram_budget("after install")
        if self.verbose:
            LOG.info(
                "WeeLLM stream: source slimming kept %.0f MB file-backed, %.0f MB on heap",
                self._cpu_file_bytes / 2**20, self._cpu_heap_bytes / 2**20,
            )

    def _set_cpu_kind(self, unit, kind):
        if unit.cpu_kind == kind:
            return
        if unit.cpu_kind == "heap":
            self._cpu_heap_bytes = max(0, self._cpu_heap_bytes - unit.nbytes)
        elif unit.cpu_kind == "file":
            self._cpu_file_bytes = max(0, self._cpu_file_bytes - unit.nbytes)
        if kind == "heap":
            self._cpu_heap_bytes += unit.nbytes
        elif kind == "file":
            self._cpu_file_bytes += unit.nbytes
        unit.cpu_kind = kind

    def _check_ram_budget(self, where=""):
        if self._ram_warned or not self.ram_budget:
            return
        if self._cpu_heap_bytes <= self.ram_budget:
            return
        self._ram_warned = True
        LOG.warning(
            "WeeLLM stream: %.0f MB of streamed weights must stay in CPU RAM %s, over "
            "the %.0f MB ram_budget. These blocks cannot be restored from the source "
            "file (quantized layout or foreign patcher), so they cannot be paged out. "
            "Use a plain safetensors file or raise ram_budget_mb.",
            self._cpu_heap_bytes / 2**20, where, self.ram_budget / 2**20,
        )

    def _select_pins(self):
        if not self.pin_small or not _is_cuda(self.device):
            return 0
        cap = int(self.budget * 0.25)
        unit_limit = max(16 * 2**20, int(self.budget * 0.02))
        candidates = [
            u for u in self.units
            if not u.is_block and u.nbytes <= unit_limit
        ]
        candidates.sort(key=lambda u: u.nbytes)
        used = 0
        for unit in candidates:
            if used + unit.nbytes > cap:
                continue
            unit.pinned = True
            used += unit.nbytes
        return used

    def _install_forward_guard(self):
        model = self.patcher.model
        original = getattr(model, "apply_model", None)
        if original is None or getattr(original, "_weellm_stream_guard", False):
            return

        def apply_model(*args, **kwargs):
            with self._lock:
                hits_before = self._hits
                misses_before = self._misses
            started = time.perf_counter()
            with _without_native_malloc_graph():
                result = original(*args, **kwargs)
            elapsed = time.perf_counter() - started
            with self._lock:
                hits = self._hits - hits_before
                misses = self._misses - misses_before
            total = hits + misses
            if total:
                LOG.info(
                    "WeeLLM stream: forward cache %d/%d hits (%.0f%%), %d misses "
                    "in %.1f s",
                    hits, total, 100.0 * hits / total, misses, elapsed,
                )
            return result

        apply_model._weellm_stream_guard = True
        apply_model._weellm_stream_original = original
        model.apply_model = apply_model

    def _install_hooks(self):
        for unit in self.units:
            def pre_hook(module, args, _unit=unit):
                try:
                    self._current_name = _unit.name
                    if not _unit.pinned:
                        self._ensure(_unit)
                    self._schedule_prefetch(_unit)
                except Exception:
                    LOG.exception("WeeLLM stream: failed to load block %s", _unit.name)
                    raise

            def post_hook(module, args, output, _unit=unit):
                if self._current_name == _unit.name:
                    self._current_name = None
                try:
                    with self._lock:
                        over = self._resident_bytes > self.budget
                    if over and not _unit.pinned:
                        # Prefetch may have put the next block in VRAM before
                        # this one finished. Evict the block that was just
                        # used, not the prefetched one, so the prefix cache
                        # survives the step.
                        self._evict_unit(_unit)
                except Exception:
                    LOG.exception("WeeLLM stream: eviction failed after %s", _unit.name)

            self._hooks.append(unit.module.register_forward_pre_hook(pre_hook))
            self._hooks.append(unit.module.register_forward_hook(post_hook))

    # --------------------------------------------------------------- residency
    def _ensure(self, unit):
        if unit.pinned:
            return
        for _ in range(4):
            with self._lock:
                resident = unit.name in self._resident
                pending = unit.done
            if resident:
                with self._lock:
                    self._lru.move_to_end(unit.name)
                    self._hits += 1
                return
            if pending is not None:
                pending.wait()
                continue
            with self._lock:
                self._misses += 1
            # Make room before the copy so the resident set never exceeds the
            # budget and the post-hook does not have to evict a prefetched
            # block. The current block is protected by _current_name.
            self._evict_for(unit.nbytes, protect={unit.name})
            self._load_unit(unit)
            return
        raise RuntimeError(f"WeeLLM stream: could not materialize block {unit.name}")

    def _load_unit(self, unit):
        with self._load_lock:
            with self._lock:
                if unit.name in self._resident:
                    return
                unit.done = threading.Event()

            ok = False
            try:
                self._apply_patches(unit)
                _move_module_to_device(unit.module, self.device)
                self._drop_source_pages(unit)
                ok = True
            finally:
                with self._lock:
                    done = unit.done
                    unit.done = None
                    unit.state = "resident" if ok else "offload"
                    if ok:
                        self._resident.add(unit.name)
                        self._lru[unit.name] = None
                        self._resident_bytes += unit.nbytes
                        self.patcher.model.model_loaded_weight_memory += unit.nbytes
                        if self.device != self.offload_device:
                            self._set_cpu_kind(unit, "none")
                if done is not None:
                    done.set()

    def _apply_patches(self, unit):
        patches = getattr(self.patcher, "patches", None)
        if not patches:
            return
        backup = getattr(self.patcher, "backup", None) or {}
        for key in unit.param_keys:
            if key in patches and key not in backup:
                self.patcher.patch_weight_to_device(key, device_to=self.device)

    def _evict_unit(self, unit):
        with self._load_lock:
            with self._lock:
                if unit.name not in self._resident or unit.pinned:
                    return 0
                self._resident.discard(unit.name)
                self._lru.pop(unit.name, None)
                unit.state = "evicting"
            restored = False
            try:
                # A forward returns after launching kernels, not after they
                # finish. Wait for the queued work before restoring the CPU
                # weights, otherwise the later copy could reuse the freed
                # VRAM while those kernels are still reading it.
                if _is_cuda(self.device):
                    torch.cuda.current_stream(self.device).synchronize()
                self._restore_patched(unit)
                # Restore quantized wrappers before the move so .to(cpu) reuses
                # the mmap-backed packed data instead of copying it to RAM.
                if self._restore_quantized(unit):
                    restored = True
                if self._restore_from_sd(unit):
                    restored = True
                _move_module_to_device(unit.module, self.offload_device)
            finally:
                with self._lock:
                    unit.state = "offload"
                    self._resident_bytes = max(0, self._resident_bytes - unit.nbytes)
                    self.patcher.model.model_loaded_weight_memory = max(
                        0, self.patcher.model.model_loaded_weight_memory - unit.nbytes,
                    )
                    self._set_cpu_kind(unit, "file" if restored else "heap")
                    self._check_ram_budget("after evicting " + unit.name)
            return unit.nbytes

    def _restore_patched(self, unit):
        backup = getattr(self.patcher, "backup", None)
        if not backup:
            return
        for key in unit.param_keys:
            entry = backup.get(key)
            if entry is None:
                continue
            if getattr(entry, "inplace_update", False):
                comfy.utils.copy_to_param(self.patcher.model, key, entry.weight)
            else:
                comfy.utils.set_attr_param(self.patcher.model, key, entry.weight)
            backup.pop(key)

    def _sd_tensor(self, key):
        if self.sd is None:
            return None
        if self._sd_index is None:
            index = {}
            for name, value in self.sd.items():
                if torch.is_tensor(value):
                    index.setdefault(name, value)
                    index.setdefault(_normalize_weight_key(name), value)
            self._sd_index = index
        normalized = _normalize_weight_key(key)
        source = self._sd_index.get(key)
        if source is None:
            source = self._sd_index.get(normalized)
        if source is not None:
            return source
        # TE checkpoints store keys relative to their own root while the
        # loaded model nests them (qwen3vl_32b.transformer.model.layers...);
        # the longest matching suffix is unambiguous within one block.
        parts = normalized.split(".")
        for i in range(1, len(parts)):
            source = self._sd_index.get(".".join(parts[i:]))
            if source is not None:
                return source
        return None

    def _restore_from_sd(self, unit):
        if self.sd is None or not unit.param_keys:
            return False
        if _has_quantized_modules(unit.module):
            return False
        sources = []
        for key in unit.param_keys:
            source = self._sd_tensor(key)
            if source is None or not torch.is_tensor(source):
                return False
            try:
                param = comfy.utils.get_attr(self.patcher.model, key)
            except AttributeError:
                return False
            if not torch.is_tensor(param) or _is_quantized(param):
                return False
            if param.shape != source.shape or param.dtype != source.dtype:
                return False
            if source.device.type != "cpu":
                return False
            sources.append((key, source))
        for key, source in sources:
            comfy.utils.set_attr_param(self.patcher.model, key, source)
        return True

    def sync_patches(self):
        """Re-bake LoRA/weight patches into resident blocks after a patch change.

        ComfyUI applies weight patches during its own load(); this runtime
        replaces that load, so patch changes (every LoRA node clone) must be
        folded into already-resident units here.
        """
        uuid = getattr(self.patcher, "patches_uuid", None)
        with self._load_lock:
            if uuid is not None and uuid == self._synced_uuid:
                return
            targets = [
                u for u in self.units
                if u.pinned or u.name in self._resident
            ]
            for unit in targets:
                self._restore_patched(unit)
            if targets:
                for unit in targets:
                    self._apply_patches(unit)
                    _move_module_to_device(unit.module, self.device)
            self._synced_uuid = uuid

    def _eviction_order(self):
        """Yield resident units in eviction priority order.

        Transformer blocks are traversed in the same order on every denoise
        step. Evicting the newest unit first turns the residency set into a
        prefix cache: the earliest blocks stay resident and are hits at the
        start of the next step. Plain LRU would evict those blocks just before
        they are reused, so a cache smaller than the model would score zero
        hits across steps.
        """
        for name in reversed(self._order):
            unit = self._units_by_name.get(name)
            if unit is not None and not unit.pinned:
                yield unit

    def _evict_for(self, need_bytes, protect=None):
        protect = set(protect or ())
        if self._current_name:
            protect.add(self._current_name)
        freed = 0
        while True:
            with self._lock:
                if self._resident_bytes + need_bytes <= self.budget:
                    break
                victim = None
                for unit in self._eviction_order():
                    if unit.name in protect or unit.name not in self._resident:
                        continue
                    if unit.state != "resident":
                        continue
                    victim = unit
                    break
            if victim is None:
                break
            freed += self._evict_unit(victim)
        return freed

    def evict(self, memory_to_free=0):
        freed = 0
        for unit in self._eviction_order():
            if memory_to_free and freed >= memory_to_free:
                break
            if unit.name not in self._resident:
                continue
            freed += self._evict_unit(unit)
        return freed

    def evict_all(self):
        used = self._resident_bytes
        self.evict(self.budget + used + 1)
        return used - self._resident_bytes

    def claim_vram(self):
        """Free other streamed components before this one loads.

        The DiT, text encoder and VAEs have independent budgets; without this
        the text encoder's last layers would stay resident while the DiT
        streams in, and the sum can exceed the card.
        """
        for runtime in list(_RUNTIMES):
            if runtime is self:
                continue
            try:
                runtime.evict_all()
            except Exception:
                LOG.exception("WeeLLM stream: failed to evict a sibling component")

    # --------------------------------------------------------------- prefetch
    def _next_streamed(self, unit):
        position = self._pos.get(unit.name)
        if position is None:
            return None
        for name in self._order[position + 1:]:
            candidate = self._units_by_name[name]
            if candidate.pinned:
                continue
            return candidate
        return None

    def _schedule_prefetch(self, unit):
        if not self.prefetch:
            return
        nxt = self._next_streamed(unit)
        if nxt is None:
            return
        with self._lock:
            if nxt.name in self._resident or nxt.done is not None:
                return
        if self._queue.full():
            return
        try:
            self._queue.put_nowait(nxt.name)
        except queue.Full:
            pass

    def _prefetch_worker(self):
        while not self._stop.is_set():
            try:
                name = self._queue.get(timeout=0.25)
            except queue.Empty:
                continue
            if name is None or self._stop.is_set():
                break
            unit = self._units_by_name.get(name)
            if unit is None or unit.pinned:
                continue
            try:
                with self._lock:
                    if unit.name in self._resident:
                        continue
                self._warm_unit(unit)
                if self.verbose:
                    LOG.info("WeeLLM stream: warmed page cache for %s (%.0f MB)",
                             unit.name, unit.nbytes / 2**20)
            except Exception:
                LOG.exception("WeeLLM stream: prefetch failed for %s", unit.name)

    def _warm_unit(self, unit):
        """Read a file-backed unit's source pages into the OS page cache.

        The prefetch thread must not touch CUDA or swap module parameters:
        doing either while the main thread samples corrupts tensors on the
        torch 2.14 + aimdo stack (a later conv3d saw an activation as an
        inference tensor and crashed on a 16 GB T4). Reading the mmap-backed
        sources here keeps the expensive disk read ahead of the forward
        instead; the main thread's load then copies from the page cache
        rather than the drive.
        """
        if self.sd is None:
            return
        for key in unit.param_keys:
            source = self._sd_tensor(key)
            if not torch.is_tensor(source) or source.device.type != "cpu":
                return
            flat = source.view(-1)
            flat[::max(1, 4096 // source.element_size())].sum()

    def _drop_source_pages(self, unit):
        """Release a loaded unit's consumed source pages under RAM pressure.

        Every block streamed from its source file leaves those pages in the
        kernel page cache; on small hosts the cache grows to hold the whole
        checkpoint while, as the per-step timing shows on a Drive-backed T4,
        the cache is evicted anyway before the next step could reuse it. Once
        the page cache passes the cap, MADV_DONTNEED the block's just-read
        pages so host RAM stays flat. Hosts with RAM to spare never hit the
        cap and keep the cross-step cache benefit.
        """
        mem = _proc_meminfo()
        if mem is None:
            return
        cached, total = mem
        if cached <= max(2**30, total // 4):
            return
        if self.sd is None:
            return
        for key in unit.param_keys:
            source = self._sd_tensor(key)
            if torch.is_tensor(source) and source.device.type == "cpu":
                _madvise_dontneed(source)

    # ------------------------------------------------------------------- close
    def close(self):
        # The teardown allocates heavily (evicted blocks re-wrap Parameters).
        # ComfyUI's free_memory walks current_loaded_models with indices
        # collected up front, and a GC pass here can fire a stale model's
        # cleanup_models finalizer, popping list entries mid-iteration and
        # crashing the run with an IndexError. Keep the collector out of the
        # window; whatever it deferred collects right after.
        gc_was_enabled = gc.isenabled()
        if gc_was_enabled:
            gc.disable()
        try:
            self._close_locked()
        finally:
            if gc_was_enabled:
                gc.enable()

    def _close_locked(self):
        self._stop.set()
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            try:
                self._queue.get_nowait()
                self._queue.put_nowait(None)
            except Exception:
                pass
        if self._thread is not None:
            self._thread.join(timeout=5)
            self._thread = None
        for handle in self._hooks:
            try:
                handle.remove()
            except Exception:
                pass
        self._hooks = []
        model = self.patcher.model
        current = model.__dict__.get("apply_model")
        if getattr(current, "_weellm_stream_guard", False):
            original = current._weellm_stream_original
            if original is None:
                del model.apply_model
            else:
                model.apply_model = original
        for name in list(self._lru.keys()):
            unit = self._units_by_name.get(name)
            if unit is not None:
                self._evict_unit(unit)
        with self._lock:
            self._installed = False
            self._synced_uuid = None
            self._resident.clear()
            self._lru.clear()
            self._resident_bytes = 0
            self._cpu_heap_bytes = 0
            self._cpu_file_bytes = 0
            self._sd_index = None
            self._source_storages = None
            self._ram_warned = False
            self._hits = 0
            self._misses = 0
            for unit in self.units:
                unit.cpu_kind = "none"
                unit.quant_snapshot = None
        _RUNTIMES.discard(self)
        self._stop = threading.Event()
        self._queue = queue.Queue(maxsize=2)


def stream_load(patcher, runtime, device_to=None, lowvram_model_memory=0,
                force_patch_weights=False, full_load=False):
    device_to = device_to or patcher.load_device
    runtime.bind(patcher)
    runtime.claim_vram()
    with patcher.use_ejected():
        patcher.unpatch_hooks()
        was_installed = runtime.installed
        runtime.install(device_to)
    try:
        patcher.patch_model(
            device_to=device_to,
            lowvram_model_memory=0,
            load_weights=False,
            force_patch_weights=force_patch_weights,
        )
    except Exception:
        LOG.exception("WeeLLM stream: patch_model failed, streaming weights only")
    patcher.model.model_lowvram = True
    if was_installed:
        runtime.sync_patches()


def stream_partially_load(patcher, runtime, device_to, extra_memory=0,
                          force_patch_weights=False):
    if extra_memory < 0:
        runtime.evict(-extra_memory)
        return 0
    runtime.bind(patcher)
    runtime.claim_vram()
    with patcher.use_ejected():
        runtime.install(device_to)
    try:
        patcher.patch_model(
            device_to=device_to,
            lowvram_model_memory=0,
            load_weights=False,
            force_patch_weights=force_patch_weights,
        )
    except Exception:
        LOG.exception("WeeLLM stream: patch_model failed, streaming weights only")
    patcher.model.model_lowvram = True
    runtime.sync_patches()
    return 0


def bind_runtime_methods(patcher, runtime, original_detach=None):
    """Install the streaming load/unload policy on a patcher we do not own.

    Used for patchers from other loader nodes (e.g. ComfyUI-GGUF), where the
    class cannot be swapped for WeeLLMStreamPatcher.
    """
    def load(device_to=None, lowvram_model_memory=0, force_patch_weights=False,
             full_load=False):
        stream_load(patcher, runtime, device_to, lowvram_model_memory,
                    force_patch_weights, full_load)

    def partially_load(device_to, extra_memory=0, force_patch_weights=False):
        return stream_partially_load(patcher, runtime, device_to, extra_memory,
                                     force_patch_weights)

    def partially_unload(device_to, memory_to_free=0, force_patch_weights=False):
        return runtime.evict(memory_to_free)

    def detach(unpatch_all=True):
        if unpatch_all:
            runtime.close()
        if original_detach is not None:
            return original_detach(unpatch_all)
        return comfy.model_patcher.ModelPatcher.detach(patcher, unpatch_all)

    patcher.load = load
    patcher.partially_load = partially_load
    patcher.partially_unload = partially_unload
    patcher.detach = detach
    patcher.is_dynamic = lambda: False
    if not hasattr(patcher, "set_in_use_by_current_prompt"):
        patcher.set_in_use_by_current_prompt = lambda in_use: None


class WeeLLMStreamPatcher(comfy.model_patcher.ModelPatcher):
    """ModelPatcher whose block weights are streamed instead of preloaded.

    ComfyUI's sampler path calls ``load()``/``partially_load()`` through
    ``model_management.load_models_gpu``; both are redirected to the runtime so
    that only the requested VRAM budget is ever resident.
    """

    _weellm_runtime = None
    _weellm_config = None

    def is_dynamic(self):
        return False

    def model_size(self):
        """Report the streaming budget, not the checkpoint size.

        ComfyUI frees VRAM for whatever a patcher reports. Reporting the full
        checkpoint made every phase transition (VAE -> TE -> DiT) ask for more
        memory than the card has, so free_memory fully detached another
        streamed component mid-prompt on each phase - killing its runtime and
        resident prefix cache, and, through a ComfyUI free_memory/finalizer
        race, sometimes the run itself. The runtime never holds more than the
        budget, so that is the honest requirement.
        """
        size = super().model_size()
        config = getattr(self, "_weellm_config", None)
        if config is not None:
            return min(size, max(int(config["budget_bytes"]), 0))
        return size

    def set_in_use_by_current_prompt(self, in_use):
        return None

    def weellm_stream_setup(self, budget_bytes, ram_budget_bytes=0, prefetch=True,
                            pin_small=True, sd=None, verbose=False):
        self._weellm_config = dict(
            budget_bytes=budget_bytes,
            ram_budget_bytes=ram_budget_bytes,
            prefetch=prefetch,
            pin_small=pin_small,
            sd=sd,
            verbose=verbose,
        )
        self._weellm_runtime = None

    def _runtime(self):
        runtime = getattr(self, "_weellm_runtime", None)
        if runtime is None:
            config = getattr(self, "_weellm_config", None)
            if config is None:
                raise RuntimeError("WeeLLM stream: patcher was not configured for streaming")
            runtime = StreamRuntime(self, **config)
            self._weellm_runtime = runtime
        return runtime

    def clone(self, disable_dynamic=False, model_override=None, force_deepcopy=False):
        clone = super().clone(disable_dynamic=disable_dynamic,
                              model_override=model_override,
                              force_deepcopy=force_deepcopy)
        config = getattr(self, "_weellm_config", None)
        if config is not None:
            if type(clone) is comfy.model_patcher.ModelPatcher:
                clone.__class__ = WeeLLMStreamPatcher
            clone._weellm_config = config
            runtime = self._runtime()
            clone._weellm_runtime = runtime
            runtime.bind(clone)
        return clone

    def load(self, device_to=None, lowvram_model_memory=0, force_patch_weights=False,
             full_load=False):
        stream_load(self, self._runtime(), device_to, lowvram_model_memory,
                    force_patch_weights, full_load)

    def partially_load(self, device_to, extra_memory=0, force_patch_weights=False):
        return stream_partially_load(self, self._runtime(), device_to,
                                     extra_memory, force_patch_weights)

    def partially_unload(self, device_to, memory_to_free=0, force_patch_weights=False):
        runtime = getattr(self, "_weellm_runtime", None)
        if runtime is None:
            return 0
        return runtime.evict(memory_to_free)

    def detach(self, unpatch_all=True):
        runtime = getattr(self, "_weellm_runtime", None)
        if runtime is not None and unpatch_all:
            runtime.close()
            self._weellm_runtime = None
        return super().detach(unpatch_all)
