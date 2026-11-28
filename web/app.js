"use strict";

const $ = (selector, root = document) => root.querySelector(selector);
const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];
const dom = {};
const themedSelectStates = new WeakMap();
let themedOptionSequence = 0;

const PREFERRED = {
  h3: {
    dit: "minimax_h3_fl2va_pruned_int8_convrot.safetensors",
    clip: "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
    vae: "minimax_h3_video_vae_int8_convrot.safetensors",
    audio_vae: "minimax_h3_audio_vae_fp32.safetensors",
  },
  h3_image: {
    dit: "minimax_h3_image_pruned_int8_convrot.safetensors",
    clip: "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
    vae: "minimax_h3_image_vae_fp16.safetensors",
  },
};

const MODEL_SPECS = {
  h3: [
    { key: "dit", category: "diffusion_models", label: "DiT", icon: "cube" },
    { key: "clip", category: "text_encoders", label: "Text encoder", icon: "terminal" },
    { key: "vae", category: "vae", label: "Video VAE", icon: "image" },
    { key: "audio_vae", category: "vae", label: "Audio VAE", icon: "layers" },
  ],
  h3_image: [
    { key: "dit", category: "diffusion_models", label: "DiT", icon: "cube" },
    { key: "clip", category: "text_encoders", label: "Text encoder", icon: "terminal" },
    { key: "vae", category: "vae", label: "Image VAE", icon: "image" },
  ],
};

const STAGES = [
  { label: "Load weights", icon: "cpu" },
  { label: "Encode text", icon: "terminal" },
  { label: "Condition", icon: "layers" },
  { label: "Denoise", icon: "spark" },
  { label: "Decode", icon: "image" },
  { label: "Save media", icon: "download" },
];

const BASE_DEFAULTS = {
  width: 864,
  height: 480,
  duration: 5.2,
  fps: 24,
  steps: 20,
  cfg: 1,
  sampler: "res_multistep",
  scheduler: "simple",
  seed: 42,
  weight_dtype: "fp16",
  vram_budget_mb: 8192,
  ram_budget_mb: 7168,
  lora: "None",
  lora_strength: 1,
  lora_strength_clip: 0,
  denoise: 1,
  prefetch: true,
  pin_small_modules: true,
  verbose: false,
  fusion: false,
  fusion_steps: 4,
  ref_image_size: "match",
  sigma_video: 12,
  sigma_audio: 3,
};

const stored = loadStored();
const state = {
  bootstrap: null,
  engine: stored.engine || "h3",
  mode: stored.mode || "t2v",
  configs: stored.configs || {},
  modelSelections: stored.models || {},
  refs: [],
  submitting: false,
  clientId: makeClientId(),
  ws: null,
  wsRetry: null,
  jobs: new Map(),
  activeJobId: null,
  jobSequence: 0,
  logs: [],
  logRenderPending: false,
  resourceHistory: [],
  resources: null,
  libraries: { input: [], output: [] },
  filteredOutputs: [],
  filteredLibrary: [],
  outputFilter: "all",
  libraryKind: "input",
  librarySlot: null,
  preview: { tab: "output", item: null, liveUrl: null },
};

function loadStored() {
  try {
    return JSON.parse(localStorage.getItem("weellm-stream-console-v1") || "{}");
  } catch {
    return {};
  }
}

function saveStored() {
  try {
    localStorage.setItem("weellm-stream-console-v1", JSON.stringify({
      engine: state.engine,
      mode: state.mode,
      configs: state.configs,
      models: state.modelSelections,
    }));
  } catch {
    return;
  }
}

function makeClientId() {
  if (globalThis.crypto?.randomUUID) return globalThis.crypto.randomUUID();
  return `weellm-${Date.now()}-${Math.random().toString(36).slice(2)}`;
}

function icon(name, className = "") {
  return `<svg class="icon ${className}" aria-hidden="true"><use href="#i-${name}"/></svg>`;
}

function esc(value) {
  return String(value ?? "").replace(/[&<>"']/g, (char) => ({
    "&": "&amp;",
    "<": "&lt;",
    ">": "&gt;",
    '"': "&quot;",
    "'": "&#39;",
  })[char]);
}

function basename(value) {
  return String(value || "").split("/").pop().split("\\").pop();
}

function snapFrames(length) {
  return Math.max(5, 5 + 17 * Math.max(0, Math.round((Number(length) - 5) / 17)));
}

function mode() {
  return state.bootstrap?.modes.find((item) => item.id === state.mode);
}

function modelItem(category, name) {
  return state.bootstrap?.models[category]?.find((item) => item.name === name);
}

function getModeConfig(modeId = state.mode) {
  const current = state.configs[modeId] || {};
  const meta = state.bootstrap?.modes.find((item) => item.id === modeId);
  const defaults = meta?.defaults || {};
  return {
    ...BASE_DEFAULTS,
    width: defaults.width ?? BASE_DEFAULTS.width,
    height: defaults.height ?? BASE_DEFAULTS.height,
    steps: defaults.steps ?? BASE_DEFAULTS.steps,
    sampler: defaults.sampler ?? BASE_DEFAULTS.sampler,
    cfg: defaults.cfg ?? BASE_DEFAULTS.cfg,
    duration: defaults.length ? Number((defaults.length / 24).toFixed(2)) : 0,
    prompt: "",
    output_prefix: meta?.defaultPrefix || "",
    references: [],
    ...current,
  };
}

async function request(url, options = {}) {
  const response = await fetch(url, { credentials: "same-origin", ...options });
  let data = {};
  const contentType = response.headers.get("content-type") || "";
  if (contentType.includes("application/json")) {
    data = await response.json();
  } else if (response.status !== 204) {
    const text = await response.text();
    if (text) data = { message: text };
  }
  if (!response.ok) {
    const error = new Error(data.error || data.message || `Request failed (${response.status})`);
    error.status = response.status;
    error.data = data;
    throw error;
  }
  return data;
}

function toast(message, type = "info", timeout = 5200) {
  const element = document.createElement("div");
  element.className = `toast is-${type}`;
  element.innerHTML = `${icon(type === "success" ? "check" : type === "error" ? "alert" : "spark")}<span>${esc(message)}</span>`;
  $("#toastStack").append(element);
  setTimeout(() => element.remove(), timeout);
}

function setServerStatus(status, label) {
  const pill = $("#serverPill");
  pill.classList.remove("is-online", "is-offline", "is-busy");
  pill.classList.add(`is-${status}`);
  $("#serverPillText").textContent = label;
}

function setWsStatus(online, label) {
  $("#wsDot").classList.toggle("is-online", online);
  $("#wsDot").classList.toggle("is-offline", !online);
  $("#wsStatus").textContent = label || (online ? "WEBSOCKET CONNECTED" : "WEBSOCKET OFFLINE");
}

function timeLabel(value = new Date()) {
  return value.toLocaleTimeString([], { hour12: false, hour: "2-digit", minute: "2-digit", second: "2-digit" });
}

function addLog(message, level = "info", timestamp = new Date()) {
  const text = String(message ?? "").replace(/\s+$/, "");
  if (!text) return;
  state.logs.push({ message: text, level, timestamp });
  if (state.logs.length > 1500) state.logs.splice(0, state.logs.length - 1500);
  if (!logMatches(state.logs.at(-1))) return;
  if (state.logs.length === 1500 || state.logRenderPending) {
    scheduleLogRender();
    return;
  }
  const line = logLine(state.logs.at(-1));
  $("#logOutput").append(line);
  if ($("#logFollow").checked) $("#logOutput").scrollTop = $("#logOutput").scrollHeight;
  $("#logCount").textContent = state.logs.length;
}

function addLogs(entries = []) {
  for (const entry of entries) {
    if (!entry || typeof entry.m !== "string") continue;
    const raw = entry.m.replace(/\u001b\[[0-9;]*m/g, "");
    const match = raw.match(/^\[(ERROR|CRITICAL|WARNING|WARN|INFO|DEBUG|DETAIL)\]/i);
    const level = match ? (match[1].toUpperCase().startsWith("WARN") ? "warn" : match[1].toUpperCase() === "ERROR" || match[1].toUpperCase() === "CRITICAL" ? "error" : "info") : "info";
    addLog(raw.replace(/^\[[A-Z]+\]\s*/i, ""), level, entry.t ? new Date(entry.t) : new Date());
  }
  if (entries.length > 20) scheduleLogRender();
}

function logMatches(entry) {
  const filter = $("#logLevel")?.value || "all";
  const query = ($("#logSearch")?.value || "").toLowerCase().trim();
  return (filter === "all" || entry.level === filter) && (!query || entry.message.toLowerCase().includes(query));
}

function logLine(entry) {
  const line = document.createElement("div");
  line.className = `log-line is-${entry.level}`;
  line.innerHTML = `<span class="log-time">${esc(timeLabel(entry.timestamp))}</span><span class="log-level is-${entry.level}">${entry.level.toUpperCase()}</span><span class="log-message">${esc(entry.message)}</span>`;
  return line;
}

function scheduleLogRender() {
  if (state.logRenderPending) return;
  state.logRenderPending = true;
  requestAnimationFrame(() => {
    state.logRenderPending = false;
    renderLogs();
  });
}

function renderLogs() {
  const output = $("#logOutput");
  const fragment = document.createDocumentFragment();
  for (const entry of state.logs) if (logMatches(entry)) fragment.append(logLine(entry));
  output.replaceChildren(fragment);
  $("#logCount").textContent = state.logs.length;
  if ($("#logFollow").checked) output.scrollTop = output.scrollHeight;
}

function toggleLogs(force) {
  const collapsed = typeof force === "boolean" ? force : !$("#logPanel").classList.contains("is-collapsed");
  $("#logPanel").classList.toggle("is-collapsed", collapsed);
  $("#collapseLogsButton").setAttribute("aria-expanded", String(!collapsed));
  $("#collapseLogsButton").setAttribute("aria-label", collapsed ? "Expand logs" : "Collapse logs");
}

function renderStaticOptions() {
  const data = state.bootstrap;
  fillSelect("#samplerInput", data.samplers, "res_multistep");
  fillSelect("#schedulerInput", data.schedulers, "simple");
  fillSelect("#dtypeInput", data.weight_dtypes, "fp16");
  renderLoraOptions();
  renderPresets();
  renderAspects();
}

function fillSelect(selector, values, fallback = "") {
  const select = $(selector);
  select.replaceChildren();
  for (const value of values) {
    const option = document.createElement("option");
    option.value = value;
    option.textContent = value;
    select.append(option);
  }
  if (!values.includes(fallback) && values.length) fallback = values[0];
  select.value = fallback;
  syncThemedSelect(select);
  return fallback;
}

function enhanceSelect(select) {
  if (themedSelectStates.has(select)) return syncThemedSelect(select);
  const label = select.getAttribute("aria-label")
    || (select.id ? document.querySelector(`label[for="${select.id}"]`)?.textContent.trim() : "")
    || "Select option";
  select.parentElement?.querySelectorAll(":scope > .select-chevron").forEach((chevron) => chevron.remove());
  const wrap = document.createElement("div");
  wrap.className = "themed-select";
  const trigger = document.createElement("button");
  trigger.type = "button";
  trigger.className = "themed-select-trigger";
  trigger.setAttribute("aria-haspopup", "listbox");
  trigger.setAttribute("aria-expanded", "false");
  trigger.setAttribute("aria-label", label);
  trigger.innerHTML = `<span></span>${icon("chevron", "select-chevron")}`;
  const listId = `themed-options-${++themedOptionSequence}`;
  trigger.setAttribute("aria-controls", listId);
  const list = document.createElement("div");
  list.id = listId;
  list.className = "themed-select-options";
  list.setAttribute("role", "listbox");
  list.setAttribute("aria-label", label);
  list.hidden = true;
  select.parentNode.insertBefore(wrap, select);
  wrap.append(select, trigger, list);
  select.dataset.themedEnhanced = "true";
  select.tabIndex = -1;
  select.setAttribute("aria-hidden", "true");
  const state = { select, wrap, trigger, list, value: $("span", trigger), signature: "" };
  themedSelectStates.set(select, state);
  select.addEventListener("change", () => syncThemedSelect(select));
  trigger.addEventListener("click", () => toggleThemedSelect(select));
  trigger.addEventListener("keydown", (event) => handleThemedSelectKeydown(select, event));
  list.addEventListener("click", (event) => {
    const option = event.target.closest(".themed-option");
    if (option) chooseThemedOption(select, option);
  });
  list.addEventListener("mouseover", (event) => {
    const option = event.target.closest(".themed-option");
    if (option && !option.classList.contains("is-disabled")) focusThemedOption(state, option);
  });
  syncThemedSelect(select);
  return select;
}

function syncThemedSelect(select) {
  const state = themedSelectStates.get(select);
  if (!state) return;
  const signature = [...select.options].map((option) => `${option.value}\u0000${option.textContent}\u0000${option.disabled}`).join("\u0001");
  if (state.signature !== signature) {
    state.signature = signature;
    state.list.replaceChildren();
    [...select.options].forEach((option, index) => {
      const button = document.createElement("button");
      button.type = "button";
      button.id = `themed-option-${++themedOptionSequence}`;
      button.className = "themed-option";
      button.dataset.index = String(index);
      button.setAttribute("role", "option");
      button.setAttribute("aria-selected", String(option.selected));
      button.setAttribute("aria-disabled", String(option.disabled));
      button.classList.toggle("is-disabled", option.disabled);
      const label = document.createElement("span");
      label.textContent = option.textContent;
      button.append(label);
      button.title = option.textContent;
      state.list.append(button);
    });
  }
  state.trigger.disabled = select.disabled;
  state.value.textContent = select.selectedOptions[0]?.textContent || "Select…";
  $$(".themed-option", state.list).forEach((button, index) => {
    const active = index === select.selectedIndex;
    button.classList.toggle("is-active", active);
    button.setAttribute("aria-selected", String(active));
  });
}

function syncThemedSelects() {
  $$("select[data-themed-enhanced='true']").forEach(syncThemedSelect);
}

function openThemedSelect(select) {
  const state = themedSelectStates.get(select);
  if (!state || select.disabled) return;
  closeThemedSelects(select);
  state.list.hidden = false;
  state.list.scrollTop = 0;
  state.list.classList.remove("opens-up");
  state.trigger.setAttribute("aria-expanded", "true");
  const rect = state.trigger.getBoundingClientRect();
  const bounds = { top: 0, bottom: window.innerHeight };
  for (let ancestor = state.wrap.parentElement; ancestor; ancestor = ancestor.parentElement) {
    const overflowY = getComputedStyle(ancestor).overflowY;
    if (!["auto", "scroll", "hidden", "clip"].includes(overflowY)) continue;
    const ancestorRect = ancestor.getBoundingClientRect();
    if (!ancestorRect.height) continue;
    bounds.top = Math.max(bounds.top, ancestorRect.top);
    bounds.bottom = Math.min(bounds.bottom, ancestorRect.bottom);
  }
  const gap = 6;
  const spaceBelow = Math.max(0, bounds.bottom - rect.bottom - gap);
  const spaceAbove = Math.max(0, rect.top - bounds.top - gap);
  state.list.style.maxHeight = `${Math.min(360, Math.max(spaceBelow, spaceAbove))}px`;
  const height = state.list.offsetHeight;
  const opensUp = spaceBelow < height + gap && spaceAbove > spaceBelow;
  state.list.classList.toggle("opens-up", opensUp);
  const selected = $(".themed-option.is-active", state.list) || $(".themed-option:not(.is-disabled)", state.list);
  focusThemedOption(state, selected);
}

function closeThemedSelect(select) {
  const state = themedSelectStates.get(select);
  if (!state) return;
  state.list.hidden = true;
  state.list.classList.remove("opens-up");
  state.trigger.setAttribute("aria-expanded", "false");
  state.trigger.removeAttribute("aria-activedescendant");
  $$(".themed-option.is-focused", state.list).forEach((option) => option.classList.remove("is-focused"));
}

function closeThemedSelects(except = null) {
  $$(".themed-select-trigger[aria-expanded='true']").forEach((trigger) => {
    const select = trigger.closest(".themed-select")?.querySelector("select");
    if (select && select !== except) closeThemedSelect(select);
  });
}

function toggleThemedSelect(select) {
  const state = themedSelectStates.get(select);
  if (!state) return;
  if (state.list.hidden) openThemedSelect(select);
  else closeThemedSelect(select);
}

function focusThemedOption(state, option) {
  if (!option) return;
  $$(".themed-option", state.list).forEach((item) => item.classList.toggle("is-focused", item === option));
  state.trigger.setAttribute("aria-activedescendant", option.id);
  const top = option.offsetTop;
  const bottom = top + option.offsetHeight;
  if (top < state.list.scrollTop) state.list.scrollTop = top;
  else if (bottom > state.list.scrollTop + state.list.clientHeight) state.list.scrollTop = bottom - state.list.clientHeight;
}

function handleThemedSelectKeydown(select, event) {
  const state = themedSelectStates.get(select);
  if (!state) return;
  const options = $$(".themed-option:not(.is-disabled)", state.list);
  if (!options.length) return;
  if (["ArrowDown", "ArrowUp", "Home", "End"].includes(event.key)) {
    event.preventDefault();
    if (state.list.hidden) openThemedSelect(select);
    const current = options.indexOf($(".themed-option.is-focused", state.list));
    let next;
    if (event.key === "Home") next = options[0];
    else if (event.key === "End") next = options.at(-1);
    else {
      const delta = event.key === "ArrowDown" ? 1 : -1;
      next = options[(current + delta + options.length) % options.length];
    }
    focusThemedOption(state, next);
  } else if (["Enter", " "].includes(event.key)) {
    event.preventDefault();
    if (state.list.hidden) openThemedSelect(select);
    else $(".themed-option.is-focused", state.list)?.click();
  } else if (event.key === "Escape") {
    event.preventDefault();
    closeThemedSelect(select);
  } else if (event.key === "Tab") {
    closeThemedSelect(select);
  }
}

function chooseThemedOption(select, option) {
  const nativeOption = select.options[Number(option.dataset.index)];
  if (!nativeOption || nativeOption.disabled) return;
  select.value = nativeOption.value;
  select.dispatchEvent(new Event("input", { bubbles: true }));
  select.dispatchEvent(new Event("change", { bubbles: true }));
  syncThemedSelect(select);
  closeThemedSelect(select);
  themedSelectStates.get(select)?.trigger.focus();
}

function renderLoraOptions() {
  const select = $("#loraInput");
  select.replaceChildren();
  const none = document.createElement("option");
  none.value = "None";
  none.textContent = "None";
  select.append(none);
  for (const item of state.bootstrap.models.loras.filter((entry) => entry.available)) {
    const option = document.createElement("option");
    option.value = item.name;
    option.textContent = item.name;
    select.append(option);
  }
  syncThemedSelect(select);
}

function renderPresets() {
  const row = $("#presetRow");
  row.replaceChildren();
  for (const preset of state.bootstrap.presets) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "preset-chip";
    button.dataset.preset = preset.id;
    button.textContent = preset.label;
    row.append(button);
  }
}

function renderAspects() {
  const row = $("#aspectRow");
  row.replaceChildren();
  for (const aspect of state.bootstrap.aspects) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "aspect-button";
    button.dataset.aspect = aspect.id;
    button.textContent = aspect.id;
    button.title = aspect.label;
    row.append(button);
  }
  updateAspectState();
}

function renderModes() {
  closeModeMenu();
  const list = $("#modeOptions");
  list.replaceChildren();
  const modes = state.bootstrap.modes.filter((item) => item.engine === state.engine);
  if (!modes.length) return;
  if (!modes.some((item) => item.id === state.mode)) state.mode = modes[0].id;
  for (const item of modes) {
    const option = document.createElement("button");
    option.type = "button";
    option.id = `mode-option-${item.id}`;
    option.className = "mode-option";
    option.dataset.mode = item.id;
    option.setAttribute("role", "option");
    option.setAttribute("aria-selected", String(item.id === state.mode));
    option.classList.toggle("is-active", item.id === state.mode);
    option.classList.toggle("is-unavailable", !item.available);
    option.innerHTML = `<span>${esc(item.label)}</span><small>${item.available ? "READY" : "MISSING"}</small>`;
    list.append(option);
  }
  syncModeSelect();
}

function syncModeSelect() {
  const meta = mode();
  if (!meta) return;
  $("#modeSelectValue").textContent = meta.label;
  $("#modeSelect").classList.toggle("is-unavailable", !meta.available);
  $("#modeSelect").title = meta.available ? meta.description : `Unavailable. Missing: ${meta.missing.join(", ")}`;
  $$(".mode-option").forEach((option) => {
    const active = option.dataset.mode === state.mode;
    option.classList.toggle("is-active", active);
    option.setAttribute("aria-selected", String(active));
  });
}

function openModeMenu() {
  const list = $("#modeOptions");
  list.hidden = false;
  $("#modeSelect").setAttribute("aria-expanded", "true");
  const active = $(".mode-option.is-active") || $(".mode-option");
  focusModeOption(active);
  active?.scrollIntoView({ block: "nearest" });
}

function closeModeMenu() {
  $("#modeOptions").hidden = true;
  $("#modeSelect").setAttribute("aria-expanded", "false");
  $("#modeSelect").removeAttribute("aria-activedescendant");
  $$(".mode-option.is-focused").forEach((option) => option.classList.remove("is-focused"));
}

function toggleModeMenu() {
  if ($("#modeOptions").hidden) openModeMenu();
  else closeModeMenu();
}

function focusModeOption(option) {
  if (!option) return;
  $$(".mode-option").forEach((item) => item.classList.toggle("is-focused", item === option));
  $("#modeSelect").setAttribute("aria-activedescendant", option.id);
}

function handleModeMenuKeydown(event) {
  const options = $$(".mode-option");
  if (!options.length) return;
  if (["ArrowDown", "ArrowUp", "Home", "End"].includes(event.key)) {
    event.preventDefault();
    if ($("#modeOptions").hidden) openModeMenu();
    const current = options.indexOf($(".mode-option.is-focused"));
    let next;
    if (event.key === "Home") next = options[0];
    else if (event.key === "End") next = options.at(-1);
    else {
      const delta = event.key === "ArrowDown" ? 1 : -1;
      next = options[(current + delta + options.length) % options.length];
    }
    focusModeOption(next);
    next.scrollIntoView({ block: "nearest" });
  } else if (["Enter", " "].includes(event.key)) {
    event.preventDefault();
    if ($("#modeOptions").hidden) openModeMenu();
    else $(".mode-option.is-focused")?.click();
  } else if (event.key === "Escape") {
    event.preventDefault();
    closeModeMenu();
  } else if (event.key === "Tab") {
    closeModeMenu();
  }
}

function setEngine(engine) {
  if (state.engine === engine) return;
  state.engine = engine;
  const previousMode = state.mode;
  state.mode = state.bootstrap.modes.find((item) => item.engine === engine && item.id === previousMode)?.id
    || state.bootstrap.modes.find((item) => item.engine === engine)?.id;
  renderModes();
  applyMode();
  saveStored();
}

function setMode(modeId) {
  state.mode = modeId;
  applyMode();
  saveStored();
}

function applyMode() {
  const meta = mode();
  if (!meta) return;
  const config = getModeConfig();
  state.configs[state.mode] = config;
  state.refs = (config.references || []).filter(Boolean).slice(0, meta.inputs.length);
  $$(".segment[data-engine]").forEach((button) => button.classList.toggle("is-active", button.dataset.engine === state.engine));
  syncModeSelect();
  $("#modeDescription").textContent = meta.description;
  $("#stageTitle").textContent = meta.label;
  $("#inputPanel").hidden = meta.inputs.length === 0;
  const video = meta.engine === "h3";
  $$(".video-only").forEach((element) => element.classList.toggle("hidden", !video));
  $("#promptInput").value = config.prompt || "";
  $("#promptCount").textContent = `${($("#promptInput").value.length / 1000).toFixed($("#promptInput").value.length >= 1000 ? 1 : 0)} / 12k`;
  $("#widthInput").value = config.width;
  $("#heightInput").value = config.height;
  $("#durationInput").value = config.duration;
  $("#fpsInput").value = config.fps;
  $("#stepsInput").value = config.steps;
  $("#cfgInput").value = config.cfg;
  $("#samplerInput").value = config.sampler;
  $("#schedulerInput").value = config.scheduler;
  $("#seedInput").value = config.seed;
  $("#fusionToggle").checked = Boolean(config.fusion);
  $("#fusionStepsInput").value = String(config.fusion_steps);
  $("#dtypeInput").value = config.weight_dtype;
  $("#vramInput").value = config.vram_budget_mb;
  $("#ramInput").value = config.ram_budget_mb;
  $("#loraInput").value = config.lora;
  $("#loraStrengthInput").value = config.lora_strength;
  $("#denoiseInput").value = config.denoise;
  $("#prefetchToggle").checked = Boolean(config.prefetch);
  $("#pinToggle").checked = Boolean(config.pin_small_modules);
  $("#verboseToggle").checked = Boolean(config.verbose);
  $("#outputPrefixInput").value = config.output_prefix;
  syncThemedSelects();
  renderModelFields();
  renderReferenceInputs();
  updateFrameReadout();
  updateFusionUI();
  updateAspectState();
  updateAvailability();
  renderManifest();
  renderPreview();
}

function renderModelFields() {
  const root = $("#modelFields");
  root.replaceChildren();
  const specs = MODEL_SPECS[state.engine];
  const selections = state.modelSelections[state.engine] ||= {};
  for (const spec of specs) {
    const items = state.bootstrap.models[spec.category];
    const storedName = selections[spec.key];
    const preferred = PREFERRED[state.engine][spec.key];
    const selected = items.find((item) => item.name === storedName)
      || items.find((item) => item.name === preferred)
      || items.find((item) => item.available)
      || items[0];
    selections[spec.key] = selected?.name || "";
    const field = document.createElement("div");
    field.className = "model-field";
    field.innerHTML = `
      <div class="model-field-head">
        <span class="model-field-title">${icon(spec.icon)}${esc(spec.label)}</span>
        <span class="model-state ${selected?.available ? "" : "is-missing"}">${selected?.available ? "READY" : "MISSING"}</span>
      </div>
      <div class="select-wrap">
        <select data-model-key="${spec.key}" aria-label="${esc(spec.label)} model">
          ${items.map((item) => `<option value="${esc(item.name)}" ${item.available ? "" : "disabled"}>${esc(item.name)}</option>`).join("")}
        </select>
        ${icon("chevron", "select-chevron")}
      </div>`;
    const select = $("select", field);
    if (selected) select.value = selected.name;
    enhanceSelect(select);
    root.append(field);
  }
  saveStored();
}

function selectedModels() {
  const models = {};
  const selections = state.modelSelections[state.engine] || {};
  for (const spec of MODEL_SPECS[state.engine]) models[spec.key] = selections[spec.key] || "";
  return models;
}

function missingModels() {
  const selections = state.modelSelections[state.engine] || {};
  return MODEL_SPECS[state.engine].filter((spec) => !modelItem(spec.category, selections[spec.key])?.available);
}

function updateAvailability() {
  const meta = mode();
  if (!meta) return;
  const missing = missingModels();
  const unavailable = !meta.available || missing.length > 0;
  $("#generateButton").disabled = unavailable || state.submitting;
  $("#queueButton").disabled = unavailable || state.submitting;
  $("#generateButton span").textContent = state.submitting ? "Submitting" : !meta.available ? "Unavailable" : missing.length ? "Models required" : "Generate";
  $("#generateButton").title = !meta.available ? `Missing: ${meta.missing.join(", ")}` : missing.length ? `Missing models: ${missing.map((item) => item.label).join(", ")}` : "Submit to the ComfyUI queue";
  const alert = $("#modeAlert");
  alert.classList.toggle("hidden", meta.available);
  if (!meta.available) alert.innerHTML = `${icon("alert")}<span>This pipeline needs: <strong>${esc(meta.missing.join(", "))}</strong>. Install the custom nodes or LoRAs to enable it.</span>`;
}

function setSubmitting(value) {
  state.submitting = value;
  updateAvailability();
}

function inputReferenceKey(item) {
  const name = item?.filename || item?.name || "";
  const subfolder = String(item?.subfolder || "").replace(/\\/g, "/").replace(/^\/+|\/+$/g, "");
  return subfolder ? `${subfolder}/${name}` : name;
}

function inputReferenceImages() {
  const seen = new Set();
  return (state.libraries.input || [])
    .filter((item) => item.kind === "image" && /\.(png|jpe?g|webp)$/i.test(item.filename || item.name || ""))
    .filter((item) => {
      const key = inputReferenceKey(item);
      if (!key || seen.has(key)) return false;
      seen.add(key);
      return true;
    })
    .sort((a, b) => inputReferenceKey(a).localeCompare(inputReferenceKey(b), undefined, { numeric: true }));
}

function renderReferenceInputs() {
  const root = $("#referenceInputs");
  root.replaceChildren();
  const meta = mode();
  if (!meta.inputs.length) {
    root.innerHTML = `<div class="reference-empty">${icon("image")}No references needed for text-to-video.</div>`;
    return;
  }
  const list = document.createElement("div");
  list.className = "reference-list";
  meta.inputs.forEach((slot, index) => {
    const item = state.refs[index];
    const images = inputReferenceImages();
    if (item && !images.some((candidate) => inputReferenceKey(candidate) === inputReferenceKey(item))) images.unshift(item);
    const id = `refFile-${slot.key}`;
    const zone = document.createElement("div");
    zone.className = `dropzone ${item ? "has-image" : ""}`;
    zone.dataset.slot = String(index);
    zone.tabIndex = 0;
    zone.setAttribute("role", "button");
    zone.setAttribute("aria-label", `${slot.label}: ${item ? item.name : "choose or drop an image"}`);
    zone.innerHTML = `
      <input id="${id}" type="file" accept="image/png,image/jpeg,image/webp">
      <div class="dropzone-thumb">${item ? `<img src="${esc(item.url)}" alt="">` : icon("upload")}</div>
      <div class="dropzone-copy"><strong>${esc(slot.label)}${slot.required ? " *" : " <span class=\"muted-icon\">/ optional</span>"}</strong><span>${item ? esc(item.name) : "Click or drop PNG, JPG, WebP"}</span></div>
      <div class="dropzone-actions">
        <button class="icon-button" type="button" data-library-slot="${index}" aria-label="Browse ${esc(slot.label)}">${icon("folder")}</button>
        ${item ? `<button class="icon-button" type="button" data-remove-ref="${index}" aria-label="Remove ${esc(slot.label)}">${icon("close")}</button>` : ""}
      </div>`;
    const picker = document.createElement("div");
    picker.className = "reference-picker";
    const select = document.createElement("select");
    select.id = `refSelect-${slot.key}`;
    select.setAttribute("aria-label", `${slot.label} image from ComfyUI input`);
    const placeholder = document.createElement("option");
    placeholder.value = "";
    placeholder.textContent = images.length ? "Select from ComfyUI input…" : "No input images found";
    select.append(placeholder);
    for (const candidate of images) {
      const option = document.createElement("option");
      option.value = inputReferenceKey(candidate);
      option.textContent = option.value;
      select.append(option);
    }
    select.value = item ? inputReferenceKey(item) : "";
    picker.append(select);
    enhanceSelect(select);
    select.addEventListener("change", () => {
      if (!select.value) {
        removeReference(index);
        return;
      }
      const selected = images.find((candidate) => inputReferenceKey(candidate) === select.value);
      if (selected) setReference(index, selected);
    });
    picker.addEventListener("click", (event) => event.stopPropagation());
    zone.append(picker);
    const input = $(`#${id}`, zone);
    input.addEventListener("change", () => {
      if (input.files?.[0]) uploadReference(index, input.files[0]);
      input.value = "";
    });
    zone.addEventListener("click", (event) => {
      if (event.target.closest("button")) return;
      input.click();
    });
    zone.addEventListener("keydown", (event) => {
      if (event.target !== zone) return;
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        input.click();
      }
    });
    ["dragenter", "dragover"].forEach((name) => zone.addEventListener(name, (event) => {
      event.preventDefault();
      zone.classList.add("is-dragover");
    }));
    ["dragleave", "drop"].forEach((name) => zone.addEventListener(name, (event) => {
      event.preventDefault();
      zone.classList.remove("is-dragover");
    }));
    zone.addEventListener("drop", (event) => {
      const file = event.dataTransfer?.files?.[0];
      if (file) uploadReference(index, file);
    });
    list.append(zone);
  });
  root.append(list);
}

async function uploadReference(index, file) {
  if (!/^image\/(png|jpeg|webp)$/.test(file.type)) {
    toast("References must be PNG, JPEG or WebP images.", "error");
    return;
  }
  if (file.size > 25 * 1024 * 1024) {
    toast("Reference images must be 25 MB or smaller.", "error");
    return;
  }
  addLog(`Uploading reference: ${file.name}`, "info");
  const form = new FormData();
  form.append("image", file);
  form.append("type", "input");
  form.append("subfolder", "weellm-stream");
  try {
    const result = await request("/upload/image", { method: "POST", body: form });
    const name = result.name || file.name;
    const subfolder = result.subfolder || "weellm-stream";
    const query = new URLSearchParams({ filename: name, subfolder, type: "input" });
    const item = { name, filename: name, subfolder, url: `/view?${query}`, type: "input", kind: "image" };
    state.libraries.input = [item, ...(state.libraries.input || []).filter((entry) => inputReferenceKey(entry) !== inputReferenceKey(item))];
    setReference(index, item);
    toast("Reference uploaded.", "success", 2600);
  } catch (error) {
    addLog(`Reference upload failed: ${error.message}`, "error");
    toast(error.message, "error");
  }
}

function setReference(index, item) {
  const refs = state.refs.filter(Boolean);
  if (index > 0 && !refs[index - 1]) {
    toast("Fill earlier reference slots first.", "error");
    return;
  }
  refs[index] = { ...item, name: item.name || item.filename };
  state.refs = refs.slice(0, mode().inputs.length);
  persistForm();
  renderReferenceInputs();
  setPreviewTab("input");
  renderManifest();
}

function removeReference(index) {
  state.refs = state.refs.filter((_, refIndex) => refIndex !== index && state.refs[refIndex]);
  persistForm();
  renderReferenceInputs();
  renderPreview();
  renderManifest();
}

function currentReferences() {
  return mode()?.inputs.map((_, index) => state.refs[index]).filter(Boolean) || [];
}

function readForm() {
  const number = (selector, fallback) => {
    const value = Number($(selector).value);
    return Number.isFinite(value) ? value : fallback;
  };
  return {
    prompt: $("#promptInput").value,
    width: Math.trunc(number("#widthInput", 0)),
    height: Math.trunc(number("#heightInput", 0)),
    duration: number("#durationInput", 0),
    fps: Math.trunc(number("#fpsInput", 24)),
    steps: Math.trunc(number("#stepsInput", 20)),
    cfg: number("#cfgInput", 1),
    sampler: $("#samplerInput").value,
    scheduler: $("#schedulerInput").value,
    seed: Math.trunc(number("#seedInput", 42)),
    weight_dtype: $("#dtypeInput").value,
    vram_budget_mb: Math.trunc(number("#vramInput", 8192)),
    ram_budget_mb: Math.trunc(number("#ramInput", 7168)),
    lora: $("#loraInput").value,
    lora_strength: number("#loraStrengthInput", 1),
    lora_strength_clip: 0,
    denoise: number("#denoiseInput", 1),
    prefetch: $("#prefetchToggle").checked,
    pin_small_modules: $("#pinToggle").checked,
    verbose: $("#verboseToggle").checked,
    output_prefix: $("#outputPrefixInput").value.trim(),
    fusion: $("#fusionToggle").checked,
    fusion_steps: Number($("#fusionStepsInput").value),
    ref_image_size: "match",
    sigma_video: 12,
    sigma_audio: 3,
    references: currentReferences(),
  };
}

function persistForm() {
  if (!mode()) return;
  state.configs[state.mode] = readForm();
  saveStored();
}

function updateFrameReadout() {
  if (mode()?.engine !== "h3") {
    $("#frameReadout").textContent = "";
    return;
  }
  const frames = snapFrames(Number($("#durationInput").value) * Number($("#fpsInput").value));
  $("#frameReadout").innerHTML = `<span>${frames} frames</span><span>${(frames / Number($("#fpsInput").value)).toFixed(2)} sec</span><span>H3 aligned</span>`;
}

function updateAspectState() {
  const width = Number($("#widthInput").value);
  const height = Number($("#heightInput").value);
  $$(".aspect-button").forEach((button) => {
    const aspect = state.bootstrap.aspects.find((item) => item.id === button.dataset.aspect);
    button.classList.toggle("is-active", width > 0 && height > 0 && Math.abs(width / height - aspect.ratio) < 0.025);
  });
}

function applyAspect(id) {
  const sizes = {
    "16:9": [864, 480],
    "9:16": [480, 864],
    "1:1": [768, 768],
    "4:3": [832, 624],
    "3:4": [624, 832],
    "21:9": [960, 416],
  };
  const size = sizes[id];
  if (!size) return;
  $("#widthInput").value = size[0];
  $("#heightInput").value = size[1];
  updateAspectState();
  persistForm();
  renderManifest();
}

function updateFusionUI() {
  const enabled = state.mode === "ref2v";
  $("#fusionField").classList.toggle("hidden", !enabled);
  $("#fusionToggle").disabled = !enabled;
  $("#fusionStepsInput").disabled = !enabled || !$("#fusionToggle").checked;
  syncThemedSelect($("#fusionStepsInput"));
  if (enabled && $("#fusionToggle").checked) {
    $("#stepsInput").value = $("#fusionStepsInput").value;
    $("#samplerInput").value = "euler";
    syncThemedSelect($("#samplerInput"));
  }
}

function renderManifest() {
  const config = getModeConfig();
  const models = selectedModels();
  const frames = mode()?.engine === "h3" ? snapFrames(config.duration * config.fps) : 0;
  const resolution = config.width && config.height ? `${config.width} × ${config.height}` : "Auto from input";
  const rows = [
    ["Pipeline", mode()?.short || "—"],
    ["Engine", state.engine === "h3" ? "H3 Video" : "H3 Image"],
    ["Resolution", resolution],
    ["Frames", frames ? String(frames) : "—"],
    ["DiT", basename(models.dit) || "Not selected"],
    ["Text encoder", basename(models.clip) || "Not selected"],
    ["Sampler", config.sampler],
    ["Seed", config.seed],
    ["References", String(currentReferences().length)],
  ];
  $("#manifest").innerHTML = rows.map(([key, value]) => `<div><dt>${esc(key)}</dt><dd title="${esc(value)}">${esc(value)}</dd></div>`).join("");
}

function mediaUrl(item) {
  if (item.url) return item.url;
  return `/view?${new URLSearchParams({ filename: item.filename || item.name, subfolder: item.subfolder || "", type: item.type || "output" })}`;
}

function mediaMarkup(item) {
  if (item.kind === "video") return `<video src="${esc(mediaUrl(item))}" controls playsinline preload="metadata"></video>`;
  return `<img src="${esc(mediaUrl(item))}" alt="${esc(item.filename || item.name)}">`;
}

function setOutputItem(item) {
  if (state.preview.liveUrl) {
    URL.revokeObjectURL(state.preview.liveUrl);
    state.preview.liveUrl = null;
  }
  state.preview.item = item;
}

function renderPreview() {
  const refs = currentReferences();
  const output = state.preview.item;
  const tab = state.preview.tab;
  const idle = $("#idleState");
  const media = $("#mediaLayer");
  const compare = $("#compareLayer");
  const canCompare = Boolean(output?.kind === "image" && refs[0]?.kind !== "video");
  $("#compareTab").disabled = !canCompare;
  if (tab === "compare" && !canCompare) state.preview.tab = "output";
  const activeTab = state.preview.tab;
  $$("[data-preview]").forEach((button) => {
    const active = button.dataset.preview === activeTab;
    button.classList.toggle("is-active", active);
    button.setAttribute("aria-selected", String(active));
  });
  idle.hidden = true;
  media.hidden = true;
  compare.hidden = true;
  if (activeTab === "compare" && canCompare) {
    compare.hidden = false;
    $("#compareBase").src = mediaUrl(output);
    $("#compareInput").src = mediaUrl(refs[0]);
    $("#previewMeta").innerHTML = `<span>COMPARE</span><span>${esc(refs[0].name)}</span><span>${esc(output.filename || output.name)}</span>`;
    $("#previewBadge").textContent = "COMPARE";
  } else if (activeTab === "input" && refs.length) {
    media.hidden = false;
    media.innerHTML = `<div class="input-mosaic ${refs.length === 1 ? "single" : ""}">${refs.map((item) => `<figure>${mediaMarkup(item)}<figcaption>${esc(item.name)}</figcaption></figure>`).join("")}</div>`;
    $("#previewMeta").innerHTML = `<span>INPUT REFERENCES</span><span>${refs.length} image${refs.length === 1 ? "" : "s"}</span><span>${esc(refs[0].name)}</span>`;
    $("#previewBadge").textContent = "INPUT";
  } else if (activeTab === "output" && output) {
    media.hidden = false;
    media.innerHTML = mediaMarkup(output);
    $("#previewMeta").innerHTML = `<span>${output.kind === "video" ? "VIDEO OUTPUT" : "IMAGE OUTPUT"}</span><span>${esc(output.filename || output.name)}</span><span>${formatBytes(output.size)}</span>`;
    $("#previewBadge").textContent = "OUTPUT";
  } else if (activeTab === "output" && state.preview.liveUrl) {
    media.hidden = false;
    media.innerHTML = `<img src="${state.preview.liveUrl}" alt="Live generation preview">`;
    $("#previewMeta").innerHTML = "<span>LIVE PREVIEW</span><span>Streaming sampler</span><span>Transient frame</span>";
    $("#previewBadge").textContent = "LIVE";
  } else {
    idle.hidden = false;
    $("#previewMeta").innerHTML = activeTab === "input" ? "<span>NO INPUT</span><span>—</span><span>—</span>" : "<span>NO OUTPUT</span><span>—</span><span>—</span>";
    $("#previewBadge").textContent = "READY";
  }
  $("#liveIndicator").hidden = !state.preview.liveUrl || activeTab !== "output";
  const showOutput = Boolean(output);
  $("#downloadOutputButton").hidden = !showOutput;
  $("#openOutputButton").hidden = !showOutput;
  if (showOutput) {
    const url = mediaUrl(output);
    $("#downloadOutputButton").href = url;
    $("#downloadOutputButton").download = output.filename || output.name || "weellm-output";
    $("#openOutputButton").href = url;
  }
}

function setPreviewTab(tab) {
  if (tab === "compare" && $("#compareTab").disabled) return;
  state.preview.tab = tab;
  renderPreview();
}

function clearLivePreview() {
  if (state.preview.liveUrl) URL.revokeObjectURL(state.preview.liveUrl);
  state.preview.liveUrl = null;
}

function handleBinary(buffer) {
  if (!state.activeJobId) return;
  const job = state.jobs.get(state.activeJobId);
  if (!job || !["queued", "running"].includes(job.state)) return;
  const view = new DataView(buffer);
  if (buffer.byteLength < 8) return;
  const event = view.getUint32(0, false);
  let blob = null;
  if (event === 2 && buffer.byteLength >= 9) {
    const type = view.getUint32(4, false) === 1 ? "image/jpeg" : "image/png";
    blob = new Blob([buffer.slice(8)], { type });
  } else if (event === 4 && buffer.byteLength >= 12) {
    const metadataLength = view.getUint32(4, false);
    if (8 + metadataLength >= buffer.byteLength) return;
    try {
      const metadata = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 8, metadataLength)));
      if (metadata.prompt_id && metadata.prompt_id !== state.activeJobId) return;
    } catch {
      return;
    }
    blob = new Blob([buffer.slice(8 + metadataLength)], { type: "image/png" });
  }
  if (!blob) return;
  clearLivePreview();
  state.preview.liveUrl = URL.createObjectURL(blob);
  state.preview.tab = "output";
  renderPreview();
}

function renderStageList(job = state.jobs.get(state.activeJobId)) {
  const root = $("#stageList");
  root.replaceChildren();
  STAGES.forEach((stage, index) => {
    const status = job?.stages[index] || "idle";
    const element = document.createElement("div");
    element.className = `stage-item is-${status}`;
    element.innerHTML = `${icon(status === "done" ? "check" : status === "error" ? "alert" : stage.icon)}<strong>${stage.label}</strong><small>${status === "done" ? "Complete" : status === "active" ? "Running" : status === "error" ? "Failed" : "Standby"}</small>`;
    root.append(element);
  });
}

function resetStages() {
  return STAGES.map(() => "idle");
}

function renderActiveJob() {
  const job = state.jobs.get(state.activeJobId);
  const pill = $("#jobStatusPill");
  pill.className = "status-pill";
  if (!job) {
    pill.innerHTML = `${icon("clock")}<span>IDLE</span>`;
    $("#progressPercent").textContent = "0%";
    $("#progressStep").textContent = "STANDBY";
    $("#masterProgressFill").style.width = "0%";
    $("#masterProgress").setAttribute("aria-valuenow", "0");
    $("#currentNodeText").textContent = "Waiting for a queued prompt";
    $("#etaText").textContent = "ETA —";
    renderStageList(null);
    return;
  }
  const labels = { queued: "QUEUED", running: "RUNNING", success: "COMPLETE", error: "FAILED", interrupted: "STOPPED" };
  pill.classList.add(`is-${job.state === "success" ? "success" : job.state === "error" ? "error" : job.state === "queued" ? "queued" : "running"}`);
  pill.innerHTML = `${icon(job.state === "success" ? "check" : job.state === "error" ? "alert" : job.state === "running" ? "spark" : "clock")}<span>${labels[job.state] || job.state.toUpperCase()}</span>`;
  const progress = Math.round(job.progress || 0);
  $("#progressPercent").textContent = `${progress}%`;
  $("#progressStep").textContent = job.state === "success" ? "SAVED" : job.state === "queued" ? "IN QUEUE" : job.state === "running" ? "PROCESSING" : labels[job.state];
  $("#masterProgressFill").style.width = `${progress}%`;
  $("#masterProgress").setAttribute("aria-valuenow", String(progress));
  $("#currentNodeText").textContent = job.error || job.currentNode || "Waiting for the server to begin execution";
  $("#etaText").textContent = job.state === "running" ? formatEta(job) : job.state === "success" ? "Done" : "ETA —";
  renderStageList(job);
}

function renderQueue() {
  const root = $("#queueList");
  const jobs = [...state.jobs.values()].reverse();
  $("#queueCount").textContent = jobs.length;
  if (!jobs.length) {
    root.innerHTML = `<div class="queue-empty">No jobs in this session.</div>`;
  } else {
    root.innerHTML = jobs.map((job) => `
      <button class="queue-item is-${job.state} ${job.id === state.activeJobId ? "is-active" : ""}" type="button" data-job-id="${esc(job.id)}">
        <span class="queue-icon">${icon(job.state === "success" ? "check" : job.state === "error" ? "alert" : job.state === "interrupted" ? "stop" : job.state === "running" ? "spark" : "clock")}</span>
        <span class="queue-copy"><strong>${esc(job.label)}</strong><span>${esc(job.id.slice(0, 8))} · ${esc(timeLabel(job.created))}</span></span>
        <span class="queue-progress">${job.state === "success" ? "DONE" : `${Math.round(job.progress || 0)}%`}</span>
      </button>`).join("");
  }
  const active = state.jobs.get(state.activeJobId);
  $("#cancelJobButton").classList.toggle("hidden", !active || !["queued", "running"].includes(active.state));
}

function formatEta(job) {
  if (!job.started || !job.progress || job.progress < 1) return "ETA —";
  const elapsed = (Date.now() - job.started.getTime()) / 1000;
  const remaining = elapsed * (100 - job.progress) / job.progress;
  if (!Number.isFinite(remaining)) return "ETA —";
  if (remaining < 60) return `ETA ${Math.max(1, Math.round(remaining))}s`;
  return `ETA ${Math.ceil(remaining / 60)}m`;
}

function stageForClass(classType) {
  if (/Save(Image|Video)|Preview(Image|Video)/.test(classType)) return 5;
  if (/VAEDecode|CreateVideo|VideoCombine|MiniMaxH3Image.*Condition/.test(classType)) return 4;
  if (/KSampler|Sampler|Noise|Guider|BasicScheduler|SigmaShift/.test(classType)) return 3;
  if (/Condition|CLIPTextEncode|LoadImage|ReferenceToVideo|ImageToVideo/.test(classType)) return 2;
  if (/CLIP|DualCLIP|UNETLoader|VAELoader|LoraLoader|WeeLLM.*Pipeline/.test(classType)) return classType.includes("CLIP") && !classType.includes("Loader") ? 1 : 0;
  return 0;
}

function markNode(job, nodeId, stateName = "active") {
  if (!job) return;
  const classType = job.labels[nodeId] || "Node";
  const index = stageForClass(classType);
  if (stateName === "active") {
    for (let stage = 0; stage < index; stage += 1) job.stages[stage] = "done";
    job.stages[index] = "active";
    job.currentNode = `${classType} · ${nodeId}`;
  } else {
    job.stages[index] = "done";
  }
  if (job.id === state.activeJobId) renderActiveJob();
}

function jobForPrompt(promptId) {
  return state.jobs.get(promptId);
}

async function submitRun(activate = true) {
  if (state.submitting) return;
  const meta = mode();
  if (!meta) return;
  const missing = missingModels();
  if (!meta.available) {
    toast(`This mode is unavailable. Missing: ${meta.missing.join(", ")}`, "error", 7000);
    return;
  }
  if (missing.length) {
    toast(`Select available models for: ${missing.map((item) => item.label).join(", ")}.`, "error");
    return;
  }
  if (state.refs.some((item, index) => !item && state.refs.slice(index + 1).some(Boolean))) {
    toast("Fill reference slots in order without gaps.", "error");
    return;
  }
  const config = readForm();
  if (!config.prompt.trim()) {
    toast("Enter a prompt before generating.", "error");
    $("#promptInput").focus();
    return;
  }
  for (const [index, slot] of meta.inputs.entries()) {
    if (slot.required && !config.references[index]) {
      toast(`Add the ${slot.label.toLowerCase()} image.`, "error");
      return;
    }
  }
  persistForm();
  setSubmitting(true);
  addLog(`Building ${meta.label} workflow…`, "info");
  try {
    const built = await request("/weellm/stream/prompt", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ...config, mode: state.mode, models: selectedModels() }),
    });
    for (const warning of built.warnings || []) addLog(warning, "warn");
    const queued = await request("/prompt", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ prompt: built.prompt, client_id: state.clientId }),
    });
    const id = queued.prompt_id;
    const job = {
      id,
      number: queued.number,
      label: meta.label,
      mode: state.mode,
      promptText: config.prompt,
      config,
      models: selectedModels(),
      labels: built.node_labels || {},
      effective: built.effective || {},
      state: "queued",
      progress: 0,
      stages: resetStages(),
      currentNode: "Waiting for an execution slot",
      created: new Date(),
      started: null,
      error: null,
      outputs: [],
      finishing: false,
    };
    state.jobs.set(id, job);
    if (activate || !state.activeJobId) {
      state.activeJobId = id;
      setOutputItem(null);
      state.preview.tab = "output";
      renderPreview();
      renderActiveJob();
    }
    renderQueue();
    renderManifest();
    addLog(`Queued ${meta.label} · ${id}`, "info");
    toast(`Queued ${meta.label}.`, "success", 2800);
    fetchNativeQueue();
  } catch (error) {
    addLog(`Submission failed: ${error.message}`, "error");
    toast(error.message, "error", 7500);
  } finally {
    setSubmitting(false);
  }
}

function connectWebSocket() {
  if (state.ws && [WebSocket.OPEN, WebSocket.CONNECTING].includes(state.ws.readyState)) return;
  clearTimeout(state.wsRetry);
  const protocol = location.protocol === "https:" ? "wss:" : "ws:";
  const socket = new WebSocket(`${protocol}//${location.host}/ws?clientId=${encodeURIComponent(state.clientId)}`);
  state.ws = socket;
  socket.binaryType = "arraybuffer";
  socket.addEventListener("open", () => {
    setServerStatus("online", "SERVER ONLINE");
    setWsStatus(true);
    request("/internal/logs/subscribe", {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ clientId: state.clientId, enabled: true }),
    }).catch(() => {});
    addLog("ComfyUI event stream connected.", "success");
    fetchNativeQueue();
  });
  socket.addEventListener("message", (event) => {
    if (typeof event.data === "string") {
      try {
        handleSocketEvent(JSON.parse(event.data));
      } catch (error) {
        addLog(`Malformed server event: ${error.message}`, "error");
      }
    } else {
      handleBinary(event.data);
    }
  });
  socket.addEventListener("close", () => {
    setWsStatus(false, "WEBSOCKET RECONNECTING");
    if (state.ws === socket) state.ws = null;
    state.wsRetry = setTimeout(connectWebSocket, 2500);
  });
  socket.addEventListener("error", () => socket.close());
}

function handleSocketEvent(message) {
  const { type, data = {} } = message;
  if (type === "status") {
    const remaining = data.status?.exec_info?.queue_remaining;
    if (Number.isFinite(remaining)) $("#queueStatus").textContent = `QUEUE ${remaining}`;
  } else if (type === "logs") {
    addLogs(data.entries || []);
  } else if (type === "execution_start") {
    const job = jobForPrompt(data.prompt_id);
    if (!job) return;
    job.state = "running";
    job.started = new Date();
    job.currentNode = "Loading pipeline";
    markNode(job, String(data.node || Object.keys(job.labels)[0] || "0"), "active");
    renderQueue();
    renderActiveJob();
    addLog(`Execution started · ${job.label}`, "info");
  } else if (type === "executing") {
    const job = jobForPrompt(data.prompt_id);
    if (!job) return;
    if (data.node === null) {
      job.currentNode = "Finalizing outputs";
    } else {
      markNode(job, String(data.node), "active");
    }
    renderActiveJob();
  } else if (type === "progress") {
    const job = jobForPrompt(data.prompt_id);
    if (!job) return;
    const local = data.max ? data.value / data.max * 100 : 0;
    const stage = Math.max(0, job.stages.findIndex((item) => item === "active"));
    job.progress = Math.min(96, ((stage + local / 100) / STAGES.length) * 100);
    if (job.id === state.activeJobId) renderActiveJob();
  } else if (type === "executed") {
    const job = jobForPrompt(data.prompt_id);
    if (job && data.node !== null && data.node !== undefined) markNode(job, String(data.node), "done");
  } else if (type === "execution_cached") {
    const job = jobForPrompt(data.prompt_id);
    if (job && data.node !== null && data.node !== undefined) markNode(job, String(data.node), "done");
  } else if (type === "execution_success") {
    finalizeJob(data.prompt_id);
  } else if (type === "execution_error") {
    const job = jobForPrompt(data.prompt_id);
    failJob(data.prompt_id, data.exception_message || "Execution failed", data.node_id);
  } else if (type === "execution_interrupted") {
    const job = jobForPrompt(data.prompt_id);
    if (!job) return;
    job.state = "interrupted";
    job.currentNode = "Interrupted by operator";
    addLog(`Execution interrupted · ${job.label}`, "warn");
    clearLivePreview();
    renderPreview();
    renderQueue();
    renderActiveJob();
  }
}

async function finalizeJob(id) {
  const job = jobForPrompt(id);
  if (!job || job.finishing) return;
  job.finishing = true;
  let history = null;
  try {
    history = (await request(`/history/${encodeURIComponent(id)}`))[id];
  } catch (error) {
    addLog(`Could not read output history: ${error.message}`, "warn");
  }
  if (history?.status?.status_str === "error") {
    job.finishing = false;
    failJob(id, history.status.messages?.flat().find((entry) => Array.isArray(entry) && entry[0] === "execution_error")?.[2]?.exception_message || "Execution failed");
    return;
  }
  const outputs = extractOutputs(history);
  job.outputs = outputs;
  job.state = "success";
  job.progress = 100;
  job.stages = STAGES.map(() => "done");
  job.currentNode = "Outputs saved";
  job.finishing = false;
  clearLivePreview();
  if (outputs.length) {
    setOutputItem(outputs[0]);
    state.preview.tab = "output";
    renderPreview();
    addLog(`Saved ${outputs.length} output${outputs.length === 1 ? "" : "s"} · ${outputs[0].filename}`, "success");
  } else {
    addLog("Execution completed without discoverable media outputs.", "warn");
  }
  renderQueue();
  renderActiveJob();
  toast(`${job.label} complete.`, "success", 3800);
  loadLibrary("output", false);
  loadLibrary("input", false);
}

function extractOutputs(history) {
  if (!history?.outputs) return [];
  const results = [];
  const seen = new Set();
  for (const output of Object.values(history.outputs)) {
    for (const key of ["images", "gifs", "videos", "audio"]) {
      for (const item of output[key] || []) {
        const filename = item.filename || item.name;
        if (!filename) continue;
        const id = `${item.type || "output"}/${item.subfolder || ""}/${filename}`;
        if (seen.has(id)) continue;
        seen.add(id);
        const extension = filename.split(".").pop().toLowerCase();
        results.push({
          ...item,
          filename,
          name: filename,
          type: item.type || "output",
          kind: [".mp4", ".webm", ".mov", ".mkv"].includes(`.${extension}`) || key === "videos" ? "video" : "image",
          size: item.size || 0,
          url: `/view?${new URLSearchParams({ filename, subfolder: item.subfolder || "", type: item.type || "output" })}`,
        });
      }
    }
  }
  return results;
}

function failJob(id, message, nodeId) {
  const job = jobForPrompt(id);
  if (!job) return;
  job.state = "error";
  job.error = message;
  job.currentNode = message;
  job.finishing = false;
  const index = job.stages.findIndex((item) => item === "active");
  if (index >= 0) job.stages[index] = "error";
  clearLivePreview();
  renderPreview();
  renderQueue();
  renderActiveJob();
  addLog(`Execution failed${nodeId ? ` at node ${nodeId}` : ""}: ${message}`, "error");
  toast(message, "error", 8500);
}

async function syncActiveHistory() {
  const job = state.jobs.get(state.activeJobId);
  if (!job || job.finishing || !["queued", "running"].includes(job.state)) return;
  try {
    const entry = (await request(`/history/${encodeURIComponent(job.id)}`))[job.id];
    if (!entry) return;
    if (entry.status?.completed && entry.status?.status_str === "success") await finalizeJob(job.id);
    else if (entry.status?.status_str === "error") failJob(job.id, entry.status.messages?.flat().find((item) => Array.isArray(item) && item[0] === "execution_error")?.[2]?.exception_message || "Execution failed");
  } catch {
    return;
  }
}

async function cancelJob() {
  const job = state.jobs.get(state.activeJobId);
  if (!job || !["queued", "running"].includes(job.state)) return;
  try {
    await request("/interrupt", { method: "POST" });
    job.currentNode = "Interrupt requested";
    renderActiveJob();
    toast("Interrupt requested.", "info");
    addLog("Interrupt sent to the native ComfyUI queue.", "warn");
  } catch (error) {
    toast(error.message, "error");
  }
}

async function fetchNativeQueue() {
  try {
    const data = await request("/queue");
    const count = (data.queue_running?.length || 0) + (data.queue_pending?.length || 0);
    $("#queueStatus").textContent = `QUEUE ${count}`;
  } catch {
    return;
  }
}

async function loadLibrary(kind, render = true) {
  try {
    const data = await request(`/weellm/stream/library/${kind}?limit=${kind === "input" ? 200 : 120}`);
    state.libraries[kind] = data.items || [];
    if (kind === "input") renderReferenceInputs();
    if (render) {
      if (kind === "output") renderOutputs();
      else renderLibraryGrid();
    }
    return data.items || [];
  } catch (error) {
    if (render) toast(`Could not load ${kind} media: ${error.message}`, "error");
    return [];
  }
}

function mediaCard(item, index) {
  const filename = item.filename || item.name;
  const preview = item.kind === "video"
    ? `<video src="${esc(mediaUrl(item))}" muted playsinline preload="metadata"></video>`
    : `<img src="${esc(mediaUrl(item))}" alt="${esc(filename)}" loading="lazy">`;
  return `<article class="media-card">
    <button class="media-card-button" type="button" data-media-index="${index}">
      <div class="media-thumb">${preview}<span class="media-type">${icon(item.kind === "video" ? "video" : "image")}${item.kind === "video" ? "VIDEO" : "IMAGE"}</span></div>
      <div class="media-card-copy"><strong title="${esc(filename)}">${esc(filename)}</strong><span>${esc(item.subfolder || "root")} · ${formatBytes(item.size)}</span></div>
    </button>
  </article>`;
}

function renderOutputs() {
  const query = ($("#outputSearch").value || "").toLowerCase().trim();
  state.filteredOutputs = (state.libraries.output || []).filter((item) => {
    const matchesType = state.outputFilter === "all" || item.kind === state.outputFilter;
    const haystack = `${item.filename || item.name} ${item.subfolder || ""}`.toLowerCase();
    return matchesType && (!query || haystack.includes(query));
  });
  $("#outputGrid").innerHTML = state.filteredOutputs.map(mediaCard).join("");
  $("#outputEmpty").classList.toggle("hidden", state.filteredOutputs.length > 0);
}

function renderLibraryGrid() {
  const query = ($("#librarySearch").value || "").toLowerCase().trim();
  state.filteredLibrary = (state.libraries[state.libraryKind] || []).filter((item) => {
    const haystack = `${item.filename || item.name} ${item.subfolder || ""}`.toLowerCase();
    return !query || haystack.includes(query);
  });
  $("#libraryGrid").innerHTML = state.filteredLibrary.map(mediaCard).join("");
  $("#libraryEmpty").classList.toggle("hidden", state.filteredLibrary.length > 0);
}

async function openLibrary(slot) {
  state.librarySlot = Number(slot);
  state.libraryKind = "input";
  $("#libraryTitle").textContent = `Choose ${mode().inputs[state.librarySlot]?.label.toLowerCase() || "reference"}`;
  $("#librarySearch").value = "";
  $$("[data-library]").forEach((button) => button.classList.toggle("is-active", button.dataset.library === "input"));
  $("#libraryDialog").showModal();
  await loadLibrary("input");
  renderLibraryGrid();
}

function viewOutput(item) {
  setOutputItem(item);
  state.preview.tab = "output";
  switchView("console");
  renderPreview();
}

function switchView(view) {
  const consoleView = view === "console";
  $("#consoleView").hidden = !consoleView;
  $("#outputsView").hidden = consoleView;
  $$(".nav-button").forEach((button) => button.classList.toggle("is-active", button.dataset.view === view));
  if (!consoleView) renderOutputs();
}

function formatBytes(bytes = 0) {
  if (!Number.isFinite(Number(bytes)) || Number(bytes) <= 0) return "—";
  const units = ["B", "KB", "MB", "GB", "TB"];
  const index = Math.min(units.length - 1, Math.floor(Math.log(bytes) / Math.log(1024)));
  const value = bytes / 1024 ** index;
  return `${value.toFixed(index === 0 ? 0 : value >= 100 ? 0 : value >= 10 ? 1 : 2)} ${units[index]}`;
}

function formatUptime(seconds = 0) {
  if (seconds < 60) return `${Math.floor(seconds)}s`;
  if (seconds < 3600) return `${Math.floor(seconds / 60)}m ${Math.floor(seconds % 60)}s`;
  return `${Math.floor(seconds / 3600)}h ${Math.floor((seconds % 3600) / 60)}m`;
}

function renderResources(data) {
  state.resources = data;
  state.resourceHistory.push({ cpu: data.cpu.percent, ram: data.ram.percent });
  if (state.resourceHistory.length > 60) state.resourceHistory.shift();
  const points = (key) => state.resourceHistory.map((sample, index) => {
    const x = state.resourceHistory.length === 1 ? 260 : index / (state.resourceHistory.length - 1) * 260;
    const y = 70 - Math.max(0, Math.min(100, sample[key])) / 100 * 66;
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  }).join(" ");
  $("#cpuChartLine").setAttribute("points", points("cpu"));
  $("#ramChartLine").setAttribute("points", points("ram"));
  $("#sampleCount").textContent = `${state.resourceHistory.length} sample${state.resourceHistory.length === 1 ? "" : "s"}`;
  $("#cpuValue").textContent = `${data.cpu.percent.toFixed(1)}%`;
  $("#cpuBar").style.width = `${Math.min(100, data.cpu.percent)}%`;
  $("#cpuMeta").textContent = `${data.cpu.cores} logical cores · ${data.process.threads} process threads`;
  $("#ramValue").textContent = `${data.ram.percent.toFixed(1)}%`;
  $("#ramBar").style.width = `${data.ram.percent}%`;
  $("#ramMeta").textContent = `${formatBytes(data.ram.used)} / ${formatBytes(data.ram.total)} · ${formatBytes(data.ram.available)} free`;
  if (data.gpu) {
    const percent = data.gpu.total ? data.gpu.allocated / data.gpu.total * 100 : 0;
    $("#gpuValue").textContent = `${percent.toFixed(1)}%`;
    $("#gpuBar").style.width = `${Math.min(100, percent)}%`;
    $("#gpuMeta").textContent = `${data.gpu.name} · ${formatBytes(data.gpu.allocated)} / ${formatBytes(data.gpu.total)}`;
  } else {
    $("#gpuValue").textContent = "CPU";
    $("#gpuBar").style.width = "0%";
    $("#gpuMeta").textContent = `${data.device} · CUDA not exposed`;
  }
  $("#processRss").textContent = formatBytes(data.process.rss);
  $("#uptimeValue").textContent = formatUptime(data.uptime);
  renderStreamRuntimes(data.streaming || []);
}

function renderStreamRuntimes(runtimes) {
  const root = $("#streamRuntimes");
  if (!runtimes.length) {
    $("#streamSummary").textContent = "No streamed runtimes loaded.";
    $("#streamSummary").className = "stream-empty";
    root.replaceChildren();
    return;
  }
  const totalBudget = runtimes.reduce((sum, item) => sum + item.budget, 0);
  const totalResident = runtimes.reduce((sum, item) => sum + item.resident_bytes, 0);
  $("#streamSummary").className = "runtime-summary";
  $("#streamSummary").innerHTML = `<strong>${runtimes.length} active runtime${runtimes.length === 1 ? "" : "s"}</strong><span>${formatBytes(totalResident)} resident · ${formatBytes(totalBudget)} budget</span>`;
  root.innerHTML = runtimes.map((runtime) => {
    const percent = runtime.budget ? runtime.resident_bytes / runtime.budget * 100 : 0;
    const total = runtime.hits + runtime.misses;
    const hitRate = total ? runtime.hits / total * 100 : 0;
    return `<div class="runtime-card">
      <div class="runtime-head"><strong title="${esc(runtime.model)}">${esc(runtime.model)}</strong><span>${runtime.installed ? "INSTALLED" : "LOADING"}</span></div>
      <div class="runtime-meter"><i style="width:${Math.min(100, percent).toFixed(1)}%"></i></div>
      <div class="runtime-meta"><span>${formatBytes(runtime.resident_bytes)} resident</span><span>${runtime.resident_units}/${runtime.units} blocks</span></div>
      <div class="runtime-meta"><span>${hitRate.toFixed(0)}% cache hit</span><span>${runtime.prefetch ? "PREFETCH ON" : "PREFETCH OFF"}</span></div>
    </div>`;
  }).join("");
}

async function pollResources() {
  try {
    renderResources(await request("/weellm/stream/resources"));
  } catch {
    return;
  }
}

async function loadBootstrap(initial = false) {
  try {
    const data = await request("/weellm/stream/bootstrap");
    state.bootstrap = data;
    state.libraries.input = data.inputs || [];
    state.libraries.output = data.outputs || [];
    if (!data.modes.some((item) => item.id === state.mode && item.engine === state.engine)) {
      const fallback = data.modes.find((item) => item.engine === state.engine) || data.modes[0];
      state.engine = fallback.engine;
      state.mode = fallback.id;
    }
    renderStaticOptions();
    renderModes();
    applyMode();
    if (initial) {
      await loadLibrary("input", false);
      renderOutputs();
      renderLibraryGrid();
    } else {
      await Promise.all([loadLibrary("input", false), loadLibrary("output", false)]);
      renderOutputs();
      renderLibraryGrid();
    }
    setServerStatus(data.server.cuda ? "online" : "busy", data.server.cuda ? "GPU / ONLINE" : "CPU / ONLINE");
    $("#deviceStatus").textContent = `DEVICE ${data.server.device.toUpperCase()}`;
    $("#versionStatus").textContent = `COMFYUI ${data.server.comfyui_version} · STREAM ${data.version}`;
    if (!data.server.cuda) addLog("Server is running on CPU. WeeLLM weight streaming requires CUDA for generation.", "warn");
    return data;
  } catch (error) {
    setServerStatus("offline", "SERVER ERROR");
    setWsStatus(false, "WEBSOCKET OFFLINE");
    addLog(`Bootstrap failed: ${error.message}`, "error");
    toast(`Could not initialize the console: ${error.message}`, "error", 10000);
    throw error;
  }
}

async function refreshAll() {
  try {
    await loadBootstrap(false);
    await Promise.all([pollResources(), fetchNativeQueue()]);
    toast("Models, media and telemetry refreshed.", "success", 2400);
  } catch {
    return;
  }
}

function bindEvents() {
  $$(".nav-button").forEach((button) => button.addEventListener("click", () => switchView(button.dataset.view)));
  $$(".segment[data-engine]").forEach((button) => button.addEventListener("click", () => setEngine(button.dataset.engine)));
  $("#modeSelect").addEventListener("click", toggleModeMenu);
  $("#modeSelect").addEventListener("keydown", handleModeMenuKeydown);
  $("#modeOptions").addEventListener("click", (event) => {
    const option = event.target.closest(".mode-option");
    if (!option) return;
    setMode(option.dataset.mode);
    closeModeMenu();
    $("#modeSelect").focus();
  });
  document.addEventListener("click", (event) => {
    if (!$("#modeSelectWrap").contains(event.target)) closeModeMenu();
    if (!event.target.closest(".themed-select")) closeThemedSelects();
  });
  window.addEventListener("resize", () => {
    closeModeMenu();
    closeThemedSelects();
  });
  $("#presetRow").addEventListener("click", (event) => {
    const button = event.target.closest("[data-preset]");
    if (!button) return;
    const preset = state.bootstrap.presets.find((item) => item.id === button.dataset.preset);
    $("#promptInput").value = preset.prompt;
    $("#promptCount").textContent = `${(preset.prompt.length / 1000).toFixed(1)} / 12k`;
    persistForm();
    toast(`${preset.label} direction applied.`, "info", 2000);
  });
  $("#clearPromptButton").addEventListener("click", () => {
    $("#promptInput").value = "";
    $("#promptCount").textContent = "0 / 12k";
    persistForm();
    $("#promptInput").focus();
  });
  $("#promptInput").addEventListener("input", () => {
    const length = $("#promptInput").value.length;
    $("#promptCount").textContent = `${(length / 1000).toFixed(length >= 1000 ? 1 : 0)} / 12k`;
    persistForm();
  });
  $("#modelFields").addEventListener("change", (event) => {
    const select = event.target.closest("[data-model-key]");
    if (!select) return;
    state.modelSelections[state.engine][select.dataset.modelKey] = select.value;
    const card = select.closest(".model-field");
    const selected = modelItem(MODEL_SPECS[state.engine].find((item) => item.key === select.dataset.modelKey).category, select.value);
    $(".model-state", card).textContent = selected?.available ? "READY" : "MISSING";
    $(".model-state", card).classList.toggle("is-missing", !selected?.available);
    saveStored();
    updateAvailability();
    renderManifest();
  });
  $("#referenceInputs").addEventListener("click", (event) => {
    const library = event.target.closest("[data-library-slot]");
    const remove = event.target.closest("[data-remove-ref]");
    if (library) openLibrary(Number(library.dataset.librarySlot));
    if (remove) removeReference(Number(remove.dataset.removeRef));
  });
  $("#aspectRow").addEventListener("click", (event) => {
    const button = event.target.closest("[data-aspect]");
    if (button) applyAspect(button.dataset.aspect);
  });
  $("#randomSeedButton").addEventListener("click", () => {
    const array = new Uint32Array(2);
    crypto.getRandomValues(array);
    $("#seedInput").value = String((BigInt(array[0]) << 32n) | BigInt(array[1]));
    persistForm();
    renderManifest();
  });
  const numericControls = ["#widthInput", "#heightInput", "#durationInput", "#fpsInput", "#stepsInput", "#cfgInput", "#samplerInput", "#schedulerInput", "#seedInput", "#dtypeInput", "#vramInput", "#ramInput", "#loraInput", "#loraStrengthInput", "#denoiseInput", "#prefetchToggle", "#pinToggle", "#verboseToggle", "#outputPrefixInput", "#fusionToggle", "#fusionStepsInput"];
  for (const selector of numericControls) {
    $(selector).addEventListener("input", () => {
      if (["#durationInput", "#fpsInput"].includes(selector)) updateFrameReadout();
      if (["#widthInput", "#heightInput"].includes(selector)) updateAspectState();
      if (["#fusionToggle", "#fusionStepsInput"].includes(selector)) updateFusionUI();
      persistForm();
      renderManifest();
    });
  }
  $("#generateButton").addEventListener("click", () => submitRun(true));
  $("#queueButton").addEventListener("click", () => submitRun(false));
  $("#cancelJobButton").addEventListener("click", cancelJob);
  $("#queueList").addEventListener("click", (event) => {
    const button = event.target.closest("[data-job-id]");
    if (!button) return;
    state.activeJobId = button.dataset.jobId;
    const job = state.jobs.get(state.activeJobId);
    if (job?.outputs?.[0]) setOutputItem(job.outputs[0]);
    renderQueue();
    renderActiveJob();
    renderPreview();
  });
  $$("[data-preview]").forEach((button) => button.addEventListener("click", () => setPreviewTab(button.dataset.preview)));
  $("#compareRange").addEventListener("input", (event) => {
    const value = Number(event.target.value);
    $("#compareOverlay").style.clipPath = `inset(0 ${100 - value}% 0 0)`;
    $("#compareHandle").style.left = `${value}%`;
  });
  $("#fullscreenButton").addEventListener("click", async () => {
    try {
      if (document.fullscreenElement) await document.exitFullscreen();
      else await $("#previewSurface").requestFullscreen();
    } catch {
      toast("Fullscreen is not available in this browser.", "error");
    }
  });
  $("#logSearch").addEventListener("input", scheduleLogRender);
  $("#logLevel").addEventListener("change", scheduleLogRender);
  $("#collapseLogsButton").addEventListener("click", () => toggleLogs());
  $("#clearLogsButton").addEventListener("click", () => {
    state.logs = [];
    renderLogs();
  });
  $("#copyLogsButton").addEventListener("click", async () => {
    const text = state.logs.map((entry) => `${entry.timestamp.toISOString()} [${entry.level.toUpperCase()}] ${entry.message}`).join("\n");
    try {
      await navigator.clipboard.writeText(text);
      toast("Logs copied.", "success", 1800);
    } catch {
      const textarea = document.createElement("textarea");
      textarea.value = text;
      textarea.style.position = "fixed";
      textarea.style.opacity = "0";
      document.body.append(textarea);
      textarea.select();
      document.execCommand("copy");
      textarea.remove();
      toast("Logs copied.", "success", 1800);
    }
  });
  $("#downloadLogsButton").addEventListener("click", () => {
    const text = state.logs.map((entry) => `${entry.timestamp.toISOString()} [${entry.level.toUpperCase()}] ${entry.message}`).join("\n");
    const url = URL.createObjectURL(new Blob([text], { type: "text/plain" }));
    const link = document.createElement("a");
    link.href = url;
    link.download = `weellm-stream-${new Date().toISOString().replace(/[:.]/g, "-")}.log`;
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  });
  $("#refreshAllButton").addEventListener("click", refreshAll);
  $("#refreshModelsButton").addEventListener("click", async () => {
    try {
      await loadBootstrap(false);
      toast("Model inventory refreshed.", "success", 2200);
    } catch {
      return;
    }
  });
  $("#refreshOutputsButton").addEventListener("click", () => loadLibrary("output"));
  $("#outputSearch").addEventListener("input", renderOutputs);
  $("#outputFilters").addEventListener("click", (event) => {
    const button = event.target.closest("[data-filter]");
    if (!button) return;
    state.outputFilter = button.dataset.filter;
    $$("[data-filter]").forEach((item) => item.classList.toggle("is-active", item === button));
    renderOutputs();
  });
  $("#outputGrid").addEventListener("click", (event) => {
    const card = event.target.closest("[data-media-index]");
    if (card) viewOutput(state.filteredOutputs[Number(card.dataset.mediaIndex)]);
  });
  $("#libraryTabs").addEventListener("click", (event) => {
    const button = event.target.closest("[data-library]");
    if (!button) return;
    state.libraryKind = button.dataset.library;
    $$("[data-library]").forEach((item) => item.classList.toggle("is-active", item === button));
    loadLibrary(state.libraryKind);
    renderLibraryGrid();
  });
  $("#librarySearch").addEventListener("input", renderLibraryGrid);
  $("#libraryGrid").addEventListener("click", (event) => {
    const card = event.target.closest("[data-media-index]");
    if (!card || state.librarySlot === null) return;
    const item = state.filteredLibrary[Number(card.dataset.mediaIndex)];
    if (!item) return;
    if (item.kind !== "image" || state.libraryKind !== "input") {
      toast("Choose an input image for this reference slot.", "error");
      return;
    }
    setReference(state.librarySlot, item);
    $("#libraryDialog").close();
    state.librarySlot = null;
  });
  $$("[data-close-dialog]").forEach((button) => button.addEventListener("click", () => $(`#${button.dataset.closeDialog}`).close()));
  $$("dialog").forEach((dialog) => dialog.addEventListener("click", (event) => {
    if (event.target === dialog) {
      const rect = dialog.getBoundingClientRect();
      if (event.clientX < rect.left || event.clientX > rect.right || event.clientY < rect.top || event.clientY > rect.bottom) dialog.close();
    }
  }));
  $("#helpButton").addEventListener("click", () => $("#helpDialog").showModal());
  $("#configureMobileButton").addEventListener("click", () => $("#controlRail").scrollIntoView({ behavior: "smooth", block: "start" }));
  document.addEventListener("keydown", (event) => {
    if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
      event.preventDefault();
      submitRun(true);
    } else if ((event.ctrlKey || event.metaKey) && event.key === "`") {
      event.preventDefault();
      toggleLogs();
    }
  });
  window.addEventListener("beforeunload", () => {
    if (state.ws) state.ws.close();
    clearLivePreview();
  });
  window.addEventListener("error", (event) => addLog(`Browser error: ${event.message}`, "error"));
  window.addEventListener("unhandledrejection", (event) => addLog(`Unhandled request error: ${event.reason?.message || event.reason}`, "error"));
}

async function init() {
  const ids = ["engineSwitch", "modeSelect", "modeSelectWrap", "modeSelectValue", "modeOptions", "modeDescription", "modeAlert", "modelFields", "promptInput", "promptCount", "referenceInputs", "widthInput", "heightInput", "aspectRow", "durationInput", "fpsInput", "frameReadout", "stepsInput", "cfgInput", "samplerInput", "schedulerInput", "seedInput", "fusionField", "fusionToggle", "fusionStepsInput", "dtypeInput", "vramInput", "ramInput", "loraInput", "loraStrengthInput", "denoiseInput", "prefetchToggle", "pinToggle", "verboseToggle", "outputPrefixInput", "generateButton", "queueButton", "previewSurface", "idleState", "mediaLayer", "compareLayer", "compareTab", "compareRange", "compareOverlay", "compareHandle", "compareBase", "compareInput", "previewMeta", "previewBadge", "liveIndicator", "downloadOutputButton", "openOutputButton", "jobStatusPill", "progressPercent", "progressStep", "masterProgress", "masterProgressFill", "stageList", "currentNodeText", "etaText", "logPanel", "logOutput", "logCount", "logSearch", "logLevel", "logFollow", "queueList", "queueCount", "cancelJobButton", "manifest", "streamSummary", "streamRuntimes", "cpuChartLine", "ramChartLine", "sampleCount", "cpuValue", "cpuBar", "cpuMeta", "ramValue", "ramBar", "ramMeta", "gpuValue", "gpuBar", "gpuMeta", "processRss", "uptimeValue", "outputGrid", "outputEmpty", "outputSearch", "outputFilters", "libraryDialog", "libraryTitle", "libraryTabs", "libraryGrid", "libraryEmpty", "librarySearch", "helpDialog", "toastStack", "loadingScreen", "serverPill", "serverPillText", "wsDot", "wsStatus", "queueStatus", "deviceStatus", "versionStatus"];
  for (const id of ids) dom[id] = document.getElementById(id);
  $$("select").forEach(enhanceSelect);
  bindEvents();
  connectWebSocket();
  addLog("WeeLLM Stream console initialized.", "info");
  try {
    await loadBootstrap(true);
  } catch {
    $("#loadingScreen").classList.add("is-ready");
    return;
  }
  renderActiveJob();
  pollResources();
  setInterval(pollResources, 2000);
  setInterval(fetchNativeQueue, 5000);
  setInterval(syncActiveHistory, 4000);
  requestAnimationFrame(() => {
    $("#loadingScreen").classList.add("is-ready");
    setTimeout(() => $("#loadingScreen").remove(), 260);
  });
}

init();
