const byId = id => document.getElementById(id);
const statusBadge = byId("status");
const picker = byId("masks");
const overlay = byId("overlay");
const caption = byId("mask-detail");
const expandImage = byId("expand-image");
const turnSelect = byId("turn-select");
const followLatest = byId("follow-latest");
const previousTurn = byId("previous-turn");
const nextTurn = byId("next-turn");
const responseTab = byId("response-tab");
const inputTab = byId("input-tab");
const responsePanel = byId("response-panel");
const inputPanel = byId("input-panel");
const gpuStatus = byId("gpu-status");
const gpuCards = byId("gpu-cards");
const gpuTemplate = byId("gpu-card");

const gpuHistory = new Map();
const turnInputs = new Map();
let episode = {episode: null, cameras: {}, masks: [], inputs: [], replies: []};
let turns = [];
let selectedTurn = null;
let sceneSignature = null;
let sceneChoice = null;
let responseKey = null;
let inputKey = null;

function imageUrl(episodeName, file) {
  const path = file.split("/").map(encodeURIComponent).join("/");
  return `/image/${encodeURIComponent(episodeName)}/${path}`;
}

function showStatus(text, state) {
  if (statusBadge.textContent !== text) statusBadge.textContent = text;
  statusBadge.dataset.state = state;
}

function updateRun() {
  const result = episode.result;
  const title = episode.simulator ? `${episode.simulator} viewer` : "Episode viewer";
  byId("viewer-title").textContent = title;
  document.title = `${title} · Fast-RUA`;
  byId("episode-id").textContent = episode.episode || "Waiting for an episode";
  byId("model-name").textContent = episode.model || "—";
  const {step, step_limit: stepLimit} = episode;
  byId("step-count").textContent = step == null ? "—" : stepLimit == null ? String(step) : `${step} / ${stepLimit}`;
  byId("turn-count").textContent = episode.episode ? String(turns.length) : "—";
  if (!episode.episode) showStatus("Idle", "idle");
  else if (!result) showStatus("Running", "running");
  else if (result.success) showStatus("Succeeded", "success");
  else showStatus(result.end?.replaceAll("_", " ") || "Unsuccessful", "failed");
}

function maskLabel(mask) {
  return mask.prompt.text || "Point prompt";
}

const cameraLabels = {
  agentview: "External camera",
  head: "Head camera",
  wrist: "Wrist camera",
  left_wrist: "Left wrist camera",
  right_wrist: "Right wrist camera",
};

function updateSceneOptions() {
  const cameras = Object.keys(episode.cameras);
  const signature = `${cameras.join(",")}/${episode.masks.length}`;
  if (sceneSignature === signature) return;
  const options = episode.masks.length ? [new Option("Latest SAM3 overlay", "latest")] : [];
  for (const camera of cameras) options.push(new Option(cameraLabels[camera] || camera, camera));
  for (const mask of [...episode.masks].reverse()) {
    options.push(new Option(`${mask.t}s · ${mask.cam} · ${maskLabel(mask)}`, mask.preview));
  }
  picker.replaceChildren(...(options.length ? options : [new Option("No camera frames yet", "")]));
  picker.value = options.some(option => option.value === sceneChoice) ? sceneChoice : options[0]?.value || "";
  picker.disabled = options.length <= 1;
  sceneSignature = signature;
}

function showScene() {
  const mask = picker.value === "latest"
    ? episode.masks.at(-1)
    : episode.masks.find(item => item.preview === picker.value);
  const camera = Object.hasOwn(episode.cameras, picker.value) ? picker.value : Object.keys(episode.cameras)[0];
  const file = mask?.preview || episode.cameras[camera];
  const description = mask
    ? `${mask.cam} · ${maskLabel(mask)} · ${mask.found} ${mask.found === 1 ? "mask" : "masks"} · ${mask.t}s`
    : `Simulator · ${cameraLabels[camera] || camera}`;
  overlay.hidden = !file;
  byId("scene-empty").hidden = Boolean(file);
  expandImage.disabled = !file;
  caption.textContent = file ? description : "No camera frame recorded yet";
  const url = file ? imageUrl(episode.episode, file) : null;
  if (url && overlay.getAttribute("src") !== url) {
    overlay.src = url;
    overlay.alt = mask ? "Camera image with SAM3 mask outlines" : cameraLabels[camera] || "Simulator camera";
  } else if (!url) {
    overlay.removeAttribute("src");
  }
}

function block(text, tag = "pre") {
  const element = document.createElement(tag);
  element.textContent = text;
  return element;
}

function toolCallText(call) {
  try {
    const args = JSON.parse(call.arguments);
    const value = typeof args?.code === "string" ? args.code : JSON.stringify(args, null, 2);
    return `${call.name}\n${value}`;
  } catch {
    return `${call.name}\n${call.arguments}`;
  }
}

function message(label, content) {
  const element = document.createElement("div");
  element.className = "message";
  const title = block(label, "strong");
  title.className = "message-label";
  element.append(title, ...content);
  return element;
}

function details(label, content) {
  const element = document.createElement("details");
  element.append(block(label, "summary"), content);
  return element;
}

function showResponse(reply) {
  if (!reply) {
    const hint = selectedTurn === null ? "Model responses appear here as the episode runs."
      : episode.result ? "No response was recorded for this turn." : "Waiting for the model response…";
    const empty = block(hint, "p");
    empty.className = "empty muted";
    responsePanel.replaceChildren(empty);
    return;
  }

  const parts = [];
  if (reply.text) parts.push(message("Assistant", [block(reply.text)]));
  for (const call of reply.tool_calls ?? []) parts.push(message("Tool call", [block(toolCallText(call))]));
  if (!parts.length && reply.calls?.length) parts.push(message("Tool calls", [block(reply.calls.join(", "))]));
  if (!parts.length) parts.push(message("Assistant", [block("No response text or tool calls were recorded.")]));
  responsePanel.replaceChildren(...parts);
}

function renderInput(episodeName, data) {
  const items = [];
  for (const entry of data.messages) {
    const {role, content} = entry;
    if (role === "system") {
      items.push(message("System", [details("System prompt", block(content))]));
      continue;
    }
    const parts = [];
    if (typeof content === "string" && content) parts.push(block(content));
    if (Array.isArray(content)) {
      for (const part of content) {
        if (part.type === "text") parts.push(block(part.text));
        if (part.type === "picture" && part.file) {
          const image = document.createElement("img");
          image.src = imageUrl(episodeName, part.file);
          image.alt = `Model input picture ${part.number}`;
          image.loading = "lazy";
          parts.push(image);
        }
      }
    }
    if (entry.reasoning) parts.push(details("Prior assistant reasoning", block(entry.reasoning)));
    for (const call of entry.tool_calls ?? []) parts.push(block(toolCallText(call.function)));
    const label = role === "tool" ? "Tool result" : role[0].toUpperCase() + role.slice(1);
    items.push(message(label, parts));
  }
  if (data.tools.length) {
    items.push(message("Tools", [details("Tool definitions", block(JSON.stringify(data.tools, null, 2)))]));
  }
  inputPanel.replaceChildren(...items);
}

async function loadInput(episodeName, turn) {
  const entry = {status: "loading"};
  turnInputs.set(turn, entry);
  try {
    const response = await fetch(`/api/input/${encodeURIComponent(episodeName)}/${turn}`);
    if (!response.ok) throw new Error();
    entry.data = await response.json();
    entry.status = "ready";
  } catch {
    entry.status = "error";
  }
  if (episode.episode === episodeName && selectedTurn === turn && !inputPanel.hidden) showInput();
}

function showInput() {
  const hasInput = episode.inputs.includes(selectedTurn);
  const entry = turnInputs.get(selectedTurn);
  const key = `${selectedTurn}/${hasInput}/${entry?.status}`;
  if (inputKey === key) return;
  inputKey = key;
  inputPanel.scrollTop = 0;
  if (!hasInput) {
    const text = selectedTurn === null ? "Model inputs appear here as the episode runs."
      : "Model input was not recorded for this turn.";
    const empty = block(text, "p");
    empty.className = "empty muted";
    inputPanel.replaceChildren(empty);
  } else if (entry?.status === "ready") {
    renderInput(episode.episode, entry.data);
  } else if (entry?.status === "error") {
    const error = block("Could not load this input.", "p");
    error.className = "empty muted";
    const retry = block("Retry", "button");
    retry.type = "button";
    retry.className = "secondary";
    retry.addEventListener("click", () => {
      loadInput(episode.episode, selectedTurn);
      showInput();
    });
    inputPanel.replaceChildren(error, retry);
  } else {
    const loading = block("Loading model input…", "p");
    loading.className = "empty muted";
    inputPanel.replaceChildren(loading);
    if (!entry) loadInput(episode.episode, selectedTurn);
  }
}

function showTurn() {
  const index = turns.indexOf(selectedTurn);
  turnSelect.disabled = index === -1;
  turnSelect.value = selectedTurn ?? "";
  previousTurn.disabled = index <= 0;
  nextTurn.disabled = index === -1 || index === turns.length - 1;

  const reply = episode.replies.find(item => item.turn === selectedTurn);
  const detail = byId("turn-detail");
  detail.textContent = reply
    ? `Turn ${selectedTurn} of ${turns.length} · ${reply.seconds}s · ${reply.finish_reason?.replaceAll("_", " ") || "finished"}`
    : selectedTurn === null ? "Waiting for the first turn" : `Turn ${selectedTurn} of ${turns.length}`;

  if (inputPanel.hidden) {
    const key = `${selectedTurn}/${Boolean(reply)}/${Boolean(episode.result)}`;
    if (responseKey !== key) {
      responseKey = key;
      responsePanel.scrollTop = 0;
      showResponse(reply);
    }
  } else {
    showInput();
  }
}

function selectTurn(turn) {
  selectedTurn = turn;
  followLatest.checked = false;
  showTurn();
}

function updateTurns() {
  const next = [...new Set([...episode.inputs, ...episode.replies.map(reply => reply.turn)])]
    .sort((first, second) => first - second);
  if (next.join() !== turns.join()) {
    turns = next;
    const options = turns.map(turn => new Option(`Turn ${turn}`, turn));
    turnSelect.replaceChildren(...(options.length ? options : [new Option("No turns yet", "")]));
  }
  if (followLatest.checked || !turns.includes(selectedTurn)) selectedTurn = turns.at(-1) ?? null;
  showTurn();
}

function selectTab(tab) {
  for (const button of [responseTab, inputTab]) {
    const selected = button === tab;
    button.setAttribute("aria-selected", String(selected));
    button.tabIndex = selected ? 0 : -1;
    byId(button.getAttribute("aria-controls")).hidden = !selected;
  }
  showTurn();
}

function drawGpuChart(canvas, samples, start) {
  const context = canvas.getContext("2d");
  const {width, height} = canvas;
  context.clearRect(0, 0, width, height);
  context.strokeStyle = "#d2f28a";
  context.fillStyle = "#d2f28a";
  context.lineWidth = 2;
  context.beginPath();
  let point = null;
  for (const sample of samples) {
    const x = 2 + (width - 4) * (sample.time - start) / 60000;
    const y = 2 + (height - 4) * (1 - sample.utilization / 100);
    if (!point || sample.time - point.time > 4000) context.moveTo(x, y);
    else context.lineTo(x, y);
    point = {x, y, time: sample.time};
  }
  context.stroke();
  if (point) {
    context.beginPath();
    context.arc(point.x, point.y, 2, 0, Math.PI * 2);
    context.fill();
  }
}

function showGpu(gpu, now) {
  let state = gpuHistory.get(gpu.id);
  if (!state) {
    const card = gpuTemplate.content.firstElementChild.cloneNode(true);
    card.querySelector("[data-gpu-name]").textContent = `GPU ${gpu.index} · ${gpu.name}`;
    gpuCards.append(card);
    state = {card, samples: []};
    gpuHistory.set(gpu.id, state);
  }

  const {card} = state;
  const utilization = gpu.utilization;
  card.querySelector("[data-utilization]").textContent = utilization == null ? "—" : `${utilization}%`;
  const gib = mib => mib == null ? "—" : `${(mib / 1024).toFixed(1)} GiB`;
  card.querySelector("[data-memory]").textContent = gib(gpu.memory_used_mib);
  card.querySelector("[data-memory-total]").textContent = `/ ${gib(gpu.memory_total_mib)}`;
  const memoryBar = card.querySelector("[data-memory-bar]");
  memoryBar.hidden = !(gpu.memory_total_mib > 0 && gpu.memory_used_mib != null);
  if (!memoryBar.hidden) memoryBar.value = 100 * gpu.memory_used_mib / gpu.memory_total_mib;
  card.querySelector("[data-temperature]").textContent = gpu.temperature_c == null ? "—" : `${gpu.temperature_c} °C`;
  const watts = power => power == null ? "—" : `${Math.round(power)} W`;
  card.querySelector("[data-power]").textContent = watts(gpu.power_w);
  card.querySelector("[data-power-limit]").textContent = `/ ${watts(gpu.power_limit_w)}`;

  const start = now - 60000;
  state.samples = state.samples.filter(sample => sample.time >= start);
  if (utilization != null) state.samples.push({time: now, utilization});
  drawGpuChart(card.querySelector("canvas"), state.samples, start);
}

async function refreshGpu() {
  try {
    const response = await fetch("/api/gpu");
    if (!response.ok) throw new Error();
    const {gpus, error} = await response.json();
    gpuStatus.hidden = !error;
    gpuStatus.textContent = error || "";
    gpuCards.hidden = Boolean(error);
    if (!error) {
      const now = performance.now();
      const available = new Set(gpus.map(gpu => gpu.id));
      for (const [id, state] of gpuHistory) {
        if (!available.has(id)) {
          state.card.remove();
          gpuHistory.delete(id);
        }
      }
      for (const gpu of gpus) showGpu(gpu, now);
    }
  } catch {
    gpuStatus.hidden = false;
    gpuStatus.textContent = "Could not read GPU metrics. Retrying…";
    gpuCards.hidden = true;
  } finally {
    window.setTimeout(refreshGpu, 1000);
  }
}

async function refreshEpisode() {
  try {
    const response = await fetch("/api/episode");
    if (!response.ok) throw new Error();
    const data = await response.json();
    if (data.episode !== episode.episode) {
      sceneSignature = null;
      sceneChoice = null;
      responseKey = null;
      inputKey = null;
      picker.replaceChildren();
      turnInputs.clear();
      selectedTurn = null;
      followLatest.checked = true;
    }
    episode = {...data, cameras: data.cameras || {}, masks: data.masks || [], inputs: data.inputs || [],
      replies: data.replies || []};
    updateTurns();
    updateRun();
    updateSceneOptions();
    showScene();
  } catch {
    showStatus("Reconnecting", "idle");
  } finally {
    window.setTimeout(refreshEpisode, 750);
  }
}

picker.addEventListener("change", () => {
  sceneChoice = picker.value;
  showScene();
});
expandImage.addEventListener("click", () => {
  const enlarged = byId("expanded-image");
  enlarged.src = overlay.src;
  enlarged.alt = overlay.alt;
  byId("image-dialog-title").textContent = caption.textContent;
  byId("image-dialog").showModal();
});
turnSelect.addEventListener("change", () => selectTurn(Number(turnSelect.value)));
previousTurn.addEventListener("click", () => selectTurn(turns[turns.indexOf(selectedTurn) - 1]));
nextTurn.addEventListener("click", () => selectTurn(turns[turns.indexOf(selectedTurn) + 1]));
followLatest.addEventListener("change", updateTurns);
for (const tab of [responseTab, inputTab]) {
  tab.addEventListener("click", () => selectTab(tab));
  tab.addEventListener("keydown", event => {
    const opposite = tab === responseTab ? inputTab : responseTab;
    const target = {ArrowLeft: opposite, ArrowRight: opposite, Home: responseTab, End: inputTab}[event.key];
    if (target) {
      event.preventDefault();
      selectTab(target);
      target.focus();
    }
  });
}
refreshGpu();
refreshEpisode();
