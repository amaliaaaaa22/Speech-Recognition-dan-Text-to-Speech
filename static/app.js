const flowers = [
  { label: "mawar", name: "Mawar", scientific: "Rosa", color: "#d93656", accent: "#ff8aa1", petals: 12 },
  { label: "melati", name: "Melati", scientific: "Jasminum sambac", color: "#fffdf2", accent: "#f4d35e", petals: 7 },
  { label: "anggrek", name: "Anggrek", scientific: "Orchidaceae", color: "#a35bd6", accent: "#ffd166", petals: 6 },
  { label: "tulip", name: "Tulip", scientific: "Tulipa", color: "#f06292", accent: "#ffb3c7", petals: 5 },
  { label: "matahari", name: "Matahari", scientific: "Helianthus annuus", color: "#f6c445", accent: "#6b3e18", petals: 18 },
  { label: "teratai", name: "Teratai", scientific: "Nymphaea", color: "#f7a1c4", accent: "#f7d046", petals: 12 },
  { label: "dahlia", name: "Dahlia", scientific: "Dahlia", color: "#e76f51", accent: "#ffd166", petals: 16 },
  { label: "alamanda", name: "Alamanda", scientific: "Allamanda cathartica", color: "#f2cf3a", accent: "#e8871e", petals: 5 },
  { label: "azalea", name: "Azalea", scientific: "Rhododendron", color: "#ec5aa6", accent: "#ffe2ef", petals: 8 },
  { label: "lily", name: "Lily", scientific: "Lilium", color: "#fff7e6", accent: "#d46b32", petals: 6 },
];

const flowerByLabel = Object.fromEntries(flowers.map((flower) => [flower.label, flower]));
const MAX_RECORD_SECONDS = 3.0;
const TTS_BUTTON_LABEL = "Hasilkan Suara dari Teks";

const els = {
  modelChip: document.querySelector("#modelChip"),
  sampleLabel: document.querySelector("#sampleLabel"),
  datasetGrid: document.querySelector("#datasetGrid"),
  refreshBtn: document.querySelector("#refreshBtn"),
  recordSampleBtn: document.querySelector("#recordSampleBtn"),
  uploadSampleBtn: document.querySelector("#uploadSampleBtn"),
  sampleFiles: document.querySelector("#sampleFiles"),
  trainBtn: document.querySelector("#trainBtn"),
  sampleStatus: document.querySelector("#sampleStatus"),
  totalSamples: document.querySelector("#totalSamples"),
  activeLabels: document.querySelector("#activeLabels"),
  largestLabel: document.querySelector("#largestLabel"),
  recordPredictBtn: document.querySelector("#recordPredictBtn"),
  predictStatus: document.querySelector("#predictStatus"),
  predictedWord: document.querySelector("#predictedWord"),
  scientificName: document.querySelector("#scientificName"),
  confidenceFill: document.querySelector("#confidenceFill"),
  confidenceText: document.querySelector("#confidenceText"),
  flowerArt: document.querySelector("#flowerArt"),
  mfccCanvas: document.querySelector("#mfccCanvas"),
  probabilityList: document.querySelector("#probabilityList"),
  autoSpeakToggle: document.querySelector("#autoSpeakToggle"),
  ttsText: document.querySelector("#ttsText"),
  genderGroup: document.querySelector("#genderGroup"),
  speedGroup: document.querySelector("#speedGroup"),
  speakBtn: document.querySelector("#speakBtn"),
  downloadLink: document.querySelector("#downloadLink"),
  ttsAudio: document.querySelector("#ttsAudio"),
  ttsStatus: document.querySelector("#ttsStatus"),
};

const state = {
  sampleRecorder: null,
  predictRecorder: null,
  counts: Object.fromEntries(flowers.map((flower) => [flower.label, 0])),
  model: null,
  statusPromise: null,
  lastMfcc: null,
  resizeFrame: null,
  gender: "female",
  speed: "normal",
};

class WavRecorder {
  constructor(onTick, options = {}) {
    this.onTick = onTick;
    this.maxSeconds = options.maxSeconds ?? MAX_RECORD_SECONDS;
    this.onLimit = options.onLimit;
    this.chunks = [];
    this.startedAt = 0;
    this.timer = null;
    this.limitReached = false;
  }

  async start() {
    this.stream = await navigator.mediaDevices.getUserMedia({
      audio: {
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true,
      },
    });
    const AudioContext = window.AudioContext || window.webkitAudioContext;
    this.context = new AudioContext();
    this.sampleRate = this.context.sampleRate;
    this.source = this.context.createMediaStreamSource(this.stream);
    this.processor = this.context.createScriptProcessor(4096, 1, 1);
    this.chunks = [];
    this.startedAt = performance.now();

    this.processor.onaudioprocess = (event) => {
      const input = event.inputBuffer.getChannelData(0);
      this.chunks.push(new Float32Array(input));
      event.outputBuffer.getChannelData(0).fill(0);
    };

    this.source.connect(this.processor);
    this.processor.connect(this.context.destination);
    this.timer = window.setInterval(() => {
      const elapsed = (performance.now() - this.startedAt) / 1000;
      this.onTick?.(elapsed.toFixed(1));
      if (!this.limitReached && elapsed >= this.maxSeconds) {
        this.limitReached = true;
        window.setTimeout(() => this.onLimit?.(), 0);
      }
    }, 200);
  }

  async stop() {
    window.clearInterval(this.timer);
    this.processor?.disconnect();
    this.source?.disconnect();
    this.stream?.getTracks().forEach((track) => track.stop());
    await this.context?.close();
    return encodeWav(this.chunks, this.sampleRate);
  }
}

function mergeBuffers(chunks) {
  const length = chunks.reduce((sum, chunk) => sum + chunk.length, 0);
  const result = new Float32Array(length);
  let offset = 0;
  chunks.forEach((chunk) => {
    result.set(chunk, offset);
    offset += chunk.length;
  });
  return result;
}

function writeString(view, offset, string) {
  for (let index = 0; index < string.length; index += 1) {
    view.setUint8(offset + index, string.charCodeAt(index));
  }
}

function encodeWav(chunks, sampleRate) {
  const samples = mergeBuffers(chunks);
  const buffer = new ArrayBuffer(44 + samples.length * 2);
  const view = new DataView(buffer);

  writeString(view, 0, "RIFF");
  view.setUint32(4, 36 + samples.length * 2, true);
  writeString(view, 8, "WAVE");
  writeString(view, 12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeString(view, 36, "data");
  view.setUint32(40, samples.length * 2, true);

  let offset = 44;
  for (let index = 0; index < samples.length; index += 1, offset += 2) {
    const sample = Math.max(-1, Math.min(1, samples[index]));
    view.setInt16(offset, sample < 0 ? sample * 0x8000 : sample * 0x7fff, true);
  }

  return new Blob([buffer], { type: "audio/wav" });
}

function setBusy(button, busy, label) {
  button.disabled = busy;
  if (label) {
    button.textContent = label;
  }
}

async function fetchJson(url, options = {}) {
  const response = await fetch(url, options);
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(data.detail || "Terjadi kesalahan pada server.");
  }
  return data;
}

async function postAudio(url, blob, fields = {}) {
  const formData = new FormData();
  Object.entries(fields).forEach(([key, value]) => formData.append(key, value));
  formData.append("audio", blob, "recording.wav");
  return fetchJson(url, { method: "POST", body: formData });
}

async function postDatasetFiles(files, label) {
  const formData = new FormData();
  formData.append("label", label);
  Array.from(files).forEach((file) => {
    formData.append("audios", file, file.name);
  });
  return fetchJson("/api/dataset/upload", { method: "POST", body: formData });
}

function initFlowerOptions() {
  els.sampleLabel.innerHTML = flowers
    .map((flower) => `<option value="${flower.label}">${flower.name}</option>`)
    .join("");
}

function renderDatasetGrid(counts = {}) {
  const selected = els.sampleLabel.value;
  els.datasetGrid.innerHTML = flowers
    .map((flower) => {
      const active = selected === flower.label ? " active" : "";
      const count = counts[flower.label] || 0;
      return `
        <button class="flower-pill${active}" type="button" data-label="${flower.label}" style="--flower-color: ${flower.color}; --flower-accent: ${flower.accent};">
          <span class="flower-swatch" aria-hidden="true"></span>
          <span class="flower-pill-copy">
            <span>${flower.name}</span>
            <small>${flower.scientific}</small>
          </span>
          <strong>${count}</strong>
        </button>
      `;
    })
    .join("");
}

function renderDatasetStats(counts = {}) {
  const entries = flowers.map((flower) => ({
    ...flower,
    count: counts[flower.label] || 0,
  }));
  const total = entries.reduce((sum, flower) => sum + flower.count, 0);
  const active = entries.filter((flower) => flower.count > 0).length;
  const largest = entries.reduce((best, flower) => (
    flower.count > best.count ? flower : best
  ), { name: "-", count: 0 });

  els.totalSamples.textContent = total;
  els.activeLabels.textContent = `${active}/${flowers.length}`;
  els.largestLabel.textContent = largest.count ? `${largest.name} (${largest.count})` : "-";
}

function applyAsrStatus(counts = state.counts, model = state.model) {
  state.counts = counts;
  state.model = model;
  renderDatasetGrid(counts);
  renderDatasetStats(counts);
  updateModelChip(model);
}

function updateModelChip(model) {
  if (model?.available) {
    const accuracy = model.accuracy === null || model.accuracy === undefined
      ? "tanpa validasi"
      : `akurasi ${Math.round(model.accuracy * 100)}%`;
    els.modelChip.textContent = `ASR lokal aktif, ${accuracy}`;
    return;
  }
  els.modelChip.textContent = "ASR lokal belum dilatih";
}

async function refreshStatus() {
  if (state.statusPromise) return state.statusPromise;

  state.statusPromise = fetchJson("/api/asr/status")
    .then((status) => {
      applyAsrStatus(status.counts, status.model);
      return status;
    })
    .finally(() => {
      state.statusPromise = null;
    });

  return state.statusPromise;
}

async function handleSampleRecord() {
  if (state.sampleRecorder) {
    els.recordSampleBtn.classList.remove("is-recording");
    setBusy(els.recordSampleBtn, true, "Menyimpan...");
    const recorder = state.sampleRecorder;
    state.sampleRecorder = null;
    const blob = await recorder.stop();

    try {
      const label = els.sampleLabel.value;
      const data = await postAudio("/api/dataset/sample", blob, { label });
      els.sampleStatus.textContent = `Sampel ${data.display} tersimpan. Total label ini: ${data.count}.`;
      applyAsrStatus(data.counts);
      drawMfcc(data.mfcc);
    } catch (error) {
      els.sampleStatus.textContent = error.message;
    } finally {
      setBusy(els.recordSampleBtn, false, "Rekam Sampel");
    }
    return;
  }

  try {
    state.sampleRecorder = new WavRecorder(
      (seconds) => {
        els.sampleStatus.textContent = `Merekam sampel ${seconds} detik.`;
      },
      { maxSeconds: MAX_RECORD_SECONDS, onLimit: () => handleSampleRecord() },
    );
    await state.sampleRecorder.start();
    els.recordSampleBtn.classList.add("is-recording");
    els.recordSampleBtn.textContent = "Stop Sampel";
    els.sampleStatus.textContent = "Merekam sampel.";
  } catch (error) {
    state.sampleRecorder = null;
    els.sampleStatus.textContent = `Mikrofon gagal dibuka: ${error.message}`;
  }
}

async function handleSampleUpload() {
  const files = els.sampleFiles.files;
  if (!files.length) return;

  setBusy(els.uploadSampleBtn, true, "Mengunggah...");
  els.sampleStatus.textContent = "Menyimpan audio ke dataset lokal.";

  try {
    const label = els.sampleLabel.value;
    const data = await postDatasetFiles(files, label);
    const failedText = data.failed_count
      ? ` ${data.failed_count} file gagal dipakai.`
      : "";
    els.sampleStatus.textContent = `${data.saved_count} sampel ${data.display} tersimpan. Total label ini: ${data.count}.${failedText}`;
    applyAsrStatus(data.counts);
    drawMfcc(data.mfcc);
  } catch (error) {
    els.sampleStatus.textContent = error.message;
  } finally {
    els.sampleFiles.value = "";
    setBusy(els.uploadSampleBtn, false, "Upload Audio");
  }
}

async function handleTrain() {
  setBusy(els.trainBtn, true, "Melatih...");
  els.sampleStatus.textContent = "Model sedang dilatih dari dataset lokal.";
  try {
    const result = await fetchJson("/api/asr/train", { method: "POST" });
    const accuracy = result.metadata.accuracy === null
      ? "validasi dilewati karena sampel belum cukup merata"
      : `akurasi validasi ${Math.round(result.metadata.accuracy * 100)}%`;
    els.sampleStatus.textContent = `Model berhasil dilatih dari ${result.metadata.sample_count} sampel, ${accuracy}.`;
    applyAsrStatus(state.counts, { available: true, accuracy: result.metadata.accuracy });
  } catch (error) {
    els.sampleStatus.textContent = error.message;
  } finally {
    setBusy(els.trainBtn, false, "Latih Model");
  }
}

async function handlePredictRecord() {
  if (state.predictRecorder) {
    els.recordPredictBtn.classList.remove("is-recording");
    setBusy(els.recordPredictBtn, true, "Memproses...");
    const recorder = state.predictRecorder;
    state.predictRecorder = null;
    const blob = await recorder.stop();

    try {
      const result = await postAudio("/api/asr/predict", blob);
      renderPrediction(result);
      drawMfcc(result.mfcc);
      if (els.autoSpeakToggle.checked) {
        await synthesizeText(result.display, true);
      }
    } catch (error) {
      els.predictStatus.textContent = error.message;
    } finally {
      setBusy(els.recordPredictBtn, false, "Rekam Uji");
    }
    return;
  }

  try {
    state.predictRecorder = new WavRecorder(
      (seconds) => {
        els.predictStatus.textContent = `Merekam uji ${seconds} detik.`;
      },
      { maxSeconds: MAX_RECORD_SECONDS, onLimit: () => handlePredictRecord() },
    );
    await state.predictRecorder.start();
    els.recordPredictBtn.classList.add("is-recording");
    els.recordPredictBtn.textContent = "Stop Uji";
    els.predictStatus.textContent = "Merekam audio uji.";
  } catch (error) {
    state.predictRecorder = null;
    els.predictStatus.textContent = `Mikrofon gagal dibuka: ${error.message}`;
  }
}

function renderPrediction(result) {
  const confidencePercent = Math.round(result.confidence * 100);
  els.predictedWord.textContent = result.display;
  els.scientificName.textContent = result.scientific;
  els.confidenceFill.style.width = `${confidencePercent}%`;
  els.confidenceText.textContent = `Confidence ${confidencePercent}%`;
  els.predictStatus.textContent = `Prediksi selesai dari audio ${result.duration} detik.`;
  els.ttsText.value = result.display;
  els.flowerArt.innerHTML = flowerSvg(flowerByLabel[result.label]);
  renderProbabilities(result.top_predictions || []);
}

function renderProbabilities(predictions) {
  els.probabilityList.innerHTML = predictions
    .map((item) => {
      const percent = Math.round(item.confidence * 100);
      return `
        <div class="prob-row">
          <span>${item.display}</span>
          <div class="prob-track"><div style="width: ${percent}%"></div></div>
          <span>${percent}%</span>
        </div>
      `;
    })
    .join("");
}

function drawMfcc(matrix = state.lastMfcc) {
  state.lastMfcc = matrix;
  const canvas = els.mfccCanvas;
  const context = canvas.getContext("2d");
  const rect = canvas.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.max(1, Math.floor(rect.width * dpr));
  canvas.height = Math.max(1, Math.floor(rect.height * dpr));
  context.scale(dpr, dpr);
  context.clearRect(0, 0, rect.width, rect.height);

  if (!matrix?.length || !matrix[0]?.length) {
    context.fillStyle = "#dfe7dc";
    context.font = "700 14px system-ui";
    context.fillText("MFCC belum tersedia", 18, 32);
    return;
  }

  const rows = matrix.length;
  const cols = matrix[0].length;
  let min = Infinity;
  let max = -Infinity;
  for (let row = 0; row < rows; row += 1) {
    for (let col = 0; col < cols; col += 1) {
      const value = matrix[row][col];
      if (value < min) min = value;
      if (value > max) max = value;
    }
  }
  const range = max - min || 1;
  const cellWidth = rect.width / cols;
  const cellHeight = rect.height / rows;

  for (let row = 0; row < rows; row += 1) {
    for (let col = 0; col < cols; col += 1) {
      const normalized = (matrix[row][col] - min) / range;
      context.fillStyle = heatColor(normalized);
      context.fillRect(col * cellWidth, row * cellHeight, Math.ceil(cellWidth), Math.ceil(cellHeight));
    }
  }
}

function scheduleMfccDraw() {
  if (state.resizeFrame) {
    window.cancelAnimationFrame(state.resizeFrame);
  }
  state.resizeFrame = window.requestAnimationFrame(() => {
    state.resizeFrame = null;
    drawMfcc();
  });
}

function heatColor(value) {
  const stops = [
    [20, 44, 64],
    [40, 120, 168],
    [242, 201, 76],
    [222, 93, 86],
  ];
  const scaled = Math.max(0, Math.min(1, value)) * (stops.length - 1);
  const index = Math.floor(scaled);
  const nextIndex = Math.min(stops.length - 1, index + 1);
  const mix = scaled - index;
  const color = stops[index].map((start, channel) => {
    const end = stops[nextIndex][channel];
    return Math.round(start + (end - start) * mix);
  });
  return `rgb(${color.join(",")})`;
}

function flowerSvg(flower = flowers[0]) {
  if (flower.label === "tulip") return tulipSvg(flower);
  if (flower.label === "teratai") return lotusSvg(flower);
  if (flower.label === "lily") return lilySvg(flower);

  const petals = Array.from({ length: flower.petals }, (_, index) => {
    const angle = (360 / flower.petals) * index;
    const radiusY = flower.label === "matahari" ? 64 : 54;
    const radiusX = flower.label === "melati" ? 28 : 24;
    return `<ellipse cx="210" cy="103" rx="${radiusX}" ry="${radiusY}" fill="${flower.color}" stroke="rgba(31,42,37,.18)" stroke-width="2" transform="rotate(${angle} 210 150)" />`;
  }).join("");

  const centerSize = flower.label === "matahari" ? 58 : 44;
  return `
    <svg viewBox="0 0 420 280" role="img" aria-label="${flower.name}">
      <rect width="420" height="280" fill="#eef5ed" />
      <path d="M210 164 C208 196 196 218 174 246" fill="none" stroke="#2f8f5b" stroke-width="10" stroke-linecap="round" />
      <path d="M204 207 C172 190 143 192 119 216 C151 224 180 225 204 207Z" fill="#67b879" />
      <path d="M214 218 C245 197 275 198 300 221 C270 231 239 232 214 218Z" fill="#4fa866" />
      ${petals}
      <circle cx="210" cy="150" r="${centerSize}" fill="${flower.accent}" stroke="rgba(31,42,37,.2)" stroke-width="3" />
      <text x="210" y="259" text-anchor="middle" fill="#1f2a25" font-size="22" font-weight="800">${flower.name}</text>
    </svg>
  `;
}

function tulipSvg(flower) {
  return `
    <svg viewBox="0 0 420 280" role="img" aria-label="${flower.name}">
      <rect width="420" height="280" fill="#eef5ed" />
      <path d="M210 158 C205 196 194 222 174 248" fill="none" stroke="#2f8f5b" stroke-width="10" stroke-linecap="round" />
      <path d="M204 211 C166 193 138 198 111 226 C149 232 180 230 204 211Z" fill="#68b97b" />
      <path d="M214 224 C248 201 278 201 309 229 C274 238 239 237 214 224Z" fill="#4fa866" />
      <path d="M154 78 C177 82 196 104 210 145 C224 104 243 82 266 78 C272 134 251 176 210 184 C169 176 148 134 154 78Z" fill="${flower.color}" stroke="rgba(31,42,37,.2)" stroke-width="3" />
      <path d="M210 66 C229 92 238 128 210 165 C182 128 191 92 210 66Z" fill="${flower.accent}" opacity=".9" />
      <text x="210" y="259" text-anchor="middle" fill="#1f2a25" font-size="22" font-weight="800">${flower.name}</text>
    </svg>
  `;
}

function lotusSvg(flower) {
  const petals = Array.from({ length: flower.petals }, (_, index) => {
    const angle = -70 + (140 / (flower.petals - 1)) * index;
    return `<ellipse cx="210" cy="130" rx="24" ry="74" fill="${flower.color}" stroke="rgba(31,42,37,.16)" stroke-width="2" transform="rotate(${angle} 210 176)" />`;
  }).join("");
  return `
    <svg viewBox="0 0 420 280" role="img" aria-label="${flower.name}">
      <rect width="420" height="280" fill="#e9f6f4" />
      <path d="M42 218 C102 190 154 244 214 216 C269 191 320 197 378 222" fill="none" stroke="#2878a8" stroke-width="14" stroke-linecap="round" opacity=".55" />
      <ellipse cx="210" cy="220" rx="122" ry="24" fill="#79c47e" opacity=".9" />
      ${petals}
      <circle cx="210" cy="176" r="28" fill="${flower.accent}" />
      <text x="210" y="259" text-anchor="middle" fill="#1f2a25" font-size="22" font-weight="800">${flower.name}</text>
    </svg>
  `;
}

function lilySvg(flower) {
  const petals = [0, 60, 120, 180, 240, 300]
    .map((angle) => `<ellipse cx="210" cy="98" rx="28" ry="78" fill="${flower.color}" stroke="rgba(31,42,37,.2)" stroke-width="2" transform="rotate(${angle} 210 156)" />`)
    .join("");
  return `
    <svg viewBox="0 0 420 280" role="img" aria-label="${flower.name}">
      <rect width="420" height="280" fill="#eef5ed" />
      <path d="M210 168 C206 198 192 224 164 248" fill="none" stroke="#2f8f5b" stroke-width="10" stroke-linecap="round" />
      <path d="M205 216 C168 198 137 205 110 230 C147 237 179 235 205 216Z" fill="#68b97b" />
      ${petals}
      <path d="M190 150 L230 150 M210 132 L210 178" stroke="${flower.accent}" stroke-width="5" stroke-linecap="round" />
      <circle cx="210" cy="156" r="20" fill="#ffd166" />
      <text x="210" y="259" text-anchor="middle" fill="#1f2a25" font-size="22" font-weight="800">${flower.name}</text>
    </svg>
  `;
}

function setupSegments(group, stateKey) {
  group.querySelectorAll(".segment").forEach((button) => {
    button.addEventListener("click", () => {
      group.querySelectorAll(".segment").forEach((item) => item.classList.remove("active"));
      button.classList.add("active");
      state[stateKey] = button.dataset.value;
    });
  });
}

async function synthesizeText(text = els.ttsText.value, fromAsr = false) {
  const cleanText = text.trim();
  if (!cleanText) {
    els.ttsStatus.textContent = "Teks tidak boleh kosong.";
    return;
  }

  setBusy(els.speakBtn, true, "Membuat Audio...");
  els.ttsStatus.textContent = fromAsr ? "Membuat suara dari hasil ASR." : "Membuat suara TTS.";

  try {
    const result = await fetchJson("/api/tts/synthesize", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        text: cleanText,
        gender: state.gender,
        speed: state.speed,
      }),
    });
    els.ttsAudio.src = result.audio_url;
    els.ttsAudio.play().catch(() => undefined);
    els.downloadLink.href = result.audio_url;
    els.downloadLink.download = result.filename;
    els.downloadLink.classList.remove("disabled");
    els.ttsStatus.textContent = `Audio ${result.format.toUpperCase()} siap: ${result.voice}.`;
  } catch (error) {
    els.ttsStatus.textContent = error.message;
  } finally {
    setBusy(els.speakBtn, false, TTS_BUTTON_LABEL);
  }
}

function bindEvents() {
  els.refreshBtn.addEventListener("click", () => refreshStatus().catch((error) => {
    els.sampleStatus.textContent = error.message;
  }));
  els.sampleLabel.addEventListener("change", () => renderDatasetGrid(state.counts));
  els.datasetGrid.addEventListener("click", (event) => {
    const target = event.target instanceof Element ? event.target : null;
    const button = target?.closest(".flower-pill");
    if (!button) return;
    els.sampleLabel.value = button.dataset.label;
    renderDatasetGrid(state.counts);
  });
  els.recordSampleBtn.addEventListener("click", handleSampleRecord);
  els.uploadSampleBtn.addEventListener("click", () => els.sampleFiles.click());
  els.sampleFiles.addEventListener("change", handleSampleUpload);
  els.trainBtn.addEventListener("click", handleTrain);
  els.recordPredictBtn.addEventListener("click", handlePredictRecord);
  els.speakBtn.addEventListener("click", () => synthesizeText());
  setupSegments(els.genderGroup, "gender");
  setupSegments(els.speedGroup, "speed");
  window.addEventListener("resize", scheduleMfccDraw);
}

function boot() {
  initFlowerOptions();
  applyAsrStatus(state.counts, null);
  els.flowerArt.innerHTML = flowerSvg(flowers[0]);
  drawMfcc(null);
  bindEvents();
  refreshStatus().catch((error) => {
    els.sampleStatus.textContent = error.message;
  });
}

boot();
