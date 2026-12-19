"use strict";

const API_BASE = (window.VOXSENSE_API_URL || "http://127.0.0.1:8000").replace(/\/$/, "");
const MAX_FILE_BYTES = 30 * 1024 * 1024;
const ACCEPTED_EXTENSIONS = [".wav", ".mp3", ".flac", ".ogg", ".m4a"];
const EMOTION_DESCRIPTIONS = {
  Neutral: "A relatively even vocal expression.",
  Calm: "A gentle, relaxed vocal expression.",
  Happy: "An upbeat expression with positive energy.",
  Sad: "A subdued expression that may carry a low mood.",
  Angry: "An intense expression that may convey frustration.",
  Fearful: "An apprehensive expression that may signal worry.",
  Disgust: "An aversive expression associated with strong dislike.",
  Surprised: "A sudden expressive response to something unexpected."
};

const $ = (id) => document.getElementById(id);
const input = $("audioInput");
const dropzone = $("dropzone");
const analyzeButton = $("analyzeButton");
let selectedFile = null;
let previewUrl = null;
let isAnalyzing = false;

function buildWaveform(target, count) {
  target.innerHTML = "";
  for (let i = 0; i < count; i++) {
    const bar = document.createElement("span");
    const height = 10 + Math.abs(Math.sin(i * 0.61) * Math.cos(i * 0.17)) * 75;
    bar.style.height = `${height}px`;
    bar.style.animationDelay = `${(i % 11) * 0.07}s`;
    target.appendChild(bar);
  }
}
buildWaveform($("heroWave"), 58);

function showError(message) {
  $("uploadError").textContent = message;
  $("uploadError").classList.remove("hidden");
}
function clearError() {
  $("uploadError").textContent = "";
  $("uploadError").classList.add("hidden");
}
function formatBytes(bytes) {
  return bytes < 1024 * 1024 ? `${(bytes / 1024).toFixed(0)} KB` : `${(bytes / 1024 / 1024).toFixed(2)} MB`;
}
function isSupported(file) {
  const name = file.name.toLowerCase();
  return ACCEPTED_EXTENSIONS.some((extension) => name.endsWith(extension));
}
function selectFile(file) {
  clearError();
  if (!file) return;
  if (!isSupported(file)) {
    showError(`Unsupported format. Please choose ${ACCEPTED_EXTENSIONS.join(", ")}.`);
    return;
  }
  if (file.size === 0) {
    showError("This file is empty. Choose a recording with audio.");
    return;
  }
  if (file.size > MAX_FILE_BYTES) {
    showError("This recording is larger than the 30 MB upload limit.");
    return;
  }
  selectedFile = file;
  $("fileName").textContent = file.name;
  $("fileDetails").textContent = `${formatBytes(file.size)} · Audio recording`;
  $("fileCard").classList.remove("hidden");
  $("dropzone").classList.add("hidden");
  $("audioPreview").classList.remove("hidden");
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = URL.createObjectURL(file);
  $("audioPreview").src = previewUrl;
  analyzeButton.disabled = false;
  resetResults();
}
function removeFile() {
  selectedFile = null;
  input.value = "";
  $("fileCard").classList.add("hidden");
  $("dropzone").classList.remove("hidden");
  $("audioPreview").pause();
  $("audioPreview").removeAttribute("src");
  $("audioPreview").classList.add("hidden");
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = null;
  analyzeButton.disabled = true;
  clearError();
  resetResults();
}
function resetResults() {
  $("emptyState").classList.remove("hidden");
  $("loadingState").classList.add("hidden");
  $("results").classList.add("hidden");
  $("resultState").textContent = "AWAITING AUDIO";
}
function setApiStatus(online, message) {
  $("apiLight").classList.toggle("online", online);
  $("apiStatus").textContent = message;
}
async function checkApi() {
  try {
    const response = await fetch(`${API_BASE}/health`, { method: "GET" });
    if (!response.ok) throw new Error("API unavailable");
    setApiStatus(true, "VoxSense API connected");
  } catch {
    setApiStatus(false, "API not reachable — start the FastAPI backend");
  }
}
function setLoadingStage(stage, message) {
  $("loadingMessage").textContent = message;
  const labels = document.querySelectorAll(".loading-steps span");
  labels.forEach((label, index) => label.classList.toggle("active", index <= stage));
}
function showLoading() {
  $("emptyState").classList.add("hidden");
  $("results").classList.add("hidden");
  $("loadingState").classList.remove("hidden");
  $("resultState").textContent = "ANALYZING";
  setLoadingStage(0, "Preparing audio features");
  // These are descriptive UI stages, not claims about backend progress.
  window.setTimeout(() => {
    if (isAnalyzing) setLoadingStage(1, "Running the trained ensemble");
  }, 900);
  window.setTimeout(() => {
    if (isAnalyzing) setLoadingStage(2, "Preparing the model response");
  }, 1800);
}
function renderResults(data) {
  if (!data || typeof data.emotion !== "string" || typeof data.score !== "number" || !data.scores || typeof data.scores !== "object") {
    throw new Error("The API returned an unexpected response. Check the backend response format.");
  }
  const entries = Object.entries(data.scores).filter(([, value]) => Number.isFinite(Number(value)));
  if (entries.length !== 8) throw new Error("The API response must contain scores for all eight emotion classes.");

  $("dominantEmotion").textContent = data.emotion;
  $("dominantDescription").textContent = EMOTION_DESCRIPTIONS[data.emotion] || "Detected from the vocal signal.";
  $("dominantScore").textContent = `${(data.score * 100).toFixed(1)}%`;
  $("scoreRing").style.setProperty("--score", `${Math.max(0, Math.min(1, data.score)) * 100}%`);
  const scoreList = $("scoreList");
  scoreList.innerHTML = "";
  entries.sort((a, b) => Number(b[1]) - Number(a[1]));
  entries.forEach(([emotion, rawScore]) => {
    const score = Math.max(0, Math.min(1, Number(rawScore)));
    const row = document.createElement("div");
    row.className = "score-row";
    const name = document.createElement("span");
    name.className = "score-name";
    name.textContent = emotion;
    const track = document.createElement("div");
    track.className = "score-track";
    const fill = document.createElement("div");
    fill.className = "score-fill";
    fill.style.width = `${score * 100}%`;
    track.appendChild(fill);
    const value = document.createElement("span");
    value.className = "score-value";
    value.textContent = `${(score * 100).toFixed(1)}%`;
    row.append(name, track, value);
    scoreList.appendChild(row);
  });
  $("scoreNote").textContent = data.score_note || "Softmax scores are model scores, not calibrated probabilities of correctness.";
  $("loadingState").classList.add("hidden");
  $("results").classList.remove("hidden");
  $("resultState").textContent = "ANALYSIS COMPLETE";
}
async function analyze() {
  if (!selectedFile || isAnalyzing) return;
  isAnalyzing = true;
  analyzeButton.disabled = true;
  $("analyzeButton").innerHTML = "Analyzing <span>···</span>";
  clearError();
  showLoading();
  try {
    const body = new FormData();
    body.append("file", selectedFile, selectedFile.name);
    const response = await fetch(`${API_BASE}/predict`, { method: "POST", body });
    let payload;
    try { payload = await response.json(); } catch { throw new Error("The backend returned an unreadable response."); }
    if (!response.ok) throw new Error(payload.detail || `Analysis failed (HTTP ${response.status}).`);
    renderResults(payload);
  } catch (error) {
    $("loadingState").classList.add("hidden");
    $("emptyState").classList.remove("hidden");
    $("resultState").textContent = "ANALYSIS FAILED";
    showError(error.message || "Unable to analyze this recording. Please try again.");
  } finally {
    isAnalyzing = false;
    analyzeButton.disabled = !selectedFile;
    $("analyzeButton").innerHTML = "Analyze emotion <span>↗</span>";
  }
}

$("browseButton").addEventListener("click", (event) => { event.stopPropagation(); input.click(); });
dropzone.addEventListener("click", () => input.click());
dropzone.addEventListener("keydown", (event) => {
  if (event.key === "Enter" || event.key === " ") { event.preventDefault(); input.click(); }
});
input.addEventListener("change", () => selectFile(input.files[0]));
["dragenter", "dragover"].forEach((eventName) => dropzone.addEventListener(eventName, (event) => {
  event.preventDefault(); dropzone.classList.add("dragover");
}));
["dragleave", "drop"].forEach((eventName) => dropzone.addEventListener(eventName, (event) => {
  event.preventDefault(); dropzone.classList.remove("dragover");
}));
dropzone.addEventListener("drop", (event) => selectFile(event.dataTransfer.files[0]));
$("removeFile").addEventListener("click", removeFile);
analyzeButton.addEventListener("click", analyze);
$("analyzeAgain").addEventListener("click", () => { removeFile(); input.click(); });
$("menuToggle").addEventListener("click", () => {
  const nav = $("navLinks");
  const expanded = nav.classList.toggle("open");
  $("menuToggle").setAttribute("aria-expanded", String(expanded));
});
document.querySelectorAll("#navLinks a").forEach((link) => link.addEventListener("click", () => {
  $("navLinks").classList.remove("open");
  $("menuToggle").setAttribute("aria-expanded", "false");
}));
checkApi();
window.setInterval(checkApi, 30000);
