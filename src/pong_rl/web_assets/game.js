"use strict";

const canvas = document.querySelector("#court");
const ctx = canvas.getContext("2d");
const picker = document.querySelector("#model");
const statusText = document.querySelector("#status");
const scorePlayer = document.querySelector("#player-score");
const scoreModel = document.querySelector("#model-score");
const pauseButton = document.querySelector("#pause");

const DX = 0.055, DY = 0.070, HALF = 0.14;
const MODEL_SPEED = 0.075, HUMAN_SPEED = 0.09, MAX_STEPS = 300;
const DT = 1000 / 15;
let weights = null, observation = null, previousObservation = null;
let scores = { player: 0, model: 0 };
let steps = 0, finished = false, running = false, paused = false;
let nextPointAt = 0, lastFrame = 0, accumulator = 0;
const keys = new Set();

function clamp(value, lower, upper) { return Math.min(upper, Math.max(lower, value)); }
function reflect(y, vy) {
  if (y <= 0) return [-y, Math.abs(vy)];
  if (y >= 1) return [2 - y, -Math.abs(vy)];
  return [y, vy];
}
function randomObservation() {
  return new Float32Array([0.5, 0.15 + Math.random() * 0.70,
    Math.random() < 0.5 ? -1 : 1, Math.random() * 2 - 1, 0.5, 0.5]);
}
function resetPoint() {
  observation = randomObservation();
  previousObservation = observation;
  accumulator = 0;
  steps = 0;
  finished = false;
}
function resetGame() {
  scores = { player: 0, model: 0 };
  scorePlayer.textContent = "0";
  scoreModel.textContent = "0";
  resetPoint();
  paused = false;
  pauseButton.textContent = "PAUSA";
  statusText.textContent = "";
  running = true;
}

function dense(input, layer) {
  const { weight, bias } = layer;
  const output = new Float32Array(bias.length);
  for (let row = 0; row < bias.length; row++) {
    let value = Math.fround(bias[row]);
    for (let col = 0; col < input.length; col++)
      value = Math.fround(value + Math.fround(input[col] * weight[row][col]));
    output[row] = value;
  }
  return output;
}
function chooseAction(obs) {
  let q = dense(obs, weights.layers[0]);
  for (let i = 0; i < q.length; i++) q[i] = Math.max(0, q[i]);
  q = dense(q, weights.layers[1]);
  for (let i = 0; i < q.length; i++) q[i] = Math.max(0, q[i]);
  q = dense(q, weights.layers[2]);
  let best = 0;
  for (let i = 1; i < q.length; i++) if (q[i] > q[best]) best = i;
  return best;
}

function tick() {
  const startObservation = observation;
  let [x, y, vx, vy, left, right] = observation;
  const modelAction = chooseAction(observation);
  const rightAction = (keys.has("arrowdown") || keys.has("s") ? 1 : 0)
    - (keys.has("arrowup") || keys.has("w") ? 1 : 0);
  left = clamp(left + MODEL_SPEED * (modelAction - 1), HALF, 1 - HALF);
  right = clamp(right + HUMAN_SPEED * rightAction, HALF, 1 - HALF);
  const plane = vx > 0 ? 1 : 0;
  const contact = (plane - x) / (DX * vx);
  let reward = 0;
  if (contact <= 1) {
    [y, vy] = reflect(y + DY * vy * contact, vy);
    x = plane;
    const paddle = vx > 0 ? right : left;
    const offset = (y - paddle) / HALF;
    if (Math.abs(offset) > 1) reward = vx > 0 ? 1 : -1;
    else {
      vx = -vx;
      vy = clamp(0.35 * vy + 0.85 * offset, -1, 1);
      x += DX * vx * (1 - contact);
      [y, vy] = reflect(y + DY * vy * (1 - contact), vy);
    }
  } else {
    x += DX * vx;
    [y, vy] = reflect(y + DY * vy, vy);
  }
  previousObservation = startObservation;
  observation = new Float32Array([x, y, vx, vy, left, right]);
  steps++;
  if (reward || steps >= MAX_STEPS) finishPoint(reward);
}

function finishPoint(reward) {
  finished = true;
  if (reward > 0) scores.model++;
  else if (reward < 0) scores.player++;
  scorePlayer.textContent = String(scores.player);
  scoreModel.textContent = String(scores.model);
  statusText.textContent = reward > 0 ? "PUNTO DQN" : reward < 0 ? "PUNTO TÚ" : "TIEMPO";
  nextPointAt = performance.now() + 1050;
}

function draw() {
  const w = canvas.clientWidth, h = canvas.clientHeight;
  ctx.clearRect(0, 0, w, h);
  const x0 = Math.min(20, w * 0.035), y0 = Math.min(16, h * 0.045);
  const x1 = w - x0, y1 = h - y0;
  ctx.fillStyle = "#000";
  ctx.fillRect(0, 0, w, h);
  ctx.strokeStyle = "#fff";
  ctx.lineWidth = 2;
  ctx.strokeRect(x0 + 0.5, y0 + 0.5, x1 - x0 - 1, y1 - y0 - 1);
  ctx.setLineDash([8, 10]);
  ctx.beginPath(); ctx.moveTo(w / 2, y0 + 2); ctx.lineTo(w / 2, y1 - 2); ctx.stroke();
  ctx.setLineDash([]);
  if (!observation) return;
  const alpha = running && !paused && !finished && previousObservation
    ? accumulator / DT : 1;
  const visual = previousObservation
    ? observation.map((value, i) => previousObservation[i] + (value - previousObservation[i]) * alpha)
    : observation;
  const [, y, , , left, right] = visual;
  ctx.fillStyle = "#fff";
  const courtHeight = y1 - y0;
  const paddleWidth = Math.max(6, Math.min(13, w * 0.012));
  const paddleHeight = 2 * HALF * courtHeight;
  ctx.fillRect(x0 + 14, y0 + left * courtHeight - paddleHeight / 2, paddleWidth, paddleHeight);
  ctx.fillRect(x1 - 14 - paddleWidth, y0 + right * courtHeight - paddleHeight / 2,
    paddleWidth, paddleHeight);
  const ballSize = Math.max(6, Math.min(12, Math.min(w, h) * 0.018));
  ctx.fillRect(x0 + visual[0] * (x1 - x0) - ballSize / 2,
    y0 + y * courtHeight - ballSize / 2, ballSize, ballSize);
}

function resizeCanvas() {
  const { width, height } = canvas.getBoundingClientRect();
  const scale = window.devicePixelRatio || 1;
  canvas.width = Math.max(1, Math.round(width * scale));
  canvas.height = Math.max(1, Math.round(height * scale));
  ctx.setTransform(scale, 0, 0, scale, 0, 0);
}

function frame(now) {
  if (!lastFrame) lastFrame = now;
  const elapsed = Math.min(now - lastFrame, 100);
  lastFrame = now;
  if (running && !paused && !finished) {
    accumulator += elapsed;
    while (accumulator >= DT && !finished) {
      tick();
      accumulator -= DT;
      if (finished) accumulator = 0;
    }
  } else if (running && !paused && finished && now >= nextPointAt) {
    resetPoint();
    statusText.textContent = "";
  }
  draw();
  requestAnimationFrame(frame);
}

async function loadModels() {
  try {
    const response = await fetch("models/index.json");
    if (!response.ok) throw new Error("No se pudo consultar la lista de modelos.");
    const data = await response.json();
    picker.replaceChildren();
    for (const model of data.models) {
      const option = document.createElement("option");
      option.value = model.id; option.textContent = model.label;
      picker.append(option);
    }
    picker.disabled = false;
    if (!data.models.length) {
      statusText.textContent = "SIN MODELOS";
      return;
    }
    await loadSelectedModel();
  } catch (error) {
    statusText.textContent = "SIN CONEXIÓN";
  }
}
async function loadSelectedModel() {
  picker.disabled = true;
  running = false;
  statusText.textContent = "CARGANDO";
  try {
    const response = await fetch(`models/${encodeURIComponent(picker.value)}.json`);
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "Error al cargar la política.");
    weights = data;
    picker.disabled = false;
    scores = { player: 0, model: 0 };
    scorePlayer.textContent = "0"; scoreModel.textContent = "0";
    resetPoint();
    paused = false;
    pauseButton.textContent = "PAUSA";
    statusText.textContent = "";
    running = true;
  } catch (error) {
    picker.disabled = false;
    statusText.textContent = "ERROR";
  }
}

document.querySelector("#reset").addEventListener("click", () => {
  if (weights) resetGame();
});
pauseButton.addEventListener("click", () => {
  if (!running) return;
  paused = !paused;
  previousObservation = observation;
  accumulator = 0;
  pauseButton.textContent = paused ? "SEGUIR" : "PAUSA";
  statusText.textContent = paused ? "PAUSA" : "";
});
picker.addEventListener("change", loadSelectedModel);
window.addEventListener("keydown", event => {
  const key = event.key.toLowerCase();
  if (["arrowup", "arrowdown", "w", "s", " "].includes(key)) event.preventDefault();
  keys.add(key);
});
window.addEventListener("keyup", event => keys.delete(event.key.toLowerCase()));
window.addEventListener("blur", () => keys.clear());

resetPoint();
resizeCanvas();
window.addEventListener("resize", resizeCanvas);
requestAnimationFrame(frame);
loadModels();
