/* 表情挑戰：MediaPipe Face Landmarker 在瀏覽器裡偵測臉部動作，鏡頭畫面與照片都不會離開裝置。 */
import { FaceLandmarker, FilesetResolver, DrawingUtils } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs";

const WASM = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm";
const MODEL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task";
const $ = id => document.getElementById(id);
const avg = (...v) => v.reduce((a, b) => a + b, 0) / v.length;

/* 題目：用 52 種臉部動作（blendshapes）組合出每個表情的完成度；th 是過關門檻。
   有些動作（皺眉、挑眉、鼓臉頰）的 blendshape 數值偏弱，所以另外加 geo：
   和開局倒數時記下的「平常臉」比，用特徵點距離算出的完成度。兩者取較大的。 */
const CHALLENGES = [
  { id: "smile", name: "微笑", emoji: "😄", hint: "嘴角往兩邊上揚", th: 0.55, score: b => avg(b.mouthSmileLeft, b.mouthSmileRight) },
  { id: "surprise", name: "張嘴驚訝", emoji: "😮", hint: "嘴巴張大、眉毛往上", th: 0.45, score: b => 0.65 * b.jawOpen + 0.35 * b.browInnerUp },
  { id: "frown", name: "皺眉", emoji: "😠", hint: "把兩邊眉毛往中間壓", th: 0.45, score: b => avg(b.browDownLeft, b.browDownRight),
    geo: g => 0.7 * g.browLower / 0.10 + 0.7 * g.browSqueeze / 0.07 },
  { id: "pucker", name: "嘟嘴", emoji: "😗", hint: "嘴唇往前噘起", th: 0.6, score: b => b.mouthPucker },
  { id: "wink", name: "單眼眨眼", emoji: "😉", hint: "閉一隻眼，另一隻睜開", th: 0.45, score: b => Math.abs(b.eyeBlinkLeft - b.eyeBlinkRight) },
  { id: "puff", name: "鼓起臉頰", emoji: "🐡", hint: "閉上嘴，把空氣吹進臉頰", th: 0.18, score: b => b.cheekPuff,
    geo: (g, b) => (b.jawOpen < 0.3 && avg(b.mouthSmileLeft, b.mouthSmileRight) < 0.3 ? g.cheekWiden / 0.04 : 0) },
  { id: "brow", name: "挑眉", emoji: "🤨", hint: "把眉毛往上抬", th: 0.5, score: b => avg(b.browInnerUp, b.browOuterUpLeft, b.browOuterUpRight),
    geo: g => g.browRaise / 0.12 },
  { id: "press", name: "抿嘴", emoji: "😶", hint: "嘴唇往內收、壓緊", th: 0.4, score: b => Math.max(avg(b.mouthPressLeft, b.mouthPressRight), avg(b.mouthRollLower, b.mouthRollUpper)) },
];
/* 完成度：1 代表剛好過關。g 是和平常臉比較的幾何變化，沒有平常臉（例如照片模式）時只看 blendshape */
const ratioOf = (c, b, g) => Math.max(c.score(b) / c.th, c.geo && g ? c.geo(g, b) : 0);

/* ---------- 臉部幾何：MediaPipe 478 點的編號 ---------- */
const P = { rEyeOut: 33, rEyeIn: 133, lEyeIn: 362, lEyeOut: 263, rBrow: [105, 66], lBrow: [334, 296], rBrowIn: 107, lBrowIn: 336, cheeks: [[58, 288], [132, 361], [205, 425]] };
function measure(lm, aspect) {
  const pt = i => ({ x: lm[i].x * aspect, y: lm[i].y });
  const dist = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);
  const mid = (a, b) => ({ x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 });
  const unit = dist(pt(P.rEyeOut), pt(P.lEyeOut)); // 兩眼外眼角的距離當單位，離鏡頭遠近就不影響
  // 眉毛到「眼角連線中點」的距離：用眼角不用眼皮，眨眼才不會被當成挑眉
  const rEye = mid(pt(P.rEyeOut), pt(P.rEyeIn)), lEye = mid(pt(P.lEyeIn), pt(P.lEyeOut));
  const browH = avg(...P.rBrow.map(i => dist(pt(i), rEye)), ...P.lBrow.map(i => dist(pt(i), lEye))) / unit;
  const browGap = dist(pt(P.rBrowIn), pt(P.lBrowIn)) / unit;
  const cheekW = avg(...P.cheeks.map(([a, b]) => dist(pt(a), pt(b)))) / unit;
  return { browH, browGap, cheekW };
}
const median = v => { const a = [...v].sort((x, y) => x - y); return a[Math.floor(a.length / 2)]; };
function compare(m, base) {
  if (!m || !base) return null;
  const pos = v => Math.max(0, v);
  return {
    browRaise: pos(m.browH / base.browH - 1),
    browLower: pos(1 - m.browH / base.browH),
    browSqueeze: pos(1 - m.browGap / base.browGap),
    cheekWiden: pos(m.cheekW / base.cheekW - 1),
  };
}

const ROUNDS = 8, TIME_LIMIT = 6000, HOLD_NEEDED = 1000, GOAL_AT = 87; // 量表的虛線在 87% 的位置

const NAMES = {
  _neutral: "沒有表情", browDownLeft: "左眉下壓", browDownRight: "右眉下壓", browInnerUp: "眉心上揚", browOuterUpLeft: "左眉外側上揚", browOuterUpRight: "右眉外側上揚",
  cheekPuff: "鼓臉頰", cheekSquintLeft: "左臉頰上提", cheekSquintRight: "右臉頰上提", eyeBlinkLeft: "左眼閉起", eyeBlinkRight: "右眼閉起",
  eyeLookDownLeft: "左眼往下看", eyeLookDownRight: "右眼往下看", eyeLookInLeft: "左眼往內看", eyeLookInRight: "右眼往內看", eyeLookOutLeft: "左眼往外看", eyeLookOutRight: "右眼往外看",
  eyeLookUpLeft: "左眼往上看", eyeLookUpRight: "右眼往上看", eyeSquintLeft: "左眼瞇起", eyeSquintRight: "右眼瞇起", eyeWideLeft: "左眼睜大", eyeWideRight: "右眼睜大",
  jawForward: "下巴前推", jawLeft: "下巴偏左", jawRight: "下巴偏右", jawOpen: "張嘴", mouthClose: "閉嘴", mouthDimpleLeft: "左嘴角後拉", mouthDimpleRight: "右嘴角後拉",
  mouthFrownLeft: "左嘴角下垂", mouthFrownRight: "右嘴角下垂", mouthFunnel: "嘴成圓形", mouthLeft: "嘴往左", mouthRight: "嘴往右", mouthLowerDownLeft: "左下唇下拉", mouthLowerDownRight: "右下唇下拉",
  mouthPressLeft: "左側抿嘴", mouthPressRight: "右側抿嘴", mouthPucker: "嘟嘴", mouthRollLower: "下唇內捲", mouthRollUpper: "上唇內捲", mouthShrugLower: "下唇上推", mouthShrugUpper: "上唇上推",
  mouthSmileLeft: "左嘴角上揚", mouthSmileRight: "右嘴角上揚", mouthStretchLeft: "左嘴角橫拉", mouthStretchRight: "右嘴角橫拉", mouthUpperUpLeft: "左上唇上提", mouthUpperUpRight: "右上唇上提",
  noseSneerLeft: "左側皺鼻", noseSneerRight: "右側皺鼻",
};

let fileset, videoMarker, imageMarker, stream, raf, drawer;
let lastVideoTime = -1, lastBlend = null, lastMeasure = null, faceSeen = false;
let baseline = null, calib = [];       // 平常臉：開局倒數時收集的量測取中位數
const DEBUG = new URLSearchParams(location.search).has("debug");
const game = { runId: 0, phase: "idle", order: [], round: 0, start: 0, hold: 0, total: 0, combo: 0, results: [], history: [], lastTick: 0 };

function status(id, msg, error = false) { $(id).textContent = msg; $(id).classList.toggle("error", error); }
const toMap = cats => Object.fromEntries(cats.map(c => [c.categoryName, c.score]));

async function getFileset() { return fileset ??= await FilesetResolver.forVisionTasks(WASM); }
async function createMarker(runningMode) {
  const base = { outputFaceBlendshapes: true, runningMode, numFaces: 1 };
  try { return await FaceLandmarker.createFromOptions(await getFileset(), { ...base, baseOptions: { modelAssetPath: MODEL, delegate: "GPU" } }); }
  catch { return FaceLandmarker.createFromOptions(await getFileset(), { ...base, baseOptions: { modelAssetPath: MODEL, delegate: "CPU" } }); }
}

/* ---------- 鏡頭闖關 ---------- */
async function startCamera() {
  $("start").disabled = true;
  try {
    if (!navigator.mediaDevices?.getUserMedia) throw Object.assign(new Error(), { name: "Unsupported" });
    status("cover-status", "正在載入 AI 模型（約 4 MB）…");
    videoMarker ??= await createMarker("VIDEO");
    status("cover-status", "請允許瀏覽器使用鏡頭…");
    stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "user", width: { ideal: 960 }, height: { ideal: 720 } }, audio: false });
    $("video").srcObject = stream; await $("video").play();
    $("overlay").width = $("video").videoWidth; $("overlay").height = $("video").videoHeight;
    drawer = new DrawingUtils($("overlay").getContext("2d"));
    $("cover").hidden = true; status("cover-status", "");
    loop(); newGame();
  } catch (error) {
    const msg = { NotAllowedError: "沒有拿到鏡頭權限。可以在網址列旁重新允許，或改用上方的「用照片練習」。",
      NotFoundError: "找不到鏡頭。可以改用上方的「用照片練習」。", NotReadableError: "鏡頭正被其他程式使用，關掉後再試一次。",
      Unsupported: "這個瀏覽器不支援鏡頭，請改用新版 Chrome、Edge 或 Safari。" }[error.name] || `沒辦法開始：${error.message || "請重新整理後再試"}`;
    status("cover-status", msg, true); stopCamera(false);
  } finally { $("start").disabled = false; }
}
function stopCamera(showCover = true) {
  cancelAnimationFrame(raf); stream?.getTracks().forEach(t => t.stop()); stream = null; game.runId++; game.phase = "idle";
  if (showCover) { $("cover").hidden = false; ["hud", "countdown", "sticker", "quit"].forEach(id => { $(id).hidden = true; }); }
}

function loop() {
  const video = $("video");
  if (video.readyState >= 2 && video.currentTime !== lastVideoTime) {
    lastVideoTime = video.currentTime;
    const res = videoMarker.detectForVideo(video, performance.now());
    const ctx = $("overlay").getContext("2d"); ctx.clearRect(0, 0, ctx.canvas.width, ctx.canvas.height);
    faceSeen = Boolean(res.faceLandmarks?.length);
    if (faceSeen) {
      lastBlend = toMap(res.faceBlendshapes[0].categories);
      lastMeasure = measure(res.faceLandmarks[0], video.videoWidth / video.videoHeight);
      if (calibrating() && lastMeasure) calib.push(lastMeasure);
      if ($("mesh").checked) {
        const lm = res.faceLandmarks[0];
        drawer.drawConnectors(lm, FaceLandmarker.FACE_LANDMARKS_TESSELATION, { color: "rgba(255,255,255,.35)", lineWidth: 0.6 });
        drawer.drawConnectors(lm, FaceLandmarker.FACE_LANDMARKS_LIPS, { color: "#ff7eb6", lineWidth: 2 });
        drawer.drawConnectors(lm, FaceLandmarker.FACE_LANDMARKS_LEFT_EYEBROW, { color: "#ffe36d", lineWidth: 2 });
        drawer.drawConnectors(lm, FaceLandmarker.FACE_LANDMARKS_RIGHT_EYEBROW, { color: "#ffe36d", lineWidth: 2 });
        drawer.drawConnectors(lm, FaceLandmarker.FACE_LANDMARKS_LEFT_EYE, { color: "#7fdcc6", lineWidth: 2 });
        drawer.drawConnectors(lm, FaceLandmarker.FACE_LANDMARKS_RIGHT_EYE, { color: "#7fdcc6", lineWidth: 2 });
      }
    } else { lastBlend = null; lastMeasure = null; }
  }
  // 倒數時沒拍到臉：用進入遊戲後最先拍到的 20 幀當平常臉
  if (!baseline && game.phase === "play" && lastMeasure && calib.length < 20) { calib.push(lastMeasure); if (calib.length >= 20) setBaseline(); }
  tick(performance.now());
  if (DEBUG) showDebug();
  raf = requestAnimationFrame(loop);
}

function calibrating() { return game.phase === "countdown" && game.round === 0 && !baseline; }
function setBaseline() {
  if (!calib.length) return;
  baseline = Object.fromEntries(Object.keys(calib[0]).map(k => [k, median(calib.map(m => m[k]))]));
}
function showDebug() {
  let el = $("debug");
  if (!el) { el = document.createElement("pre"); el.id = "debug"; el.className = "debug"; document.body.append(el); }
  const g = compare(lastMeasure, baseline), b = lastBlend;
  const f = v => (v * 100).toFixed(1).padStart(5);
  el.textContent = !b ? "沒有偵測到臉" : [
    `平常臉 ${baseline ? "已記錄" : `收集中（${calib.length}）`}`,
    g ? `挑眉 +${f(g.browRaise)}%  眉下壓 ${f(g.browLower)}%  眉靠近 ${f(g.browSqueeze)}%  臉頰變寬 ${f(g.cheekWiden)}%` : "",
    `browDown ${f(avg(b.browDownLeft, b.browDownRight))}  browUp ${f(avg(b.browInnerUp, b.browOuterUpLeft, b.browOuterUpRight))}  cheekPuff ${f(b.cheekPuff)}  jawOpen ${f(b.jawOpen)}`,
    ...CHALLENGES.map(c => `${c.name.padEnd(5, "　")} ${f(ratioOf(c, b, g))}%`),
  ].filter(Boolean).join("\n");
}
function shuffle(list) { const a = [...list]; for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; } return a; }
function newGame() {
  game.runId++;
  baseline = null; calib = []; // 每局重新記一次平常臉（光線、位置可能變了）
  Object.assign(game, { order: shuffle(CHALLENGES).slice(0, ROUNDS), round: 0, total: 0, combo: 0, results: [], history: [] });
  $("result").hidden = true; $("game").hidden = false; $("hud").hidden = false; $("quit").hidden = false;
  $("score-label").textContent = "0 分"; showTarget(game.order[0]);
  $("t-hint").textContent = "倒數時請放鬆、正對鏡頭，AI 會先記住你平常的臉";
  countdown(3, () => { setBaseline(); beginRound(); });
}
function showTarget(c) {
  $("t-emoji").textContent = c.emoji; $("t-name").textContent = c.name; $("t-hint").textContent = c.hint;
  $("t-emoji").classList.remove("bump"); void $("t-emoji").offsetWidth; $("t-emoji").classList.add("bump");
}
function countdown(n, done) {
  game.phase = "countdown"; const el = $("countdown"); el.hidden = false; const id = game.runId;
  const step = k => {
    if (id !== game.runId) { el.hidden = true; return; }
    if (k === 0) { el.hidden = true; done(); return; }
    el.textContent = k; el.classList.remove("pop"); void el.offsetWidth; el.classList.add("pop");
    setTimeout(() => step(k - 1), 700);
  };
  step(n);
}
function beginRound() {
  Object.assign(game, { phase: "play", start: performance.now(), hold: 0, history: [], lastTick: performance.now() });
  $("round-label").textContent = `第 ${game.round + 1} / ${ROUNDS} 關`;
}
function setMeter(ratio) {
  const pct = Math.min(100, ratio * GOAL_AT);
  $("meter-fill").style.width = `${pct}%`; $("meter-fill").classList.toggle("ok", ratio >= 1);
  $("meter-value").textContent = `${Math.round(Math.min(ratio, 1) * 100)}%`; $("meter").setAttribute("aria-valuenow", String(Math.round(Math.min(ratio, 1) * 100)));
}
function tick(now) {
  if (game.phase !== "play") return;
  const c = game.order[game.round], dt = now - game.lastTick; game.lastTick = now;
  const elapsed = now - game.start, ratio = lastBlend ? ratioOf(c, lastBlend, compare(lastMeasure, baseline)) : 0;
  setMeter(ratio);
  $("time-left").textContent = `${Math.max(0, (TIME_LIMIT - elapsed) / 1000).toFixed(1)} 秒`;
  $("t-hint").textContent = faceSeen ? c.hint : "找不到臉：正對鏡頭、讓光線亮一點";
  game.hold = ratio >= 1 ? game.hold + dt : Math.max(0, game.hold - dt * 2);
  $("hold-fill").style.width = `${Math.min(100, game.hold / HOLD_NEEDED * 100)}%`;
  game.history.push([elapsed, Math.min(ratio, 1.3)]); drawSpark(c);
  if (game.hold >= HOLD_NEEDED) finishRound(true, elapsed);
  else if (elapsed >= TIME_LIMIT) finishRound(false, TIME_LIMIT);
}
function drawSpark() {
  const cv = $("spark"), ctx = cv.getContext("2d"), W = cv.width, H = cv.height, end = game.history.at(-1)?.[0] ?? 0;
  ctx.clearRect(0, 0, W, H);
  const y = v => H - 6 - (H - 12) * Math.min(v, 1.3) / 1.3, goal = y(1);
  ctx.setLineDash([5, 4]); ctx.strokeStyle = "#2d2833"; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.moveTo(0, goal); ctx.lineTo(W, goal); ctx.stroke(); ctx.setLineDash([]);
  ctx.beginPath(); ctx.lineWidth = 3; ctx.strokeStyle = "#ff7eb6"; ctx.lineJoin = "round";
  game.history.filter(([t]) => t >= end - 3000).forEach(([t, v], i) => { const x = W - (end - t) / 3000 * W; i ? ctx.lineTo(x, y(v)) : ctx.moveTo(x, y(v)); });
  ctx.stroke();
}
function snapshot() {
  const v = $("video"), s = Math.min(v.videoWidth, v.videoHeight), c = document.createElement("canvas"); c.width = c.height = 320;
  const x = c.getContext("2d"); x.translate(320, 0); x.scale(-1, 1);
  x.drawImage(v, (v.videoWidth - s) / 2, (v.videoHeight - s) / 2, s, s, 0, 0, 320, 320);
  return c.toDataURL("image/jpeg", 0.82);
}
function finishRound(passed, elapsed) {
  game.phase = "feedback";
  const c = game.order[game.round];
  let points = 0;
  if (passed) { points = 100 + Math.round((TIME_LIMIT - elapsed) / TIME_LIMIT * 100) + game.combo * 20; game.combo++; }
  else game.combo = 0;
  game.total += points; $("score-label").textContent = `${game.total} 分`;
  game.results.push({ c, passed, time: elapsed / 1000, points, shot: passed && stream ? snapshot() : null });
  if (passed) { $("flash").classList.remove("go"); void $("flash").offsetWidth; $("flash").classList.add("go"); }
  const st = $("sticker"); st.hidden = false; st.className = passed ? "sticker" : "sticker miss";
  st.textContent = passed ? (elapsed < 2500 ? "PERFECT!" : game.combo > 2 ? `${game.combo} COMBO!` : "NICE!") : "時間到～";
  const id = game.runId;
  setTimeout(() => {
    if (id !== game.runId) return;
    st.hidden = true; $("hold-fill").style.width = "0%"; setMeter(0);
    game.round++;
    if (game.round >= ROUNDS) return showResults();
    showTarget(game.order[game.round]); countdown(1, beginRound);
  }, 1100);
}

function showResults() {
  game.phase = "done"; $("hud").hidden = true; $("quit").hidden = true;
  const passed = game.results.filter(r => r.passed);
  $("total").textContent = game.total;
  const fastest = passed.sort((a, b) => a.time - b.time)[0];
  $("result-sub").textContent = `過關 ${passed.length} / ${game.results.length}` + (fastest ? `・最快的是「${fastest.c.name}」${fastest.time.toFixed(1)} 秒` : "");
  $("strip").replaceChildren(...game.results.map(r => {
    const card = document.createElement("figure"); card.className = "shot";
    const pic = r.shot ? Object.assign(document.createElement("img"), { src: r.shot, alt: `${r.c.name} 過關的瞬間` }) : Object.assign(document.createElement("div"), { className: "blank", textContent: r.c.emoji });
    const cap = document.createElement("p"); cap.textContent = r.c.name;
    const pts = document.createElement("span"); pts.textContent = r.passed ? `+${r.points}` : "未過關"; cap.append(pts);
    card.append(pic, cap); return card;
  }));
  $("bars").replaceChildren(...game.results.map(r => {
    const bar = document.createElement("div"); bar.className = "bar";
    const val = document.createElement("span"); val.className = "bar-val"; val.textContent = r.passed ? `${r.time.toFixed(1)}s` : "—";
    const col = document.createElement("div"); col.className = r.passed ? "bar-col" : "bar-col miss"; col.style.height = `${Math.min(r.time, 6) / 6 * 100}%`;
    const emo = document.createElement("span"); emo.className = "bar-emo"; emo.textContent = r.c.emoji; emo.title = r.c.name;
    bar.append(val, col, emo); return bar;
  }));
  $("game").hidden = true; $("result").hidden = false; $("result").scrollIntoView({ behavior: "smooth", block: "start" });
}
async function downloadStrip() {
  const W = 220, P = 16, n = game.results.length, c = document.createElement("canvas"); c.width = P + n * (W + P); c.height = W + 110;
  const x = c.getContext("2d"); x.fillStyle = "#2d2833"; x.fillRect(0, 0, c.width, c.height);
  x.fillStyle = "#fff"; x.font = "bold 22px sans-serif"; x.fillText(`表情挑戰 ${game.total} 分`, P, 34);
  for (const [i, r] of game.results.entries()) {
    const left = P + i * (W + P), top = 52;
    x.fillStyle = "#fff"; x.fillRect(left, top, W, W + 44);
    if (r.shot) { const img = new Image(); img.src = r.shot; await img.decode(); x.drawImage(img, left + 8, top + 8, W - 16, W - 16); }
    else { x.fillStyle = "#f3eef5"; x.fillRect(left + 8, top + 8, W - 16, W - 16); x.font = "64px sans-serif"; x.fillStyle = "#2d2833"; x.fillText(r.c.emoji, left + W / 2 - 34, top + W / 2 + 20); }
    x.fillStyle = "#2d2833"; x.font = "bold 18px sans-serif"; x.fillText(`${r.c.name}  ${r.passed ? "+" + r.points : "—"}`, left + 10, top + W + 30);
  }
  c.toBlob(blob => { const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = "表情挑戰.png"; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 1000); }, "image/png");
}

/* ---------- 用照片練習 ---------- */
async function analyzePhoto(file) {
  if (!file) return;
  status("photo-status", "正在載入 AI 模型並分析照片…");
  try {
    imageMarker ??= await createMarker("IMAGE");
    const bitmap = await createImageBitmap(file);
    const scale = Math.min(1, 720 / Math.max(bitmap.width, bitmap.height));
    const cv = $("photo-canvas"); cv.width = Math.round(bitmap.width * scale); cv.height = Math.round(bitmap.height * scale);
    const ctx = cv.getContext("2d"); ctx.drawImage(bitmap, 0, 0, cv.width, cv.height);
    const res = imageMarker.detect(cv);
    if (!res.faceLandmarks?.length) { status("photo-status", "這張照片裡找不到臉。換一張正面、光線清楚的照片試試。", true); return renderRanking(null); }
    const d = new DrawingUtils(ctx), lm = res.faceLandmarks[0];
    d.drawConnectors(lm, FaceLandmarker.FACE_LANDMARKS_TESSELATION, { color: "rgba(255,255,255,.45)", lineWidth: 0.7 });
    d.drawConnectors(lm, FaceLandmarker.FACE_LANDMARKS_LIPS, { color: "#ff7eb6", lineWidth: 2 });
    d.drawConnectors(lm, FaceLandmarker.FACE_LANDMARKS_LEFT_EYE, { color: "#7fdcc6", lineWidth: 2 });
    d.drawConnectors(lm, FaceLandmarker.FACE_LANDMARKS_RIGHT_EYE, { color: "#7fdcc6", lineWidth: 2 });
    renderRanking(toMap(res.faceBlendshapes[0].categories));
    status("photo-status", "分析完成。照片沒有離開你的電腦。");
  } catch (error) { status("photo-status", `沒辦法分析這張照片：${error.message}`, true); }
}
function renderRanking(b) {
  if (!b) { $("ranking").innerHTML = '<li class="empty">選一張照片後，這裡會列出前 10 名</li>'; $("checks").replaceChildren(); return; }
  const top = Object.entries(b).filter(([k]) => k !== "_neutral").sort((a, z) => z[1] - a[1]).slice(0, 10);
  $("ranking").replaceChildren(...top.map(([k, v]) => {
    const li = document.createElement("li");
    const name = document.createElement("span"); name.textContent = NAMES[k] || k; name.title = k;
    const bar = document.createElement("span"); bar.className = "r-bar"; const fill = document.createElement("i"); fill.style.width = `${v * 100}%`; bar.append(fill);
    const val = document.createElement("span"); val.className = "r-val"; val.textContent = `${Math.round(v * 100)}%`;
    li.append(name, bar, val); return li;
  }));
  $("checks").replaceChildren(...CHALLENGES.map(c => {
    const ratio = ratioOf(c, b, null), el = document.createElement("div"); el.className = ratio >= 1 ? "check pass" : "check";
    el.innerHTML = `<span aria-hidden="true">${c.emoji}</span>${c.name}<b>${ratio >= 1 ? "過關" : Math.round(Math.min(ratio, 1) * 100) + "%"}</b>`;
    return el;
  }));
}

/* ---------- 切換模式 ---------- */
function tab(name) {
  const game_ = name === "game";
  $("tab-game").setAttribute("aria-selected", String(game_)); $("tab-photo").setAttribute("aria-selected", String(!game_));
  $("photo").hidden = game_; $("game").hidden = !game_; $("result").hidden = true;
  if (!game_) stopCamera();
}
$("tab-game").addEventListener("click", () => tab("game"));
$("tab-photo").addEventListener("click", () => tab("photo"));
$("start").addEventListener("click", startCamera);
$("quit").addEventListener("click", () => { game.runId++; game.phase = "done"; ["countdown", "sticker"].forEach(id => { $(id).hidden = true; }); showResults(); });
$("again").addEventListener("click", () => { $("result").hidden = true; $("game").hidden = false; if (stream) newGame(); else $("cover").hidden = false; });
$("download").addEventListener("click", downloadStrip);
$("photo-input").addEventListener("change", e => analyzePhoto(e.target.files[0]));
