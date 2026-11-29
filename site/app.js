/* 表情挑戰（闖門版）：MediaPipe Face Landmarker 在瀏覽器裡偵測臉部動作，鏡頭畫面與照片都不會離開裝置。 */
import { FaceLandmarker, FilesetResolver, DrawingUtils } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs";

const WASM = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm";
const MODEL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task";
const $ = id => document.getElementById(id);
const avg = (...v) => v.reduce((a, b) => a + b, 0) / v.length;

/* 題目：用 52 種臉部動作（blendshapes）組合出每個表情的完成度；th 是過關門檻。
   有些動作（皺眉、挑眉、鼓臉頰）的 blendshape 數值偏弱，所以另外加 geo：
   和第一扇門記下的「平常臉」比，用特徵點距離算出的完成度。兩者取較大的。 */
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
  { id: "close", name: "閉上雙眼", emoji: "😌", hint: "兩隻眼睛都閉起來，聽到叮一聲就過門", th: 0.55, score: b => Math.min(b.eyeBlinkLeft, b.eyeBlinkRight) },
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

const TIME_LIMIT = 60000, HOLD_NEEDED = 800, SKIPS = 3, GOAL_AT = 87; // 量表的虛線在 87% 的位置
const RELAX_NEEDED = 1500, RELAX_GIVE_UP = 8000; // 放鬆臉要撐 1.5 秒；8 秒還判斷不出來就只看臉有沒有靜止
const RELAX = { id: "relax", name: "放鬆臉", emoji: "😐", hint: "臉放鬆、正對鏡頭，AI 會先記住你平常的臉" };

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

let fileset, videoMarker, imageMarker, stream, raf, drawer, audio;
let lastVideoTime = -1, lastBlend = null, lastMeasure = null, faceSeen = false;
let baseline = null, calib = [], steady = null; // 平常臉：放鬆門收集的量測取中位數；steady 是用來判斷臉有沒有在動的平均值
const DEBUG = new URLSearchParams(location.search).has("debug");
const game = { runId: 0, phase: "idle", gate: null, last: null, gateStart: 0, runStart: 0, hold: 0, skips: SKIPS, results: [], lastTick: 0, relaxStart: 0 };
const best = { get() { try { return Number(localStorage.getItem("ec-best")) || 0; } catch { return 0; } }, set(v) { try { localStorage.setItem("ec-best", String(v)); } catch { /* 無痕模式存不了，沒關係 */ } } };

function status(id, msg, error = false) { $(id).textContent = msg; $(id).classList.toggle("error", error); }
const toMap = cats => Object.fromEntries(cats.map(c => [c.categoryName, c.score]));

async function getFileset() { return fileset ??= await FilesetResolver.forVisionTasks(WASM); }
async function createMarker(runningMode) {
  const base = { outputFaceBlendshapes: true, runningMode, numFaces: 1 };
  try { return await FaceLandmarker.createFromOptions(await getFileset(), { ...base, baseOptions: { modelAssetPath: MODEL, delegate: "GPU" } }); }
  catch { return FaceLandmarker.createFromOptions(await getFileset(), { ...base, baseOptions: { modelAssetPath: MODEL, delegate: "CPU" } }); }
}

/* ---------- 鏡頭闖門 ---------- */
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
  if (showCover) { $("cover").hidden = false; ["hud", "sticker", "quit", "frame-tip", "mini"].forEach(id => { $(id).hidden = true; }); $("skip").disabled = true; }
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
  tick(performance.now());
  if (DEBUG) showDebug();
  raf = requestAnimationFrame(loop);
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

/* ---------- 音效：過門「叮」、跳過「咚」，用 Web Audio 合成，不用下載音檔 ---------- */
function beep(kind) {
  if (!$("sound").checked) return;
  try {
    audio ??= new AudioContext();
    const t = audio.currentTime, notes = kind === "open" ? [880, 1320] : kind === "go" ? [660, 990] : [300, 200];
    notes.forEach((hz, i) => {
      const o = audio.createOscillator(), g = audio.createGain(); o.type = kind === "skip" ? "triangle" : "sine"; o.frequency.value = hz;
      g.gain.setValueAtTime(0.0001, t + i * 0.09); g.gain.exponentialRampToValueAtTime(0.18, t + i * 0.09 + 0.02); g.gain.exponentialRampToValueAtTime(0.0001, t + i * 0.09 + 0.22);
      o.connect(g).connect(audio.destination); o.start(t + i * 0.09); o.stop(t + i * 0.09 + 0.25);
    });
  } catch { /* 沒有音效也能玩 */ }
}

/* ---------- 一局的流程：放鬆門 → 60 秒闖門 → 結算 ---------- */
function newGame() {
  game.runId++;
  baseline = null; calib = []; steady = null; // 每局重新記一次平常臉（光線、位置可能變了）
  Object.assign(game, { phase: "relax", gate: RELAX, last: null, hold: 0, runStart: 0, skips: SKIPS, results: [], lastTick: performance.now(), relaxStart: performance.now() });
  $("result").hidden = true; $("game").hidden = false; $("hud").hidden = false; $("quit").hidden = false;
  $("time-left").textContent = `⏱ ${(TIME_LIMIT / 1000).toFixed(1)}`; $("time-left").classList.remove("low"); $("gate-count").textContent = "🚪 0";
  renderSkips(); $("skip").disabled = true;
  showGate(RELAX, "第一扇門：先放鬆");
  tip("先放鬆，正對鏡頭");
}
function tip(text) { $("frame-tip").hidden = !text; $("frame-tip").textContent = text || ""; }
function renderSkips() {
  $("skip-cards").replaceChildren(...Array.from({ length: SKIPS }, (_, i) => {
    const s = document.createElement("span"); s.className = i < game.skips ? "card" : "card used"; s.textContent = "跳"; return s;
  }));
  $("mini-skips").textContent = game.skips; $("mini-skip").disabled = game.phase !== "play" || game.skips === 0;
  $("skip-cards").setAttribute("aria-label", `剩下 ${game.skips} 張跳過卡`);
}
function showGate(c, label) {
  game.gate = c; game.hold = 0; game.gateStart = performance.now();
  $("gate-label").textContent = label; $("t-emoji").textContent = c.emoji; $("t-name").textContent = c.name; $("t-hint").textContent = c.hint;
  $("mini").hidden = false; $("mini-emoji").textContent = c.emoji; $("mini-name").textContent = c.name;
  const door = $("door"); door.style.setProperty("--open", "0"); door.classList.remove("enter", "kick"); void door.offsetWidth; door.classList.add("enter");
  setMeter(0);
}
function nextChallenge() {
  const pool = CHALLENGES.filter(c => c !== game.last);
  return pool[Math.floor(Math.random() * pool.length)];
}
function setMeter(ratio) {
  const pct = Math.min(100, ratio * GOAL_AT), shown = Math.round(Math.min(ratio, 1) * 100);
  $("meter-fill").style.width = `${pct}%`; $("meter-fill").classList.toggle("ok", ratio >= 1);
  $("mini-fill").style.width = `${pct}%`; $("mini-fill").classList.toggle("ok", ratio >= 1);
  $("meter-value").textContent = `${shown}%`; $("meter").setAttribute("aria-valuenow", String(shown));
}
function setDoor(ratio) {
  // 表情做得越像，門先微微抬起；撐住的時間才是把門完全打開的關鍵
  const open = Math.min(1, 0.18 * Math.min(ratio, 1) + 0.82 * game.hold / (game.phase === "relax" ? RELAX_NEEDED : HOLD_NEEDED));
  $("door").style.setProperty("--open", open.toFixed(3));
}

/* 放鬆門：臉沒有明顯表情、也沒有在動，就收集當作平常臉 */
function relaxTick(now, dt) {
  const waited = now - game.relaxStart;
  let calm = false, why = "找不到臉：正對鏡頭、讓光線亮一點";
  if (lastBlend && lastMeasure) {
    steady ??= { ...lastMeasure };
    const moving = Object.keys(lastMeasure).some(k => Math.abs(lastMeasure[k] / steady[k] - 1) > 0.03);
    Object.keys(lastMeasure).forEach(k => { steady[k] = steady[k] * 0.85 + lastMeasure[k] * 0.15; });
    const strongest = CHALLENGES.map(c => [c, ratioOf(c, lastBlend, null)]).sort((a, b) => b[1] - a[1])[0];
    const relaxed = strongest[1] < 0.5 || waited > RELAX_GIVE_UP;
    calm = relaxed && !moving;
    why = moving ? "臉先別動，停一下下" : !relaxed ? `臉放鬆一點（AI 看到你在「${strongest[0].name}」）` : RELAX.hint;
  }
  if (calm) { game.hold += dt; calib.push(lastMeasure); if (calib.length > 60) calib.shift(); }
  else game.hold = Math.max(0, game.hold - dt);
  $("t-hint").textContent = why;
  const r = game.hold / RELAX_NEEDED; setMeter(r * 1.15); setDoor(r);
  if (game.hold >= RELAX_NEEDED) {
    baseline = Object.fromEntries(Object.keys(calib[0]).map(k => [k, median(calib.map(m => m[k]))]));
    game.phase = "between"; tip(""); beep("go"); stamp("GO!", "go");
    $("door").style.setProperty("--open", "1");
    const id = game.runId;
    setTimeout(() => {
      if (id !== game.runId) return;
      game.runStart = performance.now(); game.phase = "play"; $("skip").disabled = $("mini-skip").disabled = game.skips === 0;
      const c = nextChallenge(); game.last = c; showGate(c, "第 1 扇門");
    }, 700);
  }
}
function tick(now) {
  const dt = Math.min(100, now - game.lastTick); game.lastTick = now;
  if (game.phase === "relax") return relaxTick(now, dt);
  if ((game.phase !== "play" && game.phase !== "between") || !game.runStart) return;
  const left = TIME_LIMIT - (now - game.runStart);
  $("time-left").textContent = `⏱ ${Math.max(0, left / 1000).toFixed(1)}`; $("time-left").classList.toggle("low", left < 10000);
  if (left <= 0) return endRun();
  if (game.phase !== "play") return;
  const c = game.gate, ratio = lastBlend ? ratioOf(c, lastBlend, compare(lastMeasure, baseline)) : 0;
  $("t-hint").textContent = faceSeen ? c.hint : "找不到臉：正對鏡頭、讓光線亮一點";
  game.hold = ratio >= 1 ? game.hold + dt : Math.max(0, game.hold - dt * 2);
  setMeter(ratio); setDoor(ratio);
  if (game.hold >= HOLD_NEEDED) passGate(now);
}
function snapshot() {
  const v = $("video"), s = Math.min(v.videoWidth, v.videoHeight), c = document.createElement("canvas"); c.width = c.height = 320;
  const x = c.getContext("2d"); x.translate(320, 0); x.scale(-1, 1);
  x.drawImage(v, (v.videoWidth - s) / 2, (v.videoHeight - s) / 2, s, s, 0, 0, 320, 320);
  return c.toDataURL("image/jpeg", 0.82);
}
function stamp(text, kind = "") {
  const st = $("sticker"); st.hidden = false; st.className = `sticker ${kind}`; st.textContent = text;
  st.style.animation = "none"; void st.offsetWidth; st.style.animation = "";
  const id = game.runId; clearTimeout(stamp.t); stamp.t = setTimeout(() => { if (id === game.runId) st.hidden = true; }, 650);
}
function passGate(now) {
  const time = (now - game.gateStart) / 1000, c = game.gate;
  game.results.push({ c, passed: true, time, shot: stream ? snapshot() : null });
  const passed = game.results.filter(r => r.passed).length;
  $("gate-count").textContent = `🚪 ${passed}`;
  $("flash").classList.remove("go"); void $("flash").offsetWidth; $("flash").classList.add("go");
  beep("open"); stamp(time < 1.5 ? "秒開！" : passed % 5 === 0 ? `${passed} 扇！` : "OPEN!");
  $("door").style.setProperty("--open", "1");
  advance();
}
function skipGate() {
  if (game.phase !== "play" || game.skips <= 0) return;
  game.skips--; renderSkips(); $("skip").disabled = $("mini-skip").disabled = game.skips === 0;
  game.results.push({ c: game.gate, passed: false, skipped: true, time: (performance.now() - game.gateStart) / 1000, shot: null });
  beep("skip"); stamp("跳過！", "miss");
  $("door").classList.remove("enter"); void $("door").offsetWidth; $("door").classList.add("kick");
  advance();
}
function advance() {
  game.phase = "between";
  const id = game.runId;
  setTimeout(() => {
    if (id !== game.runId || game.phase !== "between") return;
    game.phase = "play";
    const c = nextChallenge(); game.last = c; showGate(c, `第 ${game.results.length + 1} 扇門`);
  }, 450);
}
function endRun() {
  const wasPlaying = game.phase === "play";
  game.phase = "done"; game.runId++;
  // 時間到時卡住的那扇門也記下來，結算圖才看得到卡在哪（剛過門、下一扇還沒出來時不算）
  if (wasPlaying) game.results.push({ c: game.gate, passed: false, stuck: true, time: (performance.now() - game.gateStart) / 1000, shot: null });
  showResults();
}

function showResults() {
  game.phase = "done"; ["hud", "quit", "sticker", "mini"].forEach(id => { $(id).hidden = true; }); tip(""); $("skip").disabled = true;
  const passed = game.results.filter(r => r.passed), skipped = game.results.filter(r => r.skipped).length;
  $("total").textContent = passed.length;
  const prev = best.get(), isRecord = passed.length > 0 && passed.length > prev;
  if (isRecord) best.set(passed.length);
  $("record").hidden = !isRecord;
  const fastest = [...passed].sort((a, b) => a.time - b.time)[0];
  const stuck = game.results.find(r => r.stuck);
  $("result-sub").textContent = [
    `跳過 ${skipped} 次`,
    fastest ? `最快的是「${fastest.c.name}」${fastest.time.toFixed(1)} 秒` : "",
    stuck ? `最後卡在「${stuck.c.name}」` : "",
    !isRecord && prev ? `最高紀錄 ${prev} 扇` : "",
  ].filter(Boolean).join("・");
  $("strip").replaceChildren(...(game.results.length ? game.results : [{ c: RELAX, empty: true }]).map(r => {
    const card = document.createElement("figure"); card.className = "shot";
    const pic = r.shot ? Object.assign(document.createElement("img"), { src: r.shot, alt: `${r.c.name} 過門的瞬間` }) : Object.assign(document.createElement("div"), { className: "blank", textContent: r.c.emoji });
    const cap = document.createElement("p"); cap.textContent = r.empty ? "還沒開始闖門" : r.c.name;
    const tag = document.createElement("span"); tag.textContent = r.empty ? "" : r.passed ? `${r.time.toFixed(1)}s` : r.skipped ? "跳過" : "卡住"; cap.append(tag);
    card.append(pic, cap); return card;
  }));
  const maxT = Math.max(3, ...game.results.map(r => r.time));
  $("bars").replaceChildren(...game.results.map(r => {
    const bar = document.createElement("div"); bar.className = "bar";
    const val = document.createElement("span"); val.className = "bar-val"; val.textContent = `${r.time.toFixed(1)}s`;
    const col = document.createElement("div"); col.className = r.passed ? "bar-col" : "bar-col miss"; col.style.height = `${r.time / maxT * 100}%`;
    col.title = `${r.c.name}：${r.passed ? "過門" : r.skipped ? "跳過" : "卡住"} ${r.time.toFixed(1)} 秒`;
    const emo = document.createElement("span"); emo.className = "bar-emo"; emo.textContent = r.c.emoji; emo.title = r.c.name;
    bar.append(val, col, emo); return bar;
  }));
  $("bars").classList.toggle("empty", !game.results.length);
  $("game").hidden = true; $("result").hidden = false; $("result").scrollIntoView({ behavior: "smooth", block: "start" });
}
async function downloadStrip() {
  const list = game.results.filter(r => r.passed || r.skipped);
  const W = 200, P = 14, cols = Math.max(1, Math.min(6, list.length)), rows = Math.max(1, Math.ceil(list.length / cols));
  const c = document.createElement("canvas"); c.width = P + cols * (W + P); c.height = 60 + rows * (W + 50 + P);
  const x = c.getContext("2d"); x.fillStyle = "#2d2833"; x.fillRect(0, 0, c.width, c.height);
  x.fillStyle = "#fff"; x.font = "bold 22px sans-serif"; x.fillText(`表情挑戰：60 秒闖過 ${game.results.filter(r => r.passed).length} 扇門`, P, 36);
  for (const [i, r] of list.entries()) {
    const left = P + (i % cols) * (W + P), top = 56 + Math.floor(i / cols) * (W + 50 + P);
    x.fillStyle = "#fff"; x.fillRect(left, top, W, W + 40);
    if (r.shot) { const img = new Image(); img.src = r.shot; await img.decode(); x.drawImage(img, left + 8, top + 8, W - 16, W - 16); }
    else { x.fillStyle = "#f3eef5"; x.fillRect(left + 8, top + 8, W - 16, W - 16); x.font = "64px sans-serif"; x.fillStyle = "#2d2833"; x.fillText(r.c.emoji, left + W / 2 - 34, top + W / 2 + 20); }
    x.fillStyle = "#2d2833"; x.font = "bold 17px sans-serif"; x.fillText(`${r.c.name}  ${r.passed ? r.time.toFixed(1) + "s" : "跳過"}`, left + 10, top + W + 28);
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
    el.innerHTML = `<span aria-hidden="true">${c.emoji}</span>${c.name}<b>${ratio >= 1 ? "開門" : Math.round(Math.min(ratio, 1) * 100) + "%"}</b>`;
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
$("skip").addEventListener("click", skipGate);
$("mini-skip").addEventListener("click", skipGate);
document.addEventListener("keydown", e => {
  if (e.code !== "Space" || game.phase !== "play" || e.target.closest?.("input, textarea, select, button")) return;
  e.preventDefault(); skipGate();
});
$("quit").addEventListener("click", () => { game.runId++; showResults(); });
$("again").addEventListener("click", () => { $("result").hidden = true; $("game").hidden = false; if (stream) newGame(); else $("cover").hidden = false; });
$("download").addEventListener("click", downloadStrip);
$("photo-input").addEventListener("change", e => analyzePhoto(e.target.files[0]));
