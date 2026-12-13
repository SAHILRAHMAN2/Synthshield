(() => {
'use strict';
/* ====================================================================== helpers */
const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
const clamp = (v, a = 0, b = 1) => Math.min(b, Math.max(a, v));
const lerp = (a, b, t) => a + (b - a) * t;
const fmt = t => { t = Math.max(0, t || 0); return String(Math.floor(t / 60)).padStart(2, '0') + ':' + String(Math.floor(t % 60)).padStart(2, '0'); };
const pct = v => (v * 100).toFixed(1) + '%';
const uid = () => (window.crypto && crypto.randomUUID) ? crypto.randomUUID() : 'sid-' + Math.random().toString(36).slice(2);
const ema = (old, v, a = 0.3) => old == null ? v : old * (1 - a) + v * a;

const video = $('#video'), overlay = $('#overlay'), stage = $('#stage'), grab = $('#grab');
const previewImg = $('#previewImg'), audioStage = $('#audioStage'), audioEl = $('#audioEl'), dropZone = $('#dropZone');
const gctx = grab.getContext('2d', { willReadFrequently: true });

const layers = { heat: true, mesh: false, disc: false, blink: false, noise: false };
let forensic = false;
let serverInfo = null;
const S = {};

const cur = () => { const v = [S.p, S.vp, S.ap].filter(x => x != null); return v.length ? v.reduce((a, b) => a + b, 0) / v.length : null; };
function resetSession() {
  Object.assign(S, {
    sid: uid(), running: false, ended: false, mode: null, fileObj: null, fileName: '—', t0: 0, stream: null, hasAudio: false,
    p: null, vp: null, vhist: [], ap: null, audioSegs: [], mic: [], micLen: 0, micRate: 48000, lastAudioSend: 0, audioBusy: false, audioNote: '',
    face: null, faceDraw: null, faceT: 0, eyes: [], last: null,
    bins: new Map(), flags: [], flagHits: [], thumbs: new Map(), lastFlagT: -99, noBlinkFlagged: false,
    eyeSig: [], blinks: [], closedStart: null, prevEye: null, firstFaceT: null,
    ppg: [], ppgY: null, pulse: { bpm: null, strength: null, score: null }, lastPpg: 0,
    gen: null, seam: null, regions: null, bio: null, bioNote: '',
    mouthPrev: null, mouthSig: [], desync: null, desyncNote: '', lastDesync: 0, audFull: null,
    frames: 0, fpsT: performance.now(), fps: 0, ms: 0, busy: false, stopped: false,
    final: null, dbSavedFinal: false, lastDbSave: 0, audEnv: null, liveSpec: false,
    videoEnded: false, audioDone: false, onBatchDone: null,
    maps: { heat: null, disc: null, noise: null },
  });
}
resetSession();

const nowT = () => S.mode === 'file' ? (video.currentTime || 0) : S.mode === 'audio' ? (audioEl.currentTime || 0) : S.mode === 'camera' ? (performance.now() - S.t0) / 1000 : 0;
const mediaType = () => S.mode === 'file' ? 'video' : (S.mode || 'unknown');
const activeVisual = () => S.mode === 'image' ? { el: previewImg, w: previewImg.naturalWidth, h: previewImg.naturalHeight } : { el: video, w: video.videoWidth, h: video.videoHeight };
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

function toast(msg, ms = 2800) {
  const t = $('#toast'); t.textContent = msg; t.classList.remove('hidden');
  clearTimeout(toast._h); toast._h = setTimeout(() => t.classList.add('hidden'), ms);
}
function openModal(title, node) {
  $('#mTitle').textContent = title; const b = $('#mBody'); b.innerHTML = '';
  if (typeof node === 'string') b.innerHTML = node; else b.appendChild(node);
  $('#modal').classList.remove('hidden');
}
const closeModal = () => $('#modal').classList.add('hidden');
$('#mClose').onclick = closeModal;
$('#modal').addEventListener('click', e => { if (e.target.id === 'modal') closeModal(); });

function download(name, blob) {
  const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = name;
  document.body.appendChild(a); a.click(); a.remove(); setTimeout(() => URL.revokeObjectURL(a.href), 5000);
}

/* ====================================================================== audio (visual spectrogram only) */
let micProc = null;
let actx = null, analyser = null, outGain = null, elSrc = null, audSrc = null, strSrc = null, freq = null;
function ensureAudio() {
  if (actx) return true;
  const AC = window.AudioContext || window.webkitAudioContext; if (!AC) return false;
  actx = new AC(); analyser = actx.createAnalyser(); analyser.fftSize = 512; analyser.smoothingTimeConstant = 0.6;
  outGain = actx.createGain(); analyser.connect(outGain); outGain.connect(actx.destination);
  freq = new Uint8Array(analyser.frequencyBinCount); return true;
}
function wireAudio(kind) {
  if (!ensureAudio()) return false;
  actx.resume();
  try { if (micProc) { micProc.onaudioprocess = null; micProc.disconnect(); micProc = null; } } catch (e) {}
  try { if (strSrc) { strSrc.disconnect(); strSrc = null; } } catch (e) {}
  try { if (elSrc) elSrc.disconnect(); } catch (e) {}
  try { if (audSrc) audSrc.disconnect(); } catch (e) {}
  if (kind === 'camera') {
    if (!S.stream || !S.stream.getAudioTracks().length) return false;
    strSrc = actx.createMediaStreamSource(S.stream); strSrc.connect(analyser); outGain.gain.value = 0;
    micProc = actx.createScriptProcessor(4096, 1, 1); strSrc.connect(micProc); micProc.connect(outGain);
    micProc.onaudioprocess = e => {
      const d = new Float32Array(e.inputBuffer.getChannelData(0)); S.mic.push(d); S.micLen += d.length; S.micRate = actx.sampleRate;
      while (S.mic.length > 1 && S.micLen - S.mic[0].length >= S.micRate * 6) S.micLen -= S.mic.shift().length;
    };
    return true;
  }
  if (kind === 'audio') {
    if (!audSrc) audSrc = actx.createMediaElementSource(audioEl);
    audSrc.connect(analyser); outGain.gain.value = 1; return true;
  }
  if (!elSrc) elSrc = actx.createMediaElementSource(video);
  elSrc.connect(analyser); outGain.gain.value = 1; return true;
}

/* ====================================================================== source control */
function stopAll(keepData) {
  if (S.mode && !S.dbSavedFinal && (S.bins.size || S.audioSegs.length || S.vp != null || S.p != null)) {
    saveDetection(false);
  }
  S.running = false;
  if (S.stream) S.stream.getTracks().forEach(t => t.stop());
  S.stream = null;
  try { video.pause(); } catch (e) {}
  video.onerror = null; video.onloadedmetadata = null;
  video.srcObject = null;
  if (video.src) { URL.revokeObjectURL(video.src); video.removeAttribute('src'); video.load(); }
  try { audioEl.pause(); } catch (e) {}
  audioEl.onloadedmetadata = null;
  if (audioEl.src) { URL.revokeObjectURL(audioEl.src); audioEl.removeAttribute('src'); audioEl.load(); }
  previewImg.onload = null; previewImg.onerror = null;
  if (previewImg.src && previewImg.src.startsWith('blob:')) URL.revokeObjectURL(previewImg.src);
  previewImg.removeAttribute('src'); previewImg.classList.add('hidden');
  audioStage.classList.add('hidden');
  video.classList.remove('hidden');
  $('#recDot').classList.add('hidden');
  $('#btnStop').disabled = true; $('#btnPlay').disabled = true;
}

async function startCamera() {
  stopAll(); resetSession();
  const vc = { width: { ideal: 960 }, height: { ideal: 540 }, facingMode: 'user' };
  let stream = null;
  try { stream = await navigator.mediaDevices.getUserMedia({ video: vc, audio: true }); }
  catch (e) {
    try { stream = await navigator.mediaDevices.getUserMedia({ video: vc, audio: false }); }
    catch (err) { toast('Camera unavailable: ' + (err.message || err.name)); return; }
  }
  S.stream = stream; S.mode = 'camera'; S.fileName = 'live_camera_feed';
  video.muted = true; video.srcObject = stream; await video.play();
  S.hasAudio = wireAudio('camera');
  begin();
  $('#recDot').classList.remove('hidden');
}

/* ====================================================================== batch queue */
const Q = { items: [], idx: 0, active: false, token: 0 };

function detectKind(file) {
  if (!file) return null;
  const t = file.type || '', n = file.name || '';
  if (/^image\//i.test(t) || /\.(jpe?g|png|webp|bmp|gif|tiff?)$/i.test(n)) return 'image';
  if (/^audio\//i.test(t) || /\.(wav|mp3|ogg|flac|m4a|aac|opus|wma)$/i.test(n)) return 'audio';
  if (/^video\//i.test(t) || /\.(mp4|webm|mov|mkv|avi|m4v)$/i.test(n)) return 'video';
  return null;
}

function finishBatchItem(info) {
  const cb = S.onBatchDone;
  if (!cb) return;
  S.onBatchDone = null;
  cb(info || {});
}

const KIND_TAG = { image: 'IMG', audio: 'AUD', video: 'VID' };
function batchCountsText() {
  const c = { image: 0, audio: 0, video: 0 };
  Q.items.forEach(it => { if (c[it.kind] != null) c[it.kind]++; });
  return ['image', 'audio', 'video'].filter(k => c[k] > 0).map(k => `${c[k]} ${KIND_TAG[k]}`).join(' · ');
}

function renderBatch() {
  const bar = $('#batchBar'), list = $('#batchItems'), title = $('#batchTitle');
  if (!Q.items.length) { bar.classList.add('hidden'); return; }
  bar.classList.remove('hidden');
  const doneN = Q.items.filter(it => ['fake', 'real', 'done', 'error'].includes(it.status)).length;
  const counts = batchCountsText();
  const mixInfo = counts ? ` (${counts})` : '';
  title.textContent = Q.active
    ? `BATCH QUEUE // ${Math.min(Q.idx + 1, Q.items.length)} OF ${Q.items.length} SCANNING${mixInfo}`
    : `BATCH COMPLETE // ${doneN} OF ${Q.items.length} ANALYZED${mixInfo}`;
  $('#btnBatchCancel').classList.toggle('hidden', !Q.active);
  $('#btnBatchClear').classList.toggle('hidden', Q.active);
  list.innerHTML = Q.items.map(it => {
    const lbl = it.status === 'running' ? 'SCANNING'
      : it.status === 'queued' ? 'QUEUED'
      : it.status === 'cancelled' ? 'CANCELLED'
      : it.status === 'error' ? 'ERROR'
      : it.score != null ? (it.score >= 0.5 ? `FAKE ${pct(it.score)}` : `REAL ${pct(1 - it.score)}`) : (it.note || 'DONE');
    const tag = KIND_TAG[it.kind] || 'FILE';
    return `<div class="bitem ${esc(it.status)}" title="${esc(it.file.name)} (${esc(it.kind)})"><span class="bkind ${esc(it.kind)}">${tag}</span><span class="bname">${esc(it.file.name)}</span><span class="bst">${esc(lbl)}</span></div>`;
  }).join('');
}

function runNextBatch(token) {
  if (!Q.active || token !== Q.token) return;
  if (Q.idx >= Q.items.length) {
    Q.active = false;
    renderBatch();
    const fakeN = Q.items.filter(x => x.status === 'fake').length;
    const realN = Q.items.filter(x => x.status === 'real').length;
    const errN = Q.items.filter(x => x.status === 'error').length;
    toast(`Batch complete: ${fakeN} fake, ${realN} authentic` + (errN ? `, ${errN} error` : ''));
    return;
  }
  const item = Q.items[Q.idx];
  item.status = 'running';
  renderBatch();
  const onDone = res => {
    if (!Q.active || token !== Q.token) return;
    item.score = res && res.score != null ? res.score : null;
    item.error = res && res.error ? res.error : null;
    item.note = res && res.note ? res.note : null;
    item.status = item.error ? 'error' : (item.score != null ? (item.score >= 0.5 ? 'fake' : 'real') : 'done');
    Q.idx++;
    renderBatch();
    setTimeout(() => runNextBatch(token), 140);
  };
  if (item.kind === 'image') startImage(item.file, onDone);
  else if (item.kind === 'audio') startAudio(item.file, onDone);
  else startFile(item.file, onDone);
}

function enqueueFiles(fileList, forcedKind = null, forceBatch = false) {
  const all = [...(fileList || [])];
  const valid = [];
  all.forEach(f => {
    const k = forcedKind || detectKind(f);
    if (k) valid.push({ file: f, kind: k, status: 'queued', score: null, error: null, note: null });
  });
  if (!valid.length) { toast('Unsupported file type. Select or drop image, audio, or video files.'); return; }
  if (valid.length < all.length) toast(`Skipped ${all.length - valid.length} unsupported file(s)`);
  if (valid.length === 1 && !Q.active && !forceBatch) {
    Q.items = []; renderBatch();
    const { file, kind } = valid[0];
    if (kind === 'image') startImage(file);
    else if (kind === 'audio') startAudio(file);
    else startFile(file);
    return;
  }
  const wasActive = Q.active;
  if (!wasActive) { Q.items = []; Q.idx = 0; Q.active = true; Q.token++; }
  Q.items.push(...valid);
  renderBatch();
  if (!wasActive) runNextBatch(Q.token);
  else toast(`Added ${valid.length} file(s) to batch queue`);
}

function cancelBatch() {
  if (!Q.active) return;
  Q.active = false; Q.token++;
  Q.items.forEach(it => { if (it.status === 'queued' || it.status === 'running') it.status = 'cancelled'; });
  renderBatch();
  stopAll();
  stage.style.aspectRatio = '16 / 9';
  $('#idle').classList.remove('hidden');
}

function startFile(file, onBatchDone = null) {
  stopAll(); resetSession();
  S.mode = 'file'; S.fileObj = file; S.fileName = file.name; S.onBatchDone = onBatchDone;
  $('#idle').classList.add('hidden');
  $('#btnStop').disabled = false; $('#btnPlay').disabled = true;
  $('#fileName').textContent = 'Analysis: ' + S.fileName;
  $('#audioNote').textContent = 'decoding video & audio…';
  const sid = S.sid;
  video.muted = !!onBatchDone;
  video.onerror = () => {
    if (sid !== S.sid) return;
    S.ended = true; S.videoEnded = true;
    toast('Could not decode video file');
    finishBatchItem({ error: 'Video decode failed' });
  };
  video.onloadedmetadata = async () => {
    if (sid !== S.sid) return;
    S.hasAudio = wireAudio('file');
    analyzeFileAudio(file);
    try { await video.play(); } catch (e) { toast('Press play to start'); }
    begin();
  };
  video.src = URL.createObjectURL(file);
}

function maybeFinishFile() {
  if (S.mode !== 'file' || !S.videoEnded) return;
  if (S.onBatchDone && !S.audioDone) return;
  const v = [...S.bins.values()];
  S.final = v.length ? v.reduce((a, b) => a + b, 0) / v.length : cur();
  S.dbSavedFinal = true;
  saveDetection();
  if (!S.onBatchDone) toast('Analysis complete');
  finishBatchItem({ score: S.final });
}

function startImage(file, onBatchDone = null) {
  stopAll(); resetSession();
  S.mode = 'image'; S.fileObj = file; S.fileName = file.name; S.onBatchDone = onBatchDone;
  video.classList.add('hidden'); audioStage.classList.add('hidden'); previewImg.classList.remove('hidden');
  $('#idle').classList.add('hidden');
  $('#btnStop').disabled = false; $('#btnPlay').disabled = true;
  $('#fileName').textContent = 'Analysis: ' + S.fileName;
  $('#audioNote').textContent = 'static image — no audio track';
  const sid = S.sid;
  previewImg.onload = async () => {
    if (sid !== S.sid) return;
    const nw = previewImg.naturalWidth || 480, nh = previewImg.naturalHeight || 270;
    stage.style.aspectRatio = String(nw / nh);
    S.running = true; S.t0 = performance.now(); S.stopped = false;
    const W = Math.min(720, nw), H = Math.max(1, Math.round(W * nh / nw));
    grab.width = W; grab.height = H; gctx.drawImage(previewImg, 0, 0, W, H);
    const blob = await new Promise(r => grab.toBlob(r, 'image/jpeg', 0.9));
    const fd = new FormData();
    fd.append('frame', blob, file.name || 'image.jpg');
    fd.append('sid', S.sid);
    fd.append('source', 'image');
    fd.append('filename', S.fileName);
    fd.append('skip_video', '1');
    fd.append('full_fallback', '1');
    try {
      const r = await fetch('/api/analyze', { method: 'POST', body: fd });
      const j = await r.json();
      if (sid !== S.sid) return;
      if (!r.ok || !j.ok) {
        S.stopped = true; S.ended = true;
        showBanner('Analysis stopped: ' + (j.error || r.status) + (j.detail ? '\n' + j.detail : ''));
        finishBatchItem({ error: j.error || 'Image analysis failed' });
        return;
      }
      handleResult(j, 0);
      S.ended = true;
      if (S.p != null) { S.final = S.p; if (!onBatchDone) toast('Image analysis complete'); }
      else if (!onBatchDone) toast('No face detected in image');
      S.dbSavedFinal = true;
      saveDetection();
      finishBatchItem({ score: S.final, note: S.p == null ? 'NO FACE' : null });
    } catch (e) {
      if (sid === S.sid) {
        S.ended = true;
        if (!onBatchDone) toast('Image analysis failed: ' + e.message);
        finishBatchItem({ error: e.message });
      }
    }
  };
  previewImg.onerror = () => {
    if (sid === S.sid) {
      if (!onBatchDone) { stopAll(); $('#idle').classList.remove('hidden'); toast('Could not load image file'); }
      finishBatchItem({ error: 'Image decode failed' });
    }
  };
  previewImg.src = URL.createObjectURL(file);
}

function startAudio(file, onBatchDone = null) {
  stopAll(); resetSession();
  S.mode = 'audio'; S.fileObj = file; S.fileName = file.name; S.onBatchDone = onBatchDone;
  video.classList.add('hidden'); previewImg.classList.add('hidden'); audioStage.classList.remove('hidden');
  $('#audioFileLabel').textContent = file.name;
  $('#audioStageSub').textContent = audioOK() ? 'Decoding and scanning 6 s audio windows…' : 'Audio model not loaded — spectrogram only';
  $('#idle').classList.add('hidden');
  $('#btnStop').disabled = false; $('#btnPlay').disabled = false; $('#btnPlay').textContent = 'Play';
  $('#fileName').textContent = 'Analysis: ' + S.fileName;
  stage.style.aspectRatio = '16 / 9';
  S.running = true; S.t0 = performance.now(); S.stopped = false;
  audioEl.src = URL.createObjectURL(file);
  audioEl.onloadedmetadata = () => {
    S.hasAudio = wireAudio('audio');
    $('#audioNote').textContent = S.hasAudio ? 'spectrogram + voice-clone score strip' : 'audio unavailable';
  };
  if (!onBatchDone) audioEl.play().catch(() => {});
  analyzeFileAudio(file);
}

function begin() {
  S.running = true; S.t0 = performance.now(); S.stopped = false;
  $('#idle').classList.add('hidden');
  $('#btnStop').disabled = false; $('#btnPlay').disabled = S.mode !== 'file';
  $('#btnPlay').textContent = 'Pause';
  $('#fileName').textContent = 'Analysis: ' + S.fileName;
  $('#audioNote').textContent = S.hasAudio ? 'spectrogram + voice-clone score strip' : 'no audio track available';
  const ar = (video.videoWidth || 16) / (video.videoHeight || 9);
  stage.style.aspectRatio = String(ar);
  loop();
}

video.addEventListener('ended', () => {
  if (S.mode !== 'file') return;
  S.ended = true;
  S.videoEnded = true;
  maybeFinishFile();
});
video.addEventListener('play', () => { if (S.mode === 'file') { S.ended = false; $('#btnPlay').textContent = 'Pause'; } });
video.addEventListener('pause', () => { if (S.mode === 'file') $('#btnPlay').textContent = 'Play'; });

$('#btnCam').onclick = () => { if (Q.active) cancelBatch(); startCamera(); };
$('#anyIn').onchange = e => { if (e.target.files.length) enqueueFiles(e.target.files); e.target.value = ''; };
$('#imgIn').onchange = e => { if (e.target.files.length) enqueueFiles(e.target.files, 'image'); e.target.value = ''; };
$('#audIn').onchange = e => { if (e.target.files.length) enqueueFiles(e.target.files, 'audio'); e.target.value = ''; };
$('#fileIn').onchange = e => { if (e.target.files.length) enqueueFiles(e.target.files, 'video'); e.target.value = ''; };
$('#batchIn').onchange = e => { if (e.target.files.length) enqueueFiles(e.target.files, null, true); e.target.value = ''; };
$('#btnUrl').onclick = openUrlModal;
$('#btnStop').onclick = () => {
  if (Q.active) { cancelBatch(); return; }
  stopAll(); stage.style.aspectRatio = '16 / 9'; $('#idle').classList.remove('hidden');
};
$('#btnBatchCancel').onclick = cancelBatch;
$('#btnBatchClear').onclick = () => { Q.items = []; renderBatch(); };
$('#btnPlay').onclick = () => {
  const m = S.mode === 'audio' ? audioEl : video;
  if (m.paused) m.play(); else m.pause();
};
audioEl.addEventListener('play', () => { if (S.mode === 'audio') { ensureAudio() && actx.resume(); $('#btnPlay').textContent = 'Pause'; } });
audioEl.addEventListener('pause', () => { if (S.mode === 'audio') $('#btnPlay').textContent = 'Play'; });

let dragDepth = 0;
const hasDraggedFiles = e => {
  const dt = e.dataTransfer;
  if (!dt) return false;
  const types = dt.types ? Array.from(dt.types) : [];
  return types.includes('Files') || types.includes('application/x-moz-file');
};
const showDropOverlay = () => { stage.classList.add('dragover'); dropZone.classList.remove('hidden'); };
const hideDropOverlay = () => { dragDepth = 0; stage.classList.remove('dragover'); dropZone.classList.add('hidden'); };

window.addEventListener('dragenter', e => {
  if (!hasDraggedFiles(e)) return;
  e.preventDefault();
  dragDepth++;
  showDropOverlay();
});
window.addEventListener('dragover', e => {
  if (!hasDraggedFiles(e)) return;
  e.preventDefault();
  if (e.dataTransfer) e.dataTransfer.dropEffect = 'copy';
  showDropOverlay();
});
window.addEventListener('dragleave', e => {
  if (!hasDraggedFiles(e)) return;
  dragDepth = Math.max(0, dragDepth - 1);
  if (dragDepth === 0 || (!e.relatedTarget && e.clientX <= 0 && e.clientY <= 0)) hideDropOverlay();
});
window.addEventListener('drop', e => {
  e.preventDefault();
  hideDropOverlay();
  if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files.length) enqueueFiles(e.dataTransfer.files);
});
window.addEventListener('dragend', hideDropOverlay);
window.addEventListener('blur', hideDropOverlay);

/* ====================================================================== audio model */
const audioOK = () => !!(serverInfo && serverInfo.models && serverInfo.models.audio.loaded);
function toMono16k(x, rate) {
  if (Math.abs(rate - 16000) < 1) return x;
  const ratio = rate / 16000, n = Math.floor(x.length / ratio), out = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const a = Math.floor(i * ratio), b = Math.max(a + 1, Math.min(x.length, Math.floor((i + 1) * ratio))); let s = 0;
    for (let k = a; k < b; k++) s += x[k]; out[i] = s / (b - a);
  }
  return out;
}
function wavBlob(f32) {
  const n = f32.length, buf = new ArrayBuffer(44 + n * 2), v = new DataView(buf), w = (o, s) => [...s].forEach((c, i) => v.setUint8(o + i, c.charCodeAt(0)));
  w(0, 'RIFF'); v.setUint32(4, 36 + n * 2, true); w(8, 'WAVEfmt '); v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
  v.setUint32(24, 16000, true); v.setUint32(28, 32000, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true); w(36, 'data'); v.setUint32(40, n * 2, true);
  for (let i = 0; i < n; i++) v.setInt16(44 + i * 2, Math.max(-1, Math.min(1, f32[i])) * 32767, true);
  return new Blob([buf], { type: 'audio/wav' });
}
async function sendAudio(x, t0, sid, force = false) {
  let e = 0; for (let i = 0; i < x.length; i += 8) e += x[i] * x[i];
  const rms = Math.sqrt(e / Math.max(1, x.length / 8));
  if (!force && rms < 0.003) return;               // silence: model output would be meaningless
  const fd = new FormData();
  fd.append('audio', wavBlob(x), 'a.wav');
  fd.append('sid', sid);
  fd.append('source', mediaType());
  fd.append('filename', S.fileName || 'audio.wav');
  const j = await (await fetch('/api/audio', { method: 'POST', body: fd })).json();
  if (!j.ok || sid !== S.sid) return;
  const t1 = t0 + x.length / 16000;
  S.audioSegs.push({ t0, t1, p: j.score });
  if (S.mode === 'audio') {
    for (let bi = Math.round(t0 * 5); bi <= Math.round(t1 * 5); bi++) S.bins.set(bi, j.score);
  }
  const use = S.mode === 'camera' ? S.audioSegs.slice(-3) : S.audioSegs;
  S.ap = use.reduce((a, s) => a + s.p, 0) / use.length;
}
async function analyzeFileAudio(file) {
  const sid = S.sid;
  const doneAudio = (err = null) => {
    if (sid !== S.sid) return;
    S.audioDone = true;
    if (S.mode === 'file') { maybeFinishFile(); return; }
    if (S.mode === 'audio') {
      S.ended = true;
      if (!err && S.ap != null) {
        S.final = S.ap;
        $('#audioStageSub').textContent = S.ap >= 0.5 ? 'Voice clone / manipulation indicators detected' : 'No audio manipulation detected';
        if (!S.onBatchDone) toast('Audio analysis complete');
      } else if (!err && !$('#audioStageSub').textContent.includes('waveform')) {
        $('#audioStageSub').textContent = 'Audio could not be analyzed';
      }
      S.dbSavedFinal = true;
      saveDetection();
      finishBatchItem(err ? { error: err } : { score: S.final });
    }
  };
  if (!ensureAudio()) {
    if (S.mode === 'audio') $('#audioStageSub').textContent = 'Web Audio unavailable in this browser';
    doneAudio('Web Audio unavailable');
    return;
  }
  try {
    const buf = await actx.decodeAudioData(await file.arrayBuffer());
    if (sid !== S.sid) return;
    const mono = new Float32Array(buf.length);
    for (let c = 0; c < buf.numberOfChannels; c++) { const d = buf.getChannelData(c); for (let i = 0; i < d.length; i++) mono[i] += d[i] / buf.numberOfChannels; }
    // Build a 240-bin amplitude envelope immediately so #trkAudio shows the waveform even before Play
    const nb = 240, step = Math.max(1, Math.floor(mono.length / nb)), env = new Float32Array(nb);
    let maxEnv = 1e-6;
    for (let b = 0; b < nb; b++) {
      let pk = 0, a = b * step, e = Math.min(mono.length, a + step);
      for (let i = a; i < e; i += 4) { const v = Math.abs(mono[i]); if (v > pk) pk = v; }
      env[b] = pk; if (pk > maxEnv) maxEnv = pk;
    }
    for (let b = 0; b < nb; b++) env[b] = env[b] / maxEnv;
    S.audEnv = env;

    // 5 Hz RMS envelope for A/V desync correlation
    const rmsStep = Math.max(1, Math.floor(buf.sampleRate * 0.2));
    const rmsLen = Math.max(1, Math.floor(mono.length / rmsStep));
    const rmsVals = new Float32Array(rmsLen);
    for (let k = 0; k < rmsLen; k++) {
      let s2 = 0, a = k * rmsStep, e = Math.min(mono.length, a + rmsStep), cnt = 0;
      for (let i = a; i < e; i += 8) { s2 += mono[i] * mono[i]; cnt++; }
      rmsVals[k] = cnt ? Math.sqrt(s2 / cnt) : 0;
    }
    S.audFull = { dt: 0.2, vals: rmsVals };

    if (!audioOK()) {
      if (S.mode === 'audio') $('#audioStageSub').textContent = 'Audio model not loaded — waveform only';
      doneAudio('Audio model not loaded');
      return;
    }
    const x = toMono16k(mono, buf.sampleRate), seg = 96000, total = Math.ceil(x.length / seg), stride = Math.max(1, Math.ceil(total / 40));
    for (let s = 0; s < total && sid === S.sid; s += stride) await sendAudio(x.slice(s * seg, (s + 1) * seg), s * 6, sid);
    if (S.audioSegs.length === 0 && x.length > 0 && sid === S.sid) {
      await sendAudio(x.slice(0, Math.min(x.length, seg)), 0, sid, true);
    }
    doneAudio();
  } catch (e) {
    S.audioNote = 'audio not analysed: ' + (e.message || e);
    if (S.mode === 'audio' && sid === S.sid) $('#audioStageSub').textContent = S.audioNote;
    console.warn(e);
    doneAudio(S.mode === 'audio' ? S.audioNote : null);
  }
}
function liveAudioTick() {
  if (!S.running || S.mode !== 'camera' || !audioOK() || S.audioBusy || S.micLen < S.micRate * 3) return;
  const now = performance.now(); if (now - S.lastAudioSend < 3000) return; S.lastAudioSend = now;
  const all = new Float32Array(S.micLen); let o = 0; S.mic.forEach(a => { all.set(a, o); o += a.length; });
  const x = toMono16k(all.slice(Math.max(0, all.length - S.micRate * 6)), S.micRate), sid = S.sid;
  S.audioBusy = true; sendAudio(x, nowT() - x.length / 16000, sid).catch(console.warn).finally(() => { S.audioBusy = false; });
}

/* ====================================================================== analysis loop */
async function loop() {
  if (!S.running) return;
  if (video.readyState >= 2 && !video.paused && !video.ended && !S.busy && !S.stopped) {
    S.busy = true;
    try { await analyzeFrame(); } catch (e) { console.error(e); }
    S.busy = false;
  }
  setTimeout(loop, 30);
}

async function analyzeFrame() {
  const W = 480, H = Math.round(W * video.videoHeight / video.videoWidth) || 270;
  grab.width = W; grab.height = H; gctx.drawImage(video, 0, 0, W, H);
  const t = nowT();
  const blob = await new Promise(r => grab.toBlob(r, 'image/jpeg', 0.7));
  const fd = new FormData();
  fd.append('frame', blob, 'f.jpg');
  fd.append('sid', S.sid);
  fd.append('source', mediaType());
  fd.append('filename', S.fileName || 'frame.jpg');
  const r = await fetch('/api/analyze', { method: 'POST', body: fd });
  const j = await r.json();
  if (!r.ok || !j.ok) {
    S.stopped = true;
    showBanner('Analysis stopped: ' + (j.error || r.status) + (j.detail ? '\n' + j.detail : ''));
    if (S.onBatchDone) {
      try { video.pause(); } catch (e) {}
      S.ended = true; S.videoEnded = true;
      finishBatchItem({ error: j.error || 'Video analysis failed' });
    }
    return;
  }
  handleResult(j, t);
}

function loadImg(key, src) {
  if (!src) return;
  const im = new Image(); im.onload = () => { S.maps[key] = im; }; im.src = src;
}

function handleResult(j, t) {
  const np = performance.now();
  S.frames++; if (np - S.fpsT >= 1000) { S.fps = S.frames * 1000 / (np - S.fpsT); S.frames = 0; S.fpsT = np; }
  S.ms = j.ms;
  if (j.video) { S.vhist.push(j.video.score); if (S.vhist.length > 8) S.vhist.shift(); S.vp = S.vhist.reduce((a, b) => a + b, 0) / S.vhist.length; }
  if (!j.face) { if (cur() != null) S.bins.set(Math.round(t * 5), cur()); return; }
  S.face = j.face; S.faceT = np; S.eyes = j.eyes || []; S.last = j;
  if (!S.faceDraw) S.faceDraw = { ...j.face };
  if (j.p_fake != null) S.p = S.p == null ? j.p_fake : S.p * 0.65 + j.p_fake * 0.35;
  S.gen = ema(S.gen, j.fft.index); S.seam = ema(S.seam, j.seam);
  S.regions = S.regions ? { eyes: ema(S.regions.eyes, j.regions.eyes), mouth: ema(S.regions.mouth, j.regions.mouth), jaw: ema(S.regions.jaw, j.regions.jaw) } : j.regions;
  loadImg('heat', j.maps.cam); loadImg('disc', j.maps.disc); loadImg('noise', j.maps.noise);
  if (S.firstFaceT == null) S.firstFaceT = t;

  // blink detection from Haar eye presence
  const open = (j.eyes || []).length > 0 ? 1 : 0;
  S.eyeSig.push({ t, v: open }); while (S.eyeSig.length && S.eyeSig[0].t < t - 40) S.eyeSig.shift();
  if (S.prevEye === 1 && open === 0) S.closedStart = t;
  if (open === 1 && S.closedStart != null) { const d = t - S.closedStart; if (d > 0.04 && d <= 0.7) S.blinks.push(t); S.closedStart = null; }
  S.prevEye = open;

  // rPPG sample (mean green of forehead ROI)
  const f = j.face, W = grab.width, H = grab.height;
  const rx = clamp(Math.round((f.x + f.w * 0.3) * W), 0, W - 3), ry = clamp(Math.round((f.y + f.h * 0.1) * H), 0, H - 3);
  const rw = Math.max(2, Math.min(Math.round(f.w * W * 0.4), W - rx)), rh = Math.max(2, Math.min(Math.round(f.h * H * 0.16), H - ry));
  try {
    const d = gctx.getImageData(rx, ry, rw, rh).data; let g = 0;
    for (let i = 1; i < d.length; i += 4) g += d[i];
    S.ppg.push({ t, g: g / (d.length / 4) }); while (S.ppg.length && S.ppg[0].t < t - 30) S.ppg.shift();
  } catch (e) {}

  // mouth-region motion energy for A/V desync heuristic (video files)
  if (S.mode === 'file' && !f.fallback) {
    const mx = clamp(Math.round((f.x + f.w * 0.25) * W), 0, W - 4);
    const my = clamp(Math.round((f.y + f.h * 0.62) * H), 0, H - 4);
    const mw = Math.max(4, Math.min(Math.round(f.w * W * 0.50), W - mx));
    const mh = Math.max(4, Math.min(Math.round(f.h * H * 0.26), H - my));
    try {
      const md = gctx.getImageData(mx, my, mw, mh).data;
      const gw = 16, gh = 10, grid = new Float32Array(gw * gh);
      for (let gy = 0; gy < gh; gy++) {
        const sy = Math.min(mh - 1, Math.floor(gy * mh / gh));
        for (let gx = 0; gx < gw; gx++) {
          const sx = Math.min(mw - 1, Math.floor(gx * mw / gw));
          const p4 = (sy * mw + sx) * 4;
          grid[gy * gw + gx] = 0.299 * md[p4] + 0.587 * md[p4 + 1] + 0.114 * md[p4 + 2];
        }
      }
      if (S.mouthPrev) {
        let diff = 0;
        for (let i = 0; i < grid.length; i++) diff += Math.abs(grid[i] - S.mouthPrev[i]);
        S.mouthSig.push({ t, m: diff / (grid.length * 255) });
        if (S.mouthSig.length > 180) S.mouthSig.shift();
      }
      S.mouthPrev = grid;
    } catch (e) {}
  }

  // timeline data
  const idx = Math.round(t * 5), c = cur(); if (c != null) S.bins.set(idx, c);
  const early = S.bins.get(idx - 8);
  const cd = S.mode === 'image' ? 999 : t - S.lastFlagT;
  if (c != null && cd > 4 && c >= 0.75 && early != null && c - early >= 0.3) addFlag(t, 'Face Swap Jump', 'jump');
  else if (c != null && cd > 8 && c >= 0.85) addFlag(t, 'High-Confidence Synthetic', 'crit');
  else if (c != null && cd > 6 && c >= 0.50) addFlag(t, S.mode === 'image' ? 'Image Manipulation' : 'Elevated Manipulation', 'elev');
  else if (j.seam >= 0.65 && cd > 8) addFlag(t, 'Jaw/Neck Seam Anomaly', 'seam');
  else if (j.fft && j.fft.index >= 0.70 && cd > 8) addFlag(t, 'FFT Spectral Peak', 'fft');
  const ti = Math.round(t / 1.5); if (!S.thumbs.has(ti)) addThumb(ti);
  if ((S.mode === 'file' || S.mode === 'camera') && (!S.lastDbSave || np - S.lastDbSave > 4000)) {
    S.lastDbSave = np;
    saveDetection();
  }
}

function snapshot(w) {
  if (S.mode === 'audio' || !grab.width || !grab.height) return '';
  const c = document.createElement('canvas'); c.width = w; c.height = Math.round(w * grab.height / grab.width);
  c.getContext('2d').drawImage(grab, 0, 0, c.width, c.height); return c.toDataURL('image/jpeg', 0.75);
}
function addFlag(t, label, kind) {
  S.flags.push({ t, label, kind, p: cur(), snap: snapshot(320) }); S.lastFlagT = t;
  toast(`Flag @ ${fmt(t)} — ${label}`);
}
function addThumb(ti) {
  const c = document.createElement('canvas'); c.width = 96; c.height = Math.round(96 * grab.height / grab.width);
  c.getContext('2d').drawImage(grab, 0, 0, c.width, c.height);
  const im = new Image(); im.src = c.toDataURL('image/jpeg', 0.6);
  S.thumbs.set(ti, { img: im, p: S.p });
}

/* ====================================================================== biometrics (heuristic) */
function ppgTick() {
  const now = performance.now(); if (now - S.lastPpg < 1000) return; S.lastPpg = now;
  const tNow = nowT();
  const win = S.ppg.filter(s => s.t >= tNow - 10 && s.t <= tNow + 0.01);
  if (win.length < 40 || win[win.length - 1].t - win[0].t < 7) { S.pulse = { bpm: null, strength: null, score: null }; S.ppgY = null; S.bio = null; return; }
  const t0 = win[0].t, dur = win[win.length - 1].t - t0, N = Math.floor(dur * 10);
  const x = new Float32Array(N); let j = 0;
  for (let i = 0; i < N; i++) {
    const tt = t0 + i / 10; while (j < win.length - 2 && win[j + 1].t < tt) j++;
    const a = win[j], b = win[j + 1]; x[i] = a.g + (b.g - a.g) * clamp((tt - a.t) / Math.max(1e-6, b.t - a.t));
  }
  const y = new Float32Array(N);
  for (let i = 0; i < N; i++) {
    let s = 0, c = 0; for (let k = Math.max(0, i - 5); k <= Math.min(N - 1, i + 5); k++) { s += x[k]; c++; }
    y[i] = (x[i] - s / c) * (0.5 - 0.5 * Math.cos(2 * Math.PI * i / (N - 1)));
  }
  let tot = 0, peak = 0, pf = 0;
  for (let f = 0.7; f <= 3.0; f += 0.05) {
    let re = 0, im = 0; for (let i = 0; i < N; i++) { const a = 2 * Math.PI * f * i / 10; re += y[i] * Math.cos(a); im -= y[i] * Math.sin(a); }
    const pw = re * re + im * im; tot += pw; if (pw > peak) { peak = pw; pf = f; }
  }
  const strength = tot > 0 ? peak / tot : 0;
  S.pulse = { bpm: pf * 60, strength, score: clamp((strength - 0.07) / 0.18) };
  S.ppgY = y;

  // biological inconsistency score
  const obs = Math.min(30, tNow - (S.firstFaceT ?? tNow));
  let blinkAnom = null, rate = null;
  if (obs >= 15) {
    rate = S.blinks.filter(b => b >= tNow - obs).length / obs * 60;
    blinkAnom = rate < 4 ? clamp((4 - rate) / 4) : rate > 40 ? clamp((rate - 40) / 20) : 0;
  }
  const pulseAnom = 1 - S.pulse.score;
  S.bio = ema(S.bio, blinkAnom == null ? pulseAnom : 0.5 * pulseAnom + 0.5 * blinkAnom, 0.4);
  S.bioNote = `pulse ${S.pulse.bpm.toFixed(0)} bpm (strength ${(strength * 100).toFixed(0)}%)` + (rate != null ? ` · blinks ${rate.toFixed(0)}/min` : ' · blink rate pending');
  if (!S.noBlinkFlagged && obs >= 25 && S.blinks.length === 0) { S.noBlinkFlagged = true; addFlag(tNow, 'No Blink >25s', 'bio'); }
}

function pearson(xs, ys) {
  const n = xs.length;
  if (n < 6) return null;
  let mx = 0, my = 0;
  for (let i = 0; i < n; i++) { mx += xs[i]; my += ys[i]; }
  mx /= n; my /= n;
  let num = 0, dx = 0, dy = 0;
  for (let i = 0; i < n; i++) {
    const a = xs[i] - mx, b = ys[i] - my;
    num += a * b; dx += a * a; dy += b * b;
  }
  const den = Math.sqrt(dx * dy);
  return den > 1e-8 ? num / den : null;
}

function audAt(t) {
  if (!S.audFull || !S.audFull.vals.length) return 0;
  const idx = clamp(Math.floor(t / S.audFull.dt), 0, S.audFull.vals.length - 1);
  return S.audFull.vals[idx];
}

function desyncTick() {
  if (S.mode !== 'file' || !S.audFull) return;
  const now = performance.now();
  if (now - S.lastDesync < 900) return;
  S.lastDesync = now;
  const sig = S.mouthSig;
  if (sig.length < 10 || sig[sig.length - 1].t - sig[0].t < 3.5) return;

  const ms = sig.map(s => s.m);
  const a0 = sig.map(s => audAt(s.t));
  let maxA = 0;
  for (const v of a0) if (v > maxA) maxA = v;
  if (maxA < 0.008) {
    S.desync = 0.12;
    S.desyncNote = 'silent / low-speech audio track';
    return;
  }
  const r0 = pearson(ms, a0);
  if (r0 == null) return;

  let bestR = r0, bestLag = 0;
  for (const lag of [-0.4, -0.2, 0.2, 0.4]) {
    const r = pearson(ms, sig.map(s => audAt(s.t + lag)));
    if (r != null && r > bestR) { bestR = r; bestLag = lag; }
  }
  let raw;
  if (bestLag !== 0 && r0 < 0.22 && (bestR - r0) >= 0.18) {
    raw = clamp(0.50 + (bestR - r0) * 1.4, 0, 1);
    S.desyncNote = `~${Math.round(Math.abs(bestLag) * 1000)} ms A/V lag (r=${r0.toFixed(2)})`;
  } else {
    raw = clamp(0.55 - r0 * 0.75, 0.05, 0.92);
    S.desyncNote = `mouth-audio sync r=${r0.toFixed(2)}`;
  }
  S.desync = ema(S.desync, raw, 0.35);
}

/* ====================================================================== overlay drawing */
const dpr = () => window.devicePixelRatio || 1;
function sevColor(p) { return p >= 0.8 ? '#dc2626' : p >= 0.5 ? '#d97706' : '#0d9488'; }

function drawOverlay() {
  const c = overlay, ctx = c.getContext('2d'), d = dpr();
  const W = c.clientWidth, H = c.clientHeight; if (!W || !H) return;
  if (c.width !== Math.round(W * d) || c.height !== Math.round(H * d)) { c.width = Math.round(W * d); c.height = Math.round(H * d); }
  ctx.setTransform(d, 0, 0, d, 0, 0); ctx.clearRect(0, 0, W, H);
  if (!(S.running || S.mode === 'image') || !S.face || (S.mode !== 'image' && performance.now() - S.faceT > 1200) || (S.p ?? cur()) == null) return;
  S.faceDraw = { x: lerp(S.faceDraw.x, S.face.x, 0.3), y: lerp(S.faceDraw.y, S.face.y, 0.3), w: lerp(S.faceDraw.w, S.face.w, 0.3), h: lerp(S.faceDraw.h, S.face.h, 0.3) };
  const pp = S.p ?? cur();
  const f = S.faceDraw, x = f.x * W, y = f.y * H, w = f.w * W, h = f.h * H, col = sevColor(pp);
  const ell = () => { ctx.beginPath(); ctx.ellipse(x + w / 2, y + h / 2, w / 2, h / 2, 0, 0, Math.PI * 2); };
  const drawMap = (im, a) => { if (!im) return; ctx.save(); ell(); ctx.clip(); ctx.globalAlpha = a; ctx.imageSmoothingEnabled = true; ctx.drawImage(im, x, y, w, h); ctx.restore(); };

  if (layers.noise) drawMap(S.maps.noise, 0.8);
  if (layers.disc) drawMap(S.maps.disc, 0.8);
  if (layers.heat) drawMap(S.maps.heat, 0.4 + 0.6 * pp);

  if (layers.mesh) {
    ctx.save(); ell(); ctx.clip(); ctx.strokeStyle = 'rgba(6,182,212,.55)'; ctx.fillStyle = 'rgba(207,250,254,.92)'; ctx.lineWidth = 1;
    const n = 8;
    for (let i = 0; i <= n; i++) {
      ctx.beginPath(); ctx.moveTo(x + w * i / n, y); ctx.lineTo(x + w * i / n, y + h); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(x, y + h * i / n); ctx.lineTo(x + w, y + h * i / n); ctx.stroke();
      for (let k = 0; k < n; k++) { ctx.beginPath(); ctx.moveTo(x + w * i / n, y + h * k / n); ctx.lineTo(x + w * (i + 1) / n, y + h * (k + 1) / n); ctx.stroke(); }
    }
    for (let i = 0; i <= n; i++) for (let k = 0; k <= n; k++) ctx.fillRect(x + w * i / n - 1, y + h * k / n - 1, 2, 2);
    ctx.restore(); ell(); ctx.strokeStyle = '#06b6d4'; ctx.lineWidth = 1.5; ctx.stroke();
  }

  if (layers.blink) {
    ctx.strokeStyle = '#06b6d4'; ctx.fillStyle = '#cffafe'; ctx.lineWidth = 1.5; ctx.font = '600 10px JetBrains Mono, monospace';
    S.eyes.forEach(e => ctx.strokeRect(e[0] * W, e[1] * H, e[2] * W, e[3] * H));
    const now = nowT(), rate = S.blinks.filter(b => b >= now - 30).length;
    ctx.fillText(`EYES ${S.eyes.length ? 'OPEN' : 'CLOSED/NOT FOUND'} · BLINKS(30s): ${rate} · TOTAL ${S.blinks.length}`, x, y + h + 14);
  }

  // bounding box + label
  const fake = pp >= 0.5;
  ctx.strokeStyle = col; ctx.lineWidth = 2; ctx.strokeRect(x, y, w, h);
  const cl = Math.min(18, w * 0.15); ctx.lineWidth = 4;
  [[x, y, 1, 1], [x + w, y, -1, 1], [x, y + h, 1, -1], [x + w, y + h, -1, -1]].forEach(([cx, cy, sx, sy]) => {
    ctx.beginPath(); ctx.moveTo(cx, cy + sy * cl); ctx.lineTo(cx, cy); ctx.lineTo(cx + sx * cl, cy); ctx.stroke();
  });
  const label = fake ? `Deepfake Detected // ${pct(pp)} Probability // Face Swap Artifacts` : `Authentic // ${pct(pp)} Fake Probability // No Manipulation Indicators`;
  ctx.font = '700 11px JetBrains Mono, monospace'; const tw = ctx.measureText(label).width + 12, ly = y - 22 < 0 ? y + h + 4 : y - 22;
  ctx.fillStyle = col; ctx.fillRect(x, ly, Math.min(tw, W - x), 18);
  ctx.fillStyle = '#faf6ed'; ctx.fillText(label, x + 6, ly + 13, W - x - 8);

  // magnifier callout on the jaw / neck seam
  const vis = activeVisual();
  if (!f.fallback && vis.w && vis.h) {
    const r = Math.min(W, H) * 0.13, jx = x + w * 0.5, jy = y + h * 0.88;
    const right = x + w + r + 24 < W, cx = right ? x + w + r + 12 : Math.max(r + 8, x - r - 12), cy = clamp(jy, r + 8, H - r - 28);
    const sw = f.w * 0.5 * vis.w, sh = sw, sx = (f.x + f.w * 0.25) * vis.w, sy = (f.y + f.h * 0.88) * vis.h - sh / 2;
    ctx.save(); ctx.beginPath(); ctx.arc(cx, cy, r, 0, Math.PI * 2); ctx.clip();
    try { ctx.drawImage(vis.el, clamp(sx, 0, vis.w - 1), clamp(sy, 0, vis.h - 1), sw, sh, cx - r, cy - r, r * 2, r * 2); } catch (e) {}
    ctx.restore();
    const sc = S.seam == null ? 0 : S.seam, scol = sevColor(sc);
    ctx.strokeStyle = scol; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(cx, cy, r, 0, Math.PI * 2); ctx.stroke();
    ctx.setLineDash([4, 3]); ctx.beginPath(); ctx.moveTo(jx, jy); ctx.lineTo(cx + (right ? -r : r) * 0.9, cy); ctx.stroke(); ctx.setLineDash([]);
    const txt = `Seam Discontinuity: ${Math.round(sc * 100)}% anomaly`; ctx.font = '700 10px JetBrains Mono, monospace';
    const tw2 = ctx.measureText(txt).width + 10; ctx.fillStyle = scol; ctx.fillRect(cx - tw2 / 2, cy + r + 4, tw2, 16);
    ctx.fillStyle = '#faf6ed'; ctx.fillText(txt, cx - tw2 / 2 + 5, cy + r + 16);
  }
}

/* ====================================================================== timeline */
function fitCanvas(c) {
  const d = dpr(), W = c.clientWidth, H = c.clientHeight;
  if (c.width !== Math.round(W * d) || c.height !== Math.round(H * d)) { c.width = Math.round(W * d); c.height = Math.round(H * d); }
  const ctx = c.getContext('2d'); ctx.setTransform(d, 0, 0, d, 0, 0); return { ctx, w: W, h: H };
}
function axis() {
  if (S.mode === 'file') return { t0: 0, t1: Math.max(isFinite(video.duration) ? video.duration : 60, 1) };
  if (S.mode === 'audio') return { t0: 0, t1: Math.max(isFinite(audioEl.duration) ? audioEl.duration : 6, 1) };
  if (S.mode === 'camera') { const e = nowT(), t0 = Math.max(0, e - 60); return { t0, t1: t0 + 60 }; }
  return { t0: 0, t1: 60 };
}
const heatCol = p => `hsl(${Math.round(168 * (1 - clamp(p * 1.1)))},78%,40%)`;

function drawTimeline() {
  const ax = axis(), span = ax.t1 - ax.t0;
  { // track 1
    const { ctx, w, h } = fitCanvas($('#trkHeat')); ctx.clearRect(0, 0, w, h);
    ctx.strokeStyle = 'rgba(212,196,168,0.55)'; ctx.lineWidth = 1; for (let i = 1; i < 4; i++) { ctx.beginPath(); ctx.moveTo(0, h * i / 4); ctx.lineTo(w, h * i / 4); ctx.stroke(); }
    const bw = Math.max(1, w * 0.2 / span + 0.5);
    for (let i = Math.ceil(ax.t0 * 5); i <= Math.floor(ax.t1 * 5); i++) {
      const p = S.bins.get(i); if (p == null) continue;
      ctx.fillStyle = heatCol(p); ctx.globalAlpha = 0.28; ctx.fillRect((i / 5 - ax.t0) / span * w, 0, bw, h);
      ctx.globalAlpha = 1; ctx.fillRect((i / 5 - ax.t0) / span * w, h - p * h, bw, p * h);
    }
    ctx.globalAlpha = 1; ctx.setLineDash([4, 4]); ctx.strokeStyle = isDark() ? 'rgba(186,243,252,.28)' : 'rgba(30,45,48,.35)'; ctx.beginPath(); ctx.moveTo(0, h * 0.5); ctx.lineTo(w, h * 0.5); ctx.stroke(); ctx.setLineDash([]);
  }
  { // track 2
    const { ctx, w, h } = fitCanvas($('#trkFlags')); ctx.clearRect(0, 0, w, h); S.flagHits = [];
    ctx.strokeStyle = isDark() ? 'rgba(148,226,238,.25)' : '#d4c4a8'; ctx.beginPath(); ctx.moveTo(0, h - 8); ctx.lineTo(w, h - 8); ctx.stroke();
    ctx.font = '600 9px JetBrains Mono, monospace';
    if (!S.flags.length) {
      ctx.fillStyle = canvasTextCol(true);
      ctx.fillText(S.running || S.ended ? 'Monitoring frames — no artifact spikes flagged above 50%' : 'Facial artifact flags appear here when detected', 8, h / 2 + 2);
    }
    S.flags.forEach((fl, i) => {
      if (fl.t < ax.t0 || fl.t > ax.t1) return;
      const x = (fl.t - ax.t0) / span * w, top = 4 + (i % 2) * 14, col = fl.kind === 'bio' ? '#0891b2' : sevColor(fl.p ?? 1);
      ctx.strokeStyle = col; ctx.beginPath(); ctx.moveTo(x, top); ctx.lineTo(x, h - 8); ctx.stroke();
      ctx.fillStyle = col; ctx.beginPath(); ctx.moveTo(x, top); ctx.lineTo(x + 9, top + 4); ctx.lineTo(x, top + 8); ctx.fill();
      const lbl = `Frame ${fmt(fl.t)} ${fl.label}`; const tw = ctx.measureText(lbl).width;
      const lx = x + 12 + tw > w ? x - 14 - tw : x + 12; ctx.fillStyle = canvasTextCol(false); ctx.fillText(lbl, lx, top + 8);
      S.flagHits.push({ x: x - 6, y: 0, w: 14 + tw + 6, h: h, fl });
    });
  }
  { // track 4 filmstrip
    const { ctx, w, h } = fitCanvas($('#trkFilm')); ctx.clearRect(0, 0, w, h);
    const th = h - 6, tw = Math.round(th * 16 / 9), n = Math.max(1, Math.floor(w / tw));
    for (let k = 0; k < n; k++) {
      const t = ax.t0 + (k + 0.5) / n * span, ti = Math.round(t / 1.5);
      let e = S.thumbs.get(ti) || S.thumbs.get(ti - 1) || S.thumbs.get(ti + 1);
      const x = k * tw; ctx.fillStyle = glassCanvasBg(0.55); ctx.fillRect(x + 1, 3, tw - 2, th);
      if (e && e.img.complete) { ctx.drawImage(e.img, x + 1, 3, tw - 2, th); ctx.strokeStyle = heatCol(e.p); ctx.lineWidth = 2; ctx.strokeRect(x + 1, 3, tw - 2, th); }
    }
  }
  { // track 3 audio waveform fallback (when decoded and live spectrogram isn't scrolling)
    if (!S.liveSpec) {
      const { ctx, w, h } = fitCanvas($('#trkAudio'));
      ctx.clearRect(0, 0, w, h);
      ctx.fillStyle = glassCanvasBg(0.85); ctx.fillRect(0, 0, w, h);
      if (S.audEnv && S.audEnv.length) {
        const n = S.audEnv.length, bw = w / n;
        for (let i = 0; i < n; i++) {
          const amp = Math.max(0.06, S.audEnv[i]), bh = amp * (h - 8);
          ctx.fillStyle = isDark() ? '#22d3ee' : '#0891b2'; ctx.globalAlpha = 0.72;
          ctx.fillRect(i * bw, (h - bh) / 2, Math.max(1, bw - 0.6), bh);
        }
        ctx.globalAlpha = 1;
      } else {
        ctx.font = '600 9px JetBrains Mono, monospace'; ctx.fillStyle = canvasTextCol(true);
        ctx.fillText(S.running && S.hasAudio ? 'Listening for audio signal…' : 'Audio waveform / live spectrogram appears here', 8, h / 2 + 3);
      }
    }
    const { ctx, w, h } = fitCanvas($('#trkAudioScore')); ctx.clearRect(0, 0, w, h);
    if (!S.audioSegs.length) {
      ctx.font = '600 8px JetBrains Mono, monospace'; ctx.fillStyle = canvasTextCol(true);
      ctx.fillText(S.running && audioOK() ? 'scanning audio windows…' : 'voice-clone score strip', 6, h - 3);
    } else {
      S.audioSegs.forEach(s => { if (s.t1 < ax.t0 || s.t0 > ax.t1) return;
        const x0 = (Math.max(s.t0, ax.t0) - ax.t0) / span * w, x1 = (Math.min(s.t1, ax.t1) - ax.t0) / span * w;
        ctx.fillStyle = heatCol(s.p); ctx.fillRect(x0, 0, Math.max(2, x1 - x0 - 1), h); });
    }
  }
  const ph = $('#playhead'), trk = $('#trkHeat'), tr = $('#tracks');
  const off = trk.getBoundingClientRect().left - tr.getBoundingClientRect().left;
  const xp = clamp((nowT() - ax.t0) / span) * trk.clientWidth; ph.style.left = (off + xp) + 'px';
}

function audioTick() {
  const c = $('#trkAudio'), d = dpr(), W = Math.round(c.clientWidth * d), H = Math.round(c.clientHeight * d); if (!W || !H) return;
  if (!S.running || !S.hasAudio || !analyser) return;
  if (S.mode === 'file' && video.paused) return;
  if (S.mode === 'audio' && audioEl.paused) return;
  const ctx = c.getContext('2d');
  if (c.width !== W || c.height !== H || !S.liveSpec) { c.width = W; c.height = H; ctx.fillStyle = glassCanvasBg(0.95); ctx.fillRect(0, 0, W, H); S.liveSpec = true; }
  analyser.getByteFrequencyData(freq);
  const step = 2; ctx.setTransform(1, 0, 0, 1, 0, 0); ctx.drawImage(c, -step, 0);
  const bins = Math.floor(freq.length * 0.6);
  for (let y = 0; y < H; y += 2) {
    const v = freq[Math.floor((1 - y / H) * (bins - 1))] / 255;
    ctx.fillStyle = v < 0.03 ? glassCanvasBg(0.95) : `hsl(${190 - v * 12},78%,${82 - v * 48}%)`; ctx.fillRect(W - step, y, step, 2);
  }
}

// timeline interaction
function trackT(ev, canvas) { const r = canvas.getBoundingClientRect(), ax = axis(); return ax.t0 + clamp((ev.clientX - r.left) / r.width) * (ax.t1 - ax.t0); }
$('#tracks').addEventListener('click', ev => {
  const c = ev.target.closest('canvas'); if (!c) return;
  if (c.id === 'trkFlags') {
    const r = c.getBoundingClientRect(), x = ev.clientX - r.left, hit = S.flagHits.find(hh => x >= hh.x && x <= hh.x + hh.w);
    if (hit) { showFlag(hit.fl); return; }
  }
  if (S.mode === 'file') video.currentTime = trackT(ev, c);
  else if (S.mode === 'audio') audioEl.currentTime = trackT(ev, c);
});
$('#tracks').addEventListener('mousemove', ev => {
  const c = ev.target.closest('canvas'), tip = $('#tip'); if (!c) { tip.classList.add('hidden'); return; }
  const t = trackT(ev, c);
  let p = S.bins.get(Math.round(t * 5));
  if (c.id === 'trkAudio' || c.id === 'trkAudioScore') {
    const seg = S.audioSegs.find(s => t >= s.t0 && t <= s.t1);
    p = seg ? seg.p : null;
  }
  tip.textContent = `${fmt(t)}` + (p != null ? ` · ${pct(p)} fake` : ''); tip.classList.remove('hidden');
  const tr = $('#tracks').getBoundingClientRect(); tip.style.left = (ev.clientX - tr.left + 12) + 'px'; tip.style.top = (ev.clientY - tr.top - 26) + 'px';
});
$('#tracks').addEventListener('mouseleave', () => $('#tip').classList.add('hidden'));

function showFlag(fl) {
  if (S.mode === 'file') video.currentTime = fl.t;
  const wrap = document.createElement('div');
  wrap.innerHTML = `<img src="${fl.snap}" alt=""><div class="row"><span>Frame ${fmt(fl.t)} — <b>${fl.label}</b> · ${pct(fl.p ?? 0)} fake probability</span></div>`;
  const row = document.createElement('div'); row.className = 'row';
  const b = document.createElement('button'); b.className = 'btn primary'; b.textContent = 'Annotate this frame'; b.onclick = () => annotate(fl.snap);
  row.appendChild(b); wrap.appendChild(row); openModal('Forensic Flag', wrap);
}

/* ====================================================================== biometric graphs */
function refBlink(t) { const ph = ((t % 3.8) + 3.8) % 3.8; return ph > 3.4 && ph < 3.65 ? 0 : 1; }
function drawBio() {
  { const { ctx, w, h } = fitCanvas($('#bioGraph')); ctx.clearRect(0, 0, w, h);
    const now = nowT(), win = 20, t0 = now - win;
    ctx.font = '600 9px JetBrains Mono, monospace'; ctx.fillStyle = canvasTextCol(true);
    ctx.fillText('NATURAL BLINK PATTERN (reference ≈16/min)', 6, 11); ctx.fillText('MEASURED EYE-OPEN SIGNAL', 6, h / 2 + 8);
    ctx.setLineDash([4, 3]); ctx.strokeStyle = isDark() ? '#2dd4bf' : '#0d9488'; ctx.lineWidth = 1.5; ctx.beginPath();
    for (let x = 0; x <= w; x += 2) { const y = 16 + (1 - refBlink(t0 + x / w * win)) * 0 + (refBlink(t0 + x / w * win) ? 0 : 22); x ? ctx.lineTo(x, 16 + (refBlink(t0 + x / w * win) ? 0 : 22)) : ctx.moveTo(x, y); }
    ctx.stroke(); ctx.setLineDash([]);
    ctx.strokeStyle = isDark() ? '#22d3ee' : '#0891b2'; ctx.lineWidth = 2; ctx.beginPath(); let first = true;
    S.eyeSig.forEach(s => { if (s.t < t0) return; const x = (s.t - t0) / win * w, y = h / 2 + 16 + (s.v ? 0 : 22); if (first) { ctx.moveTo(x, y); first = false; } else ctx.lineTo(x, y); });
    ctx.stroke();
    ctx.fillStyle = '#d97706'; S.blinks.forEach(b => { if (b >= t0) ctx.fillRect((b - t0) / win * w - 1, h - 8, 3, 6); });
  }
  { const { ctx, w, h } = fitCanvas($('#ppgGraph')); ctx.clearRect(0, 0, w, h);
    ctx.font = '600 9px JetBrains Mono, monospace'; ctx.fillStyle = canvasTextCol(true); ctx.fillText('rPPG (forehead green channel, detrended)', 6, 11);
    if (S.ppgY) {
      const y = S.ppgY; let mx = 1e-6; for (const v of y) mx = Math.max(mx, Math.abs(v));
      ctx.strokeStyle = isDark() ? '#22d3ee' : '#0891b2'; ctx.lineWidth = 1.5; ctx.beginPath();
      for (let i = 0; i < y.length; i++) { const px = i / (y.length - 1) * w, py = h / 2 + 6 - y[i] / mx * (h / 2 - 16); i ? ctx.lineTo(px, py) : ctx.moveTo(px, py); }
      ctx.stroke();
    } else ctx.fillText('collecting… (needs ~10 s of a steady face)', 6, h / 2 + 6);
  }
}

/* ====================================================================== UI state */
function level(v) { return v >= 0.9 ? ['CRITICAL', 'crit'] : v >= 0.8 ? ['HIGH', 'high'] : v >= 0.6 ? ['ELEVATED', 'elev'] : v >= 0.3 ? ['MODERATE', 'mod'] : ['LOW', 'low']; }
function setCard(k, v, note, naTag) {
  const c = $('#card-' + k), val = $('.val', c), lv = $('.lvl', c), bar = $('.bar i', c);
  c.className = 'card';
  if (v == null) { c.classList.add('na'); val.textContent = 'N/A'; lv.textContent = naTag || '—'; bar.style.width = '0'; }
  else { const [t, cls] = level(v); c.classList.add(cls); val.textContent = pct(v); lv.textContent = t; bar.style.width = (v * 100) + '%'; }
  if (note) $('.note', c).textContent = note;
}
const overall = () => S.ended && S.final != null ? S.final : cur();
let lastUI = 0;
function updateUI() {
  const p = overall();
  // header
  const st = $('#statusText'), bd = $('#alertBadge'), th = $('#threat');
  th.className = 'threat';
  if (!S.running && !S.ended) { st.textContent = 'AWAITING INPUT — start the camera or load/drop an image, audio, or video'; bd.className = 'badge idle'; bd.textContent = 'STANDBY'; $('#threatTxt').textContent = '—'; }
  else if (p == null) {
    st.textContent = S.mode === 'audio' ? (S.ended ? 'AUDIO ANALYSIS UNAVAILABLE' : 'ANALYZING AUDIO…') : S.mode === 'image' ? (S.ended ? 'NO FACE DETECTED IN IMAGE' : 'ANALYZING IMAGE…') : 'ANALYZING… (no face detected yet)';
    bd.className = 'badge idle'; bd.textContent = S.ended ? 'NO RESULT' : 'SCANNING'; $('#threatTxt').textContent = '—';
  }
  else {
    const mode = S.ended ? 'ANALYSIS COMPLETE' : 'LIVE ANALYSIS';
    if (p >= 0.5) {
      const conf = p >= 0.8 ? 'High' : p >= 0.65 ? 'Moderate' : 'Low';
      st.textContent = `${mode}: DEEPFAKE DETECTED (${conf} Confidence: ${pct(p)})`;
      bd.className = 'badge ' + (p >= 0.8 ? 'bad' : 'elev'); bd.textContent = 'MANIPULATION DETECTED';
    } else {
      const conf = p <= 0.2 ? 'High' : p <= 0.35 ? 'Moderate' : 'Low';
      st.textContent = `${mode}: NO MANIPULATION DETECTED (${conf} Confidence: ${pct(1 - p)} authentic)`;
      bd.className = 'badge ok'; bd.textContent = 'NO MANIPULATION DETECTED';
    }
    th.classList.add(p >= 0.8 ? 'high' : p >= 0.5 ? 'elev' : 'low'); $('#threatTxt').textContent = p >= 0.8 ? 'RED: HIGH RISK' : p >= 0.5 ? 'ORANGE: ELEVATED' : 'GREEN: LOW RISK';
  }
  // gauge
  const arc = $('#gArc'), C = 2 * Math.PI * 78;
  if (p == null) { arc.style.strokeDasharray = `0 ${C}`; arc.style.stroke = '#617173'; $('#gVal').textContent = '--'; $('#gRisk').textContent = '—'; $('#gRisk').style.fill = '#617173'; }
  else { arc.style.strokeDasharray = `${C * p} ${C}`; arc.style.stroke = sevColor(p); $('#gVal').textContent = pct(p); const g = $('#gRisk'); g.textContent = p >= 0.8 ? 'HIGH RISK' : p >= 0.5 ? 'ELEVATED RISK' : 'LOW RISK'; g.style.fill = sevColor(p); }
  // cards
  const ms = k => serverInfo && serverInfo.models && serverInfo.models[k].loaded;
  setCard('face', S.p, ms('image') ? 'Image model · XceptionNet · Grad-CAM' : 'Image model not loaded', ms('image') ? '—' : 'NOT LOADED');
  setCard('lip', S.ap, ms('audio') ? (S.audioNote || 'Audio model · LCNN-LFCC · voice only (lip-sync not checked)') : 'Audio model not loaded', ms('audio') ? (S.running ? 'LISTENING' : '—') : 'NOT LOADED');
  setCard('gen', S.vp, ms('video') ? 'Video model · EfficientNet-B0 · mean of last 8 frames' : 'Video model not loaded', ms('video') ? '—' : 'NOT LOADED');
  if (S.bio != null) setCard('bio', S.bio, 'Heuristic · ' + S.bioNote); else setCard('bio', null, S.running ? 'Calibrating… needs ~10 s of steady face' : 'Heuristic · needs ~10 s of video', S.running ? 'CALIBRATING' : '—');
  if (S.desync != null) setCard('sync', S.desync, 'Heuristic · ' + S.desyncNote);
  else if (S.mode === 'file') setCard('sync', null, S.running ? 'Calibrating… needs ~4 s of speech + face' : 'Heuristic · mouth motion vs. audio envelope', S.running ? 'CALIBRATING' : '—');
  else setCard('sync', null, 'Video-only heuristic (requires video + audio track)', '—');
  // inspector
  const L = S.last;
  if (L) {
    const setI = (id, v) => { const e = $(id); if (v && e.dataset.v !== v.slice(-40)) { e.src = v; e.dataset.v = v.slice(-40); } };
    setI('#imgEyes', L.crops.eyes); setI('#imgMouth', L.crops.mouth); setI('#imgNeck', L.crops.neck); setI('#imgFft', L.fft.img);
    const R = S.regions || { eyes: 0, mouth: 0, jaw: 0 };
    [['Eyes', R.eyes, 'Unnatural Gaze Alignment'], ['Mouth', R.mouth, 'Inconsistent Teeth Texture'], ['Neck', R.jaw, 'Blending Artifacts']].forEach(([k, s, txt]) => {
      const flagged = S.p >= 0.5 && s >= 0.55, cap = $('#cap' + k);
      cap.textContent = flagged ? `${txt} (${Math.round(s * 100)}% model attention)` : `No anomaly attributed (${Math.round(s * 100)}% attention)`;
      cap.className = flagged ? 'flag' : ''; $('#bar' + k).style.width = (s * 100) + '%';
    });
    $('#fftTxt').innerHTML = `HF/LF spectral ratio <b>${L.fft.ratio.toFixed(2)}</b> · artifact index <b>${pct(S.gen ?? 0)}</b> (heuristic).<br>Bright rings or grid peaks at high frequency can indicate up-sampling artifacts.`;
  }
  // bio stats
  const now = nowT(), r30 = S.blinks.filter(b => b >= now - 30).length;
  $('#bioStats').innerHTML = S.firstFaceT == null ? 'Blink / pulse signals appear once a face is tracked.' :
    `Blinks: <b>${S.blinks.length}</b> total · ${r30} in last 30 s<br>` + (S.pulse.bpm != null ? `Pulse estimate: <b>${S.pulse.bpm.toFixed(0)} bpm</b> · signal strength ${(S.pulse.strength * 100).toFixed(0)}%` : 'Pulse: collecting…') +
    '<br><span class="dim">Eye state from Haar detection; rPPG is sensitive to lighting &amp; compression.</span>';
  $('#fpsInfo').textContent = S.mode === 'image' ? (previewImg.naturalWidth ? `${previewImg.naturalWidth}×${previewImg.naturalHeight} · ${S.ms} ms · ${serverInfo ? serverInfo.device : ''}` : '—')
    : S.mode === 'audio' ? `${S.audioSegs.length} segment(s) · ${serverInfo ? serverInfo.device : ''}`
    : S.running ? `${S.fps.toFixed(1)} fps · ${S.ms} ms/frame · ${serverInfo ? serverInfo.device : ''}` : '—';
  $('#timeInfo').textContent = S.mode === 'file' ? `${fmt(video.currentTime)} / ${fmt(video.duration || 0)}` : S.mode === 'audio' ? `${fmt(audioEl.currentTime)} / ${fmt(audioEl.duration || 0)}` : S.mode === 'image' ? 'IMAGE' : S.mode === 'camera' ? fmt(nowT()) : '00:00';
  const wp = $('#worldPanel');
  if (wp) {
    wp.classList.toggle('alert', p != null && p >= 0.5);
    if (!selectedNode) $('#nodeReadout').textContent = p != null && p >= 0.5 ? '10 NODES · ALERT' : S.running ? '10 NODES · SCANNING' : '10 NODES · STANDBY';
  }
  const hud = $('#scanHud'), tag = $('#scanTag');
  if (hud) {
    const active = S.running && !S.ended && (S.mode !== 'file' || !video.paused);
    hud.classList.toggle('hidden', !active);
    if (active && tag) {
      tag.textContent = S.mode === 'image' ? 'SCANNING FACIAL ARTIFACTS…'
        : S.mode === 'audio' ? 'SCANNING AUDIO SPECTRAL VECTORS…'
        : 'LIVE BIOMETRIC SCAN ACTIVE';
    }
  }
}

function showBanner(msg) { const b = $('#banner'); b.textContent = msg; b.classList.remove('hidden'); }

/* ====================================================================== layer toggles */
function syncChips() {
  $$('.chip').forEach(c => { const on = layers[c.dataset.layer]; c.classList.toggle('on', on); $('b', c).textContent = on ? '[ON]' : '[OFF]'; });
  $('#btnForensic').classList.toggle('on', forensic);
}
$$('.chip').forEach(c => c.onclick = () => { layers[c.dataset.layer] = !layers[c.dataset.layer]; syncChips(); });
$('#btnForensic').onclick = () => {
  forensic = !forensic;
  Object.keys(layers).forEach(k => layers[k] = forensic ? true : k === 'heat');
  syncChips(); toast(forensic ? 'Forensic view: all overlays enabled' : 'Forensic view off');
};

/* ====================================================================== exports */
function summary() {
  const o = overall();
  return {
    overall_fake_probability: o, face_swap_cnn: S.p, generative_artifact_index_heuristic: S.gen, seam_discontinuity_heuristic: S.seam,
    video_model: S.vp, audio_model: S.ap, biological_inconsistency_heuristic: S.bio, pulse_bpm_est: S.pulse.bpm, blinks_total: S.blinks.length,
    lip_sync_audio_clone: null, audio_video_desync: S.desync,
  };
}
async function sha256(s) {
  try { const b = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(s)); return [...new Uint8Array(b)].map(x => x.toString(16).padStart(2, '0')).join(''); } catch (e) { return 'unavailable (needs secure context)'; }
}
function buildLog() {
  return {
    generated_at: new Date().toISOString(), tool: 'SYNTHSHIELD v3.2', session_id: S.sid, source: S.mode, file_name: S.fileName,
    duration_s: S.mode === 'file' ? video.duration : S.mode === 'audio' ? audioEl.duration : S.mode === 'image' ? 0 : nowT(), server: serverInfo, summary: summary(),
    flags: S.flags.map(f => ({ t: f.t, label: f.label, kind: f.kind, p: f.p })), blink_times: S.blinks,
    samples: [...S.bins.entries()].sort((a, b) => a[0] - b[0]).map(([i, p]) => ({ t: +(i / 5).toFixed(2), p_fake_smoothed: +p.toFixed(4) })),
  };
}
$('#btnLogs').onclick = () => {
  if (!S.bins.size) { toast('No analysis data yet'); return; }
  download(`synthshield_logs_${Date.now()}.json`, new Blob([JSON.stringify(buildLog(), null, 2)], { type: 'application/json' }));
};

async function reportHTML() {
  const log = buildLog(), hash = await sha256(JSON.stringify(log)), s = log.summary, o = s.overall_fake_probability;
  const shot = S.running || S.last ? snapshot(480) : '';
  const row = (n, v, basis) => `<tr><td>${n}</td><td>${v == null ? 'N/A' : pct(v)}</td><td>${basis}</td></tr>`;
  const verdict = o == null ? 'No face analysed' : o >= 0.8 ? 'DEEPFAKE DETECTED — HIGH RISK' : o >= 0.5 ? 'POSSIBLE MANIPULATION — ELEVATED RISK' : 'NO MANIPULATION INDICATED — LOW RISK';
  return `<!doctype html><meta charset="utf-8"><title>Forensic Evidence Report</title>
<style>body{font:14px/1.5 system-ui,sans-serif;max-width:860px;margin:30px auto;padding:0 20px;color:#111}h1{margin:0}table{border-collapse:collapse;width:100%;margin:10px 0}td,th{border:1px solid #bbb;padding:6px 8px;text-align:left}th{background:#eee}img{max-width:100%;border:1px solid #bbb}.v{font-size:20px;font-weight:700;color:${o != null && o >= 0.5 ? '#c00' : '#070'}}.flag{display:inline-block;margin:6px;width:240px;vertical-align:top;font-size:12px}small{color:#555}</style>
<h1>SYNTHSHIELD — Forensic Evidence Report</h1><small>Generated ${log.generated_at} · Session ${log.session_id}</small>
<p><b>Source:</b> ${S.fileName} (${S.mode || 'n/a'}) · <b>Duration analysed:</b> ${fmt(log.duration_s)}<br><b>Metadata log SHA-256:</b> <code>${hash}</code></p>
<p class="v">${verdict}${o != null ? ' — ' + pct(o) + ' fake probability' : ''}</p>
${shot ? `<img src="${shot}" alt="">` : ''}
<h2>Sub-scores</h2><table><tr><th>Indicator</th><th>Score</th><th>Basis</th></tr>
${row('Face swap (image model)', s.face_swap_cnn, 'XceptionNet on face crop')}
${row('Video model', s.video_model, 'EfficientNet-B0, mean of last 8 frames')}
${row('Voice clone (audio model)', s.audio_model, 'LCNN-LFCC on 6 s windows')}
${row('FFT artifact index', s.generative_artifact_index_heuristic, 'Heuristic FFT index (uncalibrated)')}
${row('Seam discontinuity', s.seam_discontinuity_heuristic, 'Heuristic jaw-band gradient ratio')}
${row('Biological inconsistency', s.biological_inconsistency_heuristic, 'Heuristic blink + rPPG pulse')}
${row('Audio-video desync', s.audio_video_desync, 'Heuristic mouth motion vs. audio envelope')}</table>
<h2>Flags (${S.flags.length})</h2>${S.flags.map(f => `<div class="flag"><img src="${f.snap}" alt=""><br>${fmt(f.t)} — ${f.label}</div>`).join('') || '<p>None.</p>'}
<h2>Limitations</h2><p><small>This is an automated screening aid, not conclusive evidence. Face, video-frame and voice scores come from trained models (scaled so 0.5 = each model's decision threshold; the headline figure is their simple average); other indicators are uncalibrated heuristics. Webcam lighting, compression and head pose affect results. Findings should be verified by qualified forensic examiners.</small></p>`;
}
$('#btnExport').onclick = async () => {
  if (!S.bins.size) { toast('Run an analysis first'); return; }
  download(`synthshield_report_${Date.now()}.html`, new Blob([await reportHTML()], { type: 'text/html' }));
};
$('#btnReport').onclick = async () => {
  if (!S.bins.size) { toast('Run an analysis first'); return; }
  const url = URL.createObjectURL(new Blob([await reportHTML()], { type: 'text/html' }));
  const w = window.open(url, '_blank'); if (!w) toast('Pop-up blocked — use Export Report instead'); else toast('Report opened — use Print → Save as PDF');
};

/* annotate */
function annotate(src) {
  const img = new Image();
  img.onload = () => {
    const wrap = document.createElement('div'), c = document.createElement('canvas'); c.width = img.naturalWidth; c.height = img.naturalHeight;
    const ctx = c.getContext('2d'); ctx.drawImage(img, 0, 0); ctx.strokeStyle = '#ff3b3b'; ctx.lineWidth = Math.max(3, c.width / 200); ctx.lineCap = 'round';
    let drawing = false;
    const pos = e => { const r = c.getBoundingClientRect(); return [(e.clientX - r.left) * c.width / r.width, (e.clientY - r.top) * c.height / r.height]; };
    c.style.cursor = 'crosshair';
    c.onmousedown = e => { drawing = true; const [x, y] = pos(e); ctx.beginPath(); ctx.moveTo(x, y); };
    c.onmousemove = e => { if (!drawing) return; const [x, y] = pos(e); ctx.lineTo(x, y); ctx.stroke(); };
    window.addEventListener('mouseup', () => drawing = false, { once: true });
    const row = document.createElement('div'); row.className = 'row';
    const bc = document.createElement('button'); bc.className = 'btn'; bc.textContent = 'Reset'; bc.onclick = () => ctx.drawImage(img, 0, 0);
    const bs = document.createElement('button'); bs.className = 'btn primary'; bs.textContent = 'Save PNG'; bs.onclick = () => c.toBlob(b => download(`annotated_frame_${Date.now()}.png`, b));
    row.append(bc, bs); wrap.append(c, row); openModal('Annotate Frame — draw with the mouse', wrap);
  };
  img.src = src;
}
$('#btnAnnotate').onclick = () => {
  if (!S.running && !S.last) { toast('Start an analysis first'); return; }
  if (S.mode === 'audio') { toast('Frame annotation is only available for image and video'); return; }
  const vis = activeVisual(), c = document.createElement('canvas');
  c.width = vis.w || grab.width; c.height = vis.h || grab.height;
  c.getContext('2d').drawImage(vis.el, 0, 0, c.width, c.height); annotate(c.toDataURL('image/png'));
};

/* scan URL */
function openUrlModal() {
  const wrap = document.createElement('div');
  wrap.className = 'url-form';
  wrap.innerHTML = `<div class="dim">Paste a direct image, audio, or video URL (<code>http://</code> or <code>https://</code>). Flask fetches it locally into the analyzer.</div>
    <input id="urlInput" class="url-input" type="url" placeholder="https://example.com/sample.mp4">
    <div id="urlStatus" class="url-status"></div>
    <div class="row"><button class="btn primary" id="urlGo" type="button">Fetch &amp; Analyze</button><button class="btn" id="urlCancel" type="button">Cancel</button></div>`;
  openModal('Scan Media URL', wrap);
  const inp = $('#urlInput', wrap), st = $('#urlStatus', wrap), go = $('#urlGo', wrap);
  $('#urlCancel', wrap).onclick = closeModal;
  const submit = async () => {
    const url = (inp.value || '').trim();
    if (!url) { st.textContent = 'Please enter a valid http(s) URL.'; return; }
    go.disabled = true;
    st.textContent = 'Downloading remote media…';
    try {
      const r = await fetch('/api/fetch_url', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ url }),
      });
      if (!r.ok) {
        const j = await r.json().catch(() => ({}));
        throw new Error(j.error || `HTTP ${r.status}`);
      }
      const blob = await r.blob();
      const fname = r.headers.get('X-Synthshield-Filename') || 'remote_media';
      const file = new File([blob], fname, { type: blob.type || 'application/octet-stream' });
      closeModal();
      enqueueFiles([file]);
      toast('Loaded remote media: ' + fname);
    } catch (e) {
      st.textContent = 'Error: ' + (e.message || e);
      go.disabled = false;
    }
  };
  go.onclick = submit;
  inp.addEventListener('keydown', e => { if (e.key === 'Enter') submit(); });
  setTimeout(() => inp.focus(), 40);
}

/* C2PA */
$('#btnC2PA').onclick = async () => {
  if (!S.fileObj) { openModal('C2PA Provenance', '<pre>No media file loaded.\n\nLive camera streams carry no provenance manifest. Load or drop an image, audio, or video file, then run this check.</pre>'); return; }
  openModal('C2PA Provenance', '<pre>Verifying manifest &amp; signatures…</pre>');
  const fd = new FormData(); fd.append('file', S.fileObj);
  try {
    const j = await (await fetch('/api/c2pa', { method: 'POST', body: fd })).json();
    const c = j.c2pa || {};
    const lines = [
      `${esc(j.filename)}`,
      `${(j.bytes / 1048576).toFixed(2)} MB scanned`,
      '',
      `Manifest / Markers: ${j.manifest_found ? 'FOUND' : 'NOT FOUND'}${j.markers && j.markers.length ? ' (' + esc(j.markers.join(', ')) + ')' : ''}`,
    ];
    if (c.has_manifest) {
      const sig = c.signer || {};
      lines.push(`Validation State : ${esc(c.validation_state || 'Unknown')}`);
      if (c.title) lines.push(`Asset Title      : ${esc(c.title)}`);
      if (c.generator) lines.push(`Claim Generator  : ${esc(c.generator)}`);
      if (sig.issuer || sig.common_name) lines.push(`Signer / Issuer  : ${esc([sig.common_name, sig.issuer].filter(Boolean).join(' · '))}`);
      if (sig.time) lines.push(`Signed At        : ${esc(sig.time)}`);
      lines.push(`Manifest Storage : ${c.embedded ? 'Embedded' : ('Remote: ' + esc(c.remote_url || 'yes'))}`);
      if (c.assertions && c.assertions.length) lines.push(`Assertions       : ${esc(c.assertions.join(', '))}`);
    }
    lines.push('', esc(j.note || ''));
    $('#mBody').innerHTML = `<pre>${lines.join('\n')}</pre>`;
  } catch (e) { $('#mBody').innerHTML = '<pre>Scan failed: ' + esc(e.message) + '</pre>'; }
};

/* zoom inspector crops */
$$('.insp img').forEach(im => im.onclick = () => { if (im.src) openModal('Artifact Inspector', `<img src="${im.src}" style="width:100%;image-rendering:auto" alt="">`); });

/* ====================================================================== detection database */
function detectionPayload() {
  const o = overall();
  const dur = S.mode === 'file' ? (isFinite(video.duration) ? video.duration : nowT())
    : S.mode === 'audio' ? (isFinite(audioEl.duration) ? audioEl.duration : 0)
    : S.mode === 'image' ? 0 : nowT();
  return {
    session_id: S.sid,
    media_type: mediaType(),
    file_name: S.fileName || '—',
    overall_score: o,
    face_score: S.p,
    video_score: S.vp,
    audio_score: S.ap,
    bio_score: S.bio,
    seam_score: S.seam,
    fft_index: S.gen,
    duration_s: dur,
    flags_count: S.flags.length,
    details: {
      flags: S.flags.map(f => ({ t: f.t, label: f.label, kind: f.kind, p: f.p })),
      pulse_bpm: S.pulse.bpm,
      blinks_total: S.blinks.length,
      audio_video_desync: S.desync,
    },
  };
}

async function saveDetection(keepalive = false) {
  if (!S.sid || !S.mode) return;
  try {
    const r = await fetch('/api/detections', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(detectionPayload()),
      keepalive,
    });
    if (!keepalive) {
      const j = await r.json().catch(() => ({}));
      if (!r.ok || !j.ok) {
        toast('Database save error: ' + (j.detail || j.error || r.status));
        return;
      }
      loadDetections();
      const wp = $('#worldPanel');
      if (wp) {
        wp.classList.remove('db-ping');
        void wp.offsetWidth;
        wp.classList.add('db-ping');
      }
    }
  } catch (e) { console.warn('db save failed', e); }
}

function fmtDbTime(iso) {
  if (!iso) return '—';
  const d = new Date(iso);
  return isNaN(d) ? iso : d.toLocaleString([], { month: 'short', day: '2-digit', hour: '2-digit', minute: '2-digit', second: '2-digit' });
}

async function loadDetections() {
  const filter = $('#dbFilter') ? $('#dbFilter').value : '';
  const qs = filter ? `?media_type=${encodeURIComponent(filter)}&limit=100` : '?limit=100';
  const body = $('#dbBody');
  try {
    const r = await fetch('/api/detections' + qs);
    const j = await r.json();
    if (!r.ok || !j.ok) {
      body.innerHTML = `<tr><td colspan="8" class="dim">Database error: ${esc(j.detail || j.error || r.status)}</td></tr>`;
      return;
    }
    $('#dbCount').textContent = `(${j.total} stored)`;
    if (!j.items.length) {
      body.innerHTML = '<tr><td colspan="8" class="dim">No stored detections yet.</td></tr>';
      return;
    }
    const fnum = v => v == null ? '—' : pct(v);
    body.innerHTML = j.items.map(it => `<tr>
      <td>${esc(fmtDbTime(it.updated_at))}</td>
      <td>${esc(it.media_type)}</td>
      <td class="fname" title="${esc(it.file_name)}">${esc(it.file_name)}</td>
      <td><span class="db-verdict ${esc(it.verdict)}">${esc(it.verdict)}</span></td>
      <td><b>${esc(fnum(it.overall_score))}</b></td>
      <td>${esc(fnum(it.face_score))} / ${esc(fnum(it.video_score))} / ${esc(fnum(it.audio_score))}</td>
      <td>${it.flags_count || 0}</td>
      <td><button class="db-del" data-del="${it.id}" title="Delete record">&#10005;</button></td>
    </tr>`).join('');
  } catch (e) { console.warn('db load failed', e); }
}

$('#dbBody').addEventListener('click', async ev => {
  const btn = ev.target.closest('[data-del]');
  if (!btn) return;
  const id = btn.dataset.del;
  await fetch('/api/detections/' + encodeURIComponent(id), { method: 'DELETE' });
  loadDetections();
});
$('#dbFilter').onchange = () => loadDetections();
$('#btnDbRefresh').onclick = () => loadDetections();
$('#btnDbCsv').onclick = () => { window.location.href = '/api/detections/export'; };
$('#btnDbClear').onclick = async () => {
  if (!confirm('Clear all stored detections from the database?')) return;
  await fetch('/api/detections', { method: 'DELETE' });
  loadDetections();
  toast('Detection database cleared');
};

/* ====================================================================== world sensor map */
let selectedNode = null;
const mapNodes = $('#mapNodes');
if (mapNodes) {
  mapNodes.addEventListener('mouseover', ev => {
    const n = ev.target.closest('.mnode');
    if (n) $('#nodeReadout').textContent = n.dataset.node;
  });
  mapNodes.addEventListener('mouseleave', () => {
    if (selectedNode) $('#nodeReadout').textContent = selectedNode.dataset.node;
  });
  mapNodes.addEventListener('click', ev => {
    const n = ev.target.closest('.mnode');
    if (!n) return;
    $$('.mnode.active').forEach(x => x.classList.remove('active'));
    if (selectedNode === n) { selectedNode = null; return; }
    selectedNode = n; n.classList.add('active');
    $('#nodeReadout').textContent = n.dataset.node;
  });
}

/* ====================================================================== liquid glass + theme */
let glassVal = 55;
const isDark = () => document.documentElement.getAttribute('data-theme') === 'obsidian';
const canvasTextCol = (muted = true) => isDark() ? (muted ? '#8eb0b5' : '#e6f4f6') : (muted ? '#617173' : '#1e2d30');
function glassCanvasBg(mul = 1) {
  const t = glassVal / 100;
  const a = clamp((0.55 - t * 0.25) * mul, 0.15, 0.92);
  return isDark() ? `rgba(14,28,34,${a.toFixed(2)})` : `rgba(252,248,240,${a.toFixed(2)})`;
}
function applyTheme(theme, save = true) {
  const dark = theme === 'obsidian';
  document.documentElement.setAttribute('data-theme', dark ? 'obsidian' : 'cream');
  const btn = $('#btnTheme');
  if (btn) btn.textContent = dark ? 'Cream' : 'Obsidian';
  if (save) { try { localStorage.setItem('synthshield.theme', dark ? 'obsidian' : 'cream'); } catch (e) {} }
  S.liveSpec = false;
  drawTimeline(); drawBio();
}
function applyGlass(v, save = true) {
  glassVal = clamp(Math.round(Number(v) || 0), 0, 100);
  const t = glassVal / 100, root = document.documentElement.style;
  root.setProperty('--glass-blur', (4 + t * 24).toFixed(1) + 'px');
  root.setProperty('--glass-sat', (110 + t * 85).toFixed(0) + '%');
  root.setProperty('--glass-alpha', (0.86 - t * 0.42).toFixed(2));
  root.setProperty('--glass-alpha-soft', (0.72 - t * 0.36).toFixed(2));
  root.setProperty('--glass-shine', (0.30 + t * 0.65).toFixed(2));
  root.setProperty('--glass-border', (0.30 + t * 0.55).toFixed(2));
  root.setProperty('--glass-shadow', (0.05 + t * 0.11).toFixed(2));
  const sl = $('#glassSlider'), lb = $('#glassPct');
  if (sl) sl.value = String(glassVal);
  if (lb) lb.textContent = glassVal + '%';
  if (save) { try { localStorage.setItem('synthshield.glass', String(glassVal)); } catch (e) {} }
  drawTimeline(); drawBio();
}
(() => {
  let init = 55, initTheme = 'cream';
  try {
    const saved = localStorage.getItem('synthshield.glass');
    if (saved != null && saved !== '' && Number.isFinite(Number(saved))) init = Number(saved);
    const savedTheme = localStorage.getItem('synthshield.theme');
    if (savedTheme === 'obsidian' || savedTheme === 'cream') initTheme = savedTheme;
  } catch (e) {}
  const sl = $('#glassSlider');
  if (sl) sl.addEventListener('input', e => applyGlass(e.target.value, true));
  const tb = $('#btnTheme');
  if (tb) tb.addEventListener('click', () => applyTheme(isDark() ? 'cream' : 'obsidian', true));
  applyTheme(initTheme, false);
  applyGlass(init, false);
})();

/* ====================================================================== render loop + init */
let lastTL = 0;
function render(ts) {
  drawOverlay(); audioTick();
  liveAudioTick();
  if (ts - lastTL > 90) { drawTimeline(); drawBio(); lastTL = ts; }
  if (ts - lastUI > 200) { ppgTick(); desyncTick(); updateUI(); lastUI = ts; }
  requestAnimationFrame(render);
}
requestAnimationFrame(render);

fetch('/api/status').then(r => r.json()).then(j => {
  serverInfo = j;
  const msgs = [];
  const bad = Object.entries(j.models).filter(([, m]) => !m.loaded);
  if (bad.length) msgs.push(...bad.map(([k, m]) => `${k.toUpperCase()} MODEL NOT LOADED — ${m.error}`));
  if (j.db_error) msgs.push(`DATABASE ERROR — ${j.db_error}`);
  if (msgs.length) showBanner(msgs.join('\n\n'));
  if (j.db_path && $('#dbCount')) $('#dbCount').title = 'SQLite DB: ' + j.db_path;
}).catch(() => showBanner('Cannot reach the Flask backend.'));
loadDetections();
window.addEventListener('beforeunload', () => {
  if (S.mode && !S.dbSavedFinal && (S.bins.size || S.audioSegs.length || S.vp != null || S.p != null)) saveDetection(true);
  stopAll();
});
syncChips();
})();
