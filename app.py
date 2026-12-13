"""
SYNTHSHIELD // Deepfake Detector & Forensics  (Flask backend, 3 models)

Run:  python app.py   ->  http://127.0.0.1:5000

Models (put the checkpoints here, or override with env vars):
  image : models/image/best_xception.pth                      IMAGE_MODEL_PATH   XceptionNet (timm legacy_xception, 1 logit = REAL, 299px)
  video : models/video/efficientnet_b0_improved_best.pth      VIDEO_MODEL_PATH   EfficientNet-B0 (2 logits: 0=fake 1=real, 224px, real-threshold 0.30)
          models/video/efficientnet_b0_calibration.json       VIDEO_CALIB_PATH   optional {"threshold": x}
  audio : models/audio/best_lcnn_lfcc.pth                     AUDIO_MODEL_PATH   LCNN_LFCC (2 logits: 0=real 1=fake, 16 kHz, 6 s)
Each model is optional: a missing one just shows N/A in the UI.
"""
import base64
import io
import ipaddress
import json
import mimetypes
import os
import re
import socket
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from flask import Flask, Response, jsonify, render_template, request

import db

BASE = os.path.dirname(os.path.abspath(__file__))


def env_path(name, *default):
    return os.environ.get(name, os.path.join(BASE, *default))


IMAGE_PATH = env_path("IMAGE_MODEL_PATH", "models", "image", "best_xception.pth")
VIDEO_PATH = env_path("VIDEO_MODEL_PATH", "models", "video", "efficientnet_b0_improved_best.pth")
VIDEO_CALIB = env_path("VIDEO_CALIB_PATH", "models", "video", "efficientnet_b0_calibration.json")
AUDIO_PATH = env_path("AUDIO_MODEL_PATH", "models", "audio", "best_lcnn_lfcc.pth")

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 1024 * 1024 * 1024
app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 0
app.config["TEMPLATES_AUTO_RELOAD"] = True
lock = threading.Lock()

MODELS = {
    "image": dict(name="XceptionNet", path=IMAGE_PATH, model=None, error=None, thr=float(os.environ.get("IMAGE_THRESHOLD", 0.50))),
    "video": dict(name="EfficientNet-B0", path=VIDEO_PATH, model=None, error=None, thr=float(os.environ.get("VIDEO_THRESHOLD", 0.30))),
    "audio": dict(name="LCNN-LFCC", path=AUDIO_PATH, model=None, error=None, thr=float(os.environ.get("AUDIO_THRESHOLD", 0.50))),
}
CAM_LAYER = None

FACE = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
EYE = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye.xml")
SESS = {}


# --------------------------------------------------------------------------- loading
def _open_checkpoint(path):
    if not os.path.isdir(path):
        return path
    import zipfile
    buf = io.BytesIO()
    prefix = os.path.basename(os.path.normpath(path))
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as zf:
        for dp, _, fs in os.walk(path):
            for fn in fs:
                fp = os.path.join(dp, fn)
                zf.write(fp, prefix + "/" + os.path.relpath(fp, path).replace(os.sep, "/"))
    buf.seek(0)
    return buf


def load_state(path):
    src = _open_checkpoint(path)
    try:
        ck = torch.load(src, map_location=device, weights_only=True)
    except Exception:  # checkpoints with extra python objects (optimizer, numpy scalars...)
        if isinstance(src, io.BytesIO):
            src.seek(0)
        ck = torch.load(src, map_location=device, weights_only=False)
    sd = ck
    if isinstance(ck, dict):
        for k in ("model_state_dict", "state_dict", "model"):
            if isinstance(ck.get(k), dict):
                sd = ck[k]
                break
    sd = {k.replace("module.", "", 1): v for k, v in sd.items()}
    return ck, sd


def fit(model, sd, label):
    try:
        model.load_state_dict(sd)
    except RuntimeError as e:
        keys = ", ".join(f"{k}{tuple(v.shape)}" for k, v in list(sd.items())[:5])
        raise RuntimeError(f"{label}: checkpoint does not match the architecture. "
                           f"Run inspect_checkpoints.py to see what the file contains.\nFirst keys: {keys}\n{str(e)[:300]}")
    return model.to(device).eval()


def _load_one(key, m, path):
    global CAM_LAYER
    if not os.path.exists(path):
        raise FileNotFoundError(f"Checkpoint not found: {os.path.relpath(path, BASE)}")
    ck, sd = load_state(path)
    if key == "image":
        import timm
        model = fit(timm.create_model("legacy_xception.tf_in1k", pretrained=False, num_classes=1), sd, "image")
        for mod in model.modules():
            if isinstance(mod, (nn.ReLU, nn.LeakyReLU, nn.ELU)):
                mod.inplace = False
        convs = [x for x in model.modules() if isinstance(x, nn.Conv2d)]
        CAM_LAYER = convs[-1] if convs else None
        return model
    if key == "video":
        import timm
        model = fit(timm.create_model("efficientnet_b0", pretrained=False, num_classes=2), sd, "video")
        if os.path.exists(VIDEO_CALIB):
            with open(VIDEO_CALIB, "r", encoding="utf-8") as f:
                m["thr"] = float(json.load(f).get("threshold", m["thr"]))
        return model
    from audio_model import LCNN_LFCC
    import audio_features  # noqa: F401  (fail early if librosa / scipy missing)
    model = fit(LCNN_LFCC(), sd, "audio")
    if isinstance(ck, dict) and "best_threshold" in ck:
        m["thr"] = float(ck["best_threshold"])
    return model


def load_all():
    for key, m in MODELS.items():
        unpacked = os.path.splitext(m["path"])[0]
        try:
            try:
                model = _load_one(key, m, m["path"])
            except Exception:
                if os.path.isdir(unpacked) and unpacked != m["path"]:
                    model = _load_one(key, m, unpacked)
                    m["path"] = unpacked
                else:
                    raise
            m["model"], m["error"] = model, None
            print(f"[synthshield] {key} model loaded ({m['name']}, thr={m['thr']:.2f}) on {device}")
        except Exception as e:
            m["model"], m["error"] = None, str(e)
            print(f"[synthshield] {key} model NOT loaded:", str(e)[:300])


def cal(real_p, real_thr):
    """Map a REAL probability to a 0..1 'fake score' whose 0.5 point is the model's decision threshold."""
    if real_p >= real_thr:
        return 0.5 * (1 - real_p) / max(1 - real_thr, 1e-6)
    return 0.5 + 0.5 * (real_thr - real_p) / max(real_thr, 1e-6)


def prep(bgr, size):
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    im = Image.fromarray(rgb).resize((size, size), Image.BILINEAR)
    a = (np.asarray(im, dtype=np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(a.transpose(2, 0, 1).copy()).unsqueeze(0).to(device)


def run_image(face_bgr):
    """XceptionNet: sigmoid output = P(real). Returns (real_p, grad-cam of the FAKE direction)."""
    model = MODELS["image"]["model"]
    x = prep(face_bgr, 299).requires_grad_(True)
    store = {}

    def fwd(_m, _i, out):
        store["a"] = out
        out.register_hook(lambda g: store.__setitem__("g", g))

    handle = CAM_LAYER.register_forward_hook(fwd) if CAM_LAYER is not None else None
    cam = None
    try:
        with torch.enable_grad():
            logit = model(x).reshape(-1)[0]
            real_p = float(torch.sigmoid(logit).item())
            if handle is not None:
                model.zero_grad(set_to_none=True)
                (-logit).backward()
                if "a" in store and "g" in store:
                    a, g = store["a"][0].detach(), store["g"][0]
                    c = torch.relu((g.mean(dim=(1, 2), keepdim=True) * a).sum(0)).cpu().numpy()
                    c = c - c.min()
                    cam = c / (c.max() + 1e-8) if c.max() > 0 else c
    finally:
        if handle is not None:
            handle.remove()
    return real_p, cam


def run_video(frame_bgr):
    """EfficientNet-B0 on the whole frame: softmax index 1 = P(real)."""
    model = MODELS["video"]["model"]
    with torch.inference_mode():
        return float(torch.softmax(model(prep(frame_bgr, 224)).float(), 1)[0, 1].item())


# --------------------------------------------------------------------------- helpers
def b64(ext, img, params=None):
    ok, buf = cv2.imencode(ext, img, params or [])
    mime = "image/png" if ext == ".png" else "image/jpeg"
    return f"data:{mime};base64," + base64.b64encode(buf.tobytes()).decode()


def rgba_map(m, cmap, size=64):
    m = np.clip(cv2.resize(m.astype(np.float32), (size, size), interpolation=cv2.INTER_CUBIC), 0, 1)
    bgr = cv2.applyColorMap((m * 255).astype(np.uint8), cmap)
    alpha = (np.clip((m - 0.25) / 0.75, 0, 1) * 0.85 * 255).astype(np.uint8)
    return b64(".png", np.dstack([bgr, alpha]))


def norm99(a):
    return np.clip(a / (np.percentile(a, 99) + 1e-6), 0, 1)


def crop_jpg(frame, x0, y0, x1, y1, out_w=160):
    H, W = frame.shape[:2]
    x0, y0, x1, y1 = max(0, int(x0)), max(0, int(y0)), min(W, int(x1)), min(H, int(y1))
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None
    c = frame[y0:y1, x0:x1]
    h = max(1, int(out_w * c.shape[0] / c.shape[1]))
    return b64(".jpg", cv2.resize(c, (out_w, h), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 80])


def region_score(cam96, r0, r1, c0, c1):
    n = 96
    return float(cam96[int(r0 * n):int(r1 * n), int(c0 * n):int(c1 * n)].mean())


# --------------------------------------------------------------------------- routes
@app.get("/")
def index():
    return render_template("landing.html")


@app.get("/detect")
def detect():
    return render_template("index.html")


@app.get("/api/status")
def status():
    return jsonify(
        device=str(device),
        gradcam=CAM_LAYER is not None and MODELS["image"]["model"] is not None,
        db_path=db.DB_PATH,
        db_error=db.DB_ERROR,
        models={k: dict(loaded=m["model"] is not None, error=m["error"], name=m["name"], threshold=m["thr"],
                        path=os.path.relpath(m["path"], BASE)) for k, m in MODELS.items()},
    )


@app.post("/api/analyze")
def analyze():
    have_img, have_vid = MODELS["image"]["model"] is not None, MODELS["video"]["model"] is not None
    if not (have_img or have_vid):
        return jsonify(ok=False, error="No image/video model loaded",
                       detail="; ".join(f"{k}: {MODELS[k]['error']}" for k in ("image", "video"))), 503
    f = request.files.get("frame")
    if f is None:
        return jsonify(ok=False, error="no frame"), 400
    sid_raw = request.form.get("sid")
    sid = (sid_raw or f"api-{uuid.uuid4().hex[:12]}")[:64]
    source = (request.form.get("source") or ("image" if request.form.get("skip_video") == "1" else "video"))[:32]
    fname = (request.form.get("filename") or f.filename or "frame.jpg")[:260]
    frame = cv2.imdecode(np.frombuffer(f.read(), np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        return jsonify(ok=False, error="bad image"), 400

    t0 = time.time()
    H, W = frame.shape[:2]

    video = None
    if have_vid and request.form.get("skip_video") != "1":  # video model sees the whole frame, like in the notebook
        with lock:
            vr = run_video(frame)
        video = {"real": vr, "score": cal(vr, MODELS["video"]["thr"])}

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = FACE.detectMultiScale(gray, 1.15, 6, minSize=(int(W * 0.12), int(W * 0.12)))
    fallback = False
    if len(faces) == 0:
        if request.form.get("full_fallback") == "1":
            fallback = True
            x, y, w, h = 0, 0, W, H
            x0, y0, x1, y1 = 0, 0, W, H
        else:
            if video is not None:
                _record_db(session_id=sid, media_type=source, file_name=fname, video_score=video["score"])
            return jsonify(ok=True, face=None, video=video, ms=round((time.time() - t0) * 1000))
    else:
        x, y, w, h = [int(v) for v in max(faces, key=lambda b: b[2] * b[3])]
        pad = int(0.2 * w)
        x0, y0, x1, y1 = max(0, x - pad), max(0, y - pad), min(W, x + w + pad), min(H, y + h + pad)
    crop = frame[y0:y1, x0:x1]

    p_fake, real_p, cam = None, None, None
    if have_img:
        with lock:
            real_p, cam = run_image(crop)
        p_fake = cal(real_p, MODELS["image"]["thr"])

    g96 = cv2.cvtColor(cv2.resize(crop, (96, 96), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32)
    lap = np.abs(cv2.Laplacian(g96, cv2.CV_32F, ksize=3))
    disc = norm99(cv2.GaussianBlur(lap, (0, 0), 1.2))

    res = g96 - cv2.GaussianBlur(g96, (0, 0), 1.5)
    prev = SESS.get(sid)
    noise = np.abs(res - prev) if prev is not None else np.abs(res)
    if len(SESS) > 32:
        SESS.pop(next(iter(SESS)))
    SESS[sid] = res
    noise = norm99(cv2.GaussianBlur(noise, (0, 0), 1.0))

    jaw = lap[int(0.8 * 96):, :].mean()
    core = lap[int(0.3 * 96):int(0.7 * 96), int(0.25 * 96):int(0.75 * 96)].mean()
    seam = float(np.clip((jaw / (core + 1e-6) - 0.9) / 1.1, 0, 1))

    g128 = cv2.resize(g96, (128, 128), interpolation=cv2.INTER_CUBIC)
    win = np.outer(np.hanning(128), np.hanning(128)).astype(np.float32)
    mag = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2((g128 - g128.mean()) * win))))
    yy, xx = np.mgrid[:128, :128]
    r = np.hypot(yy - 64, xx - 64) / 64.0
    ratio = float(mag[(r > 0.5) & (r < 1.0)].mean() / (mag[(r > 0.05) & (r <= 0.5)].mean() + 1e-6))
    gen_index = float(np.clip((ratio - 0.45) / 0.35, 0, 1))
    mn, mx = mag.min(), mag.max()
    spec_u8 = ((mag - mn) / (mx - mn + 1e-6) * 255).astype(np.uint8)
    fft_img = b64(".jpg", cv2.resize(cv2.applyColorMap(spec_u8, cv2.COLORMAP_INFERNO), (160, 160)),
                  [cv2.IMWRITE_JPEG_QUALITY, 80])

    maps = {"cam": None}
    regions = {"eyes": 0.0, "mouth": 0.0, "jaw": 0.0}
    if cam is not None:
        cam96 = cv2.GaussianBlur(cv2.resize(cam.astype(np.float32), (96, 96), interpolation=cv2.INTER_CUBIC), (0, 0), 2)
        cam96 = np.clip(cam96 / (cam96.max() + 1e-6), 0, 1)
        maps["cam"] = rgba_map(cam96, cv2.COLORMAP_JET)
        regions = {
            "eyes": region_score(cam96, 0.27, 0.50, 0.15, 0.85),
            "mouth": region_score(cam96, 0.65, 0.85, 0.30, 0.70),
            "jaw": region_score(cam96, 0.82, 1.00, 0.0, 1.0),
        }
    maps["disc"] = rgba_map(disc, cv2.COLORMAP_COOL)
    maps["noise"] = rgba_map(noise, cv2.COLORMAP_VIRIDIS)

    ey0 = y + int(0.15 * h)
    roi = gray[ey0:y + int(0.55 * h), x:x + w]
    eyes = []
    if roi.size:
        for (ex, ey, ew, eh) in EYE.detectMultiScale(roi, 1.1, 5, minSize=(max(8, int(w * 0.1)),) * 2)[:2]:
            eyes.append([(x + ex) / W, (ey0 + ey) / H, ew / W, eh / H])

    crops = {
        "eyes": crop_jpg(frame, x, y + 0.15 * h, x + w, y + 0.5 * h),
        "mouth": crop_jpg(frame, x + 0.2 * w, y + 0.6 * h, x + 0.8 * w, y + 0.92 * h),
        "neck": crop_jpg(frame, x - 0.05 * w, y + 0.8 * h, x + 1.05 * w, y + 1.25 * h),
    }

    _record_db(
        session_id=sid,
        media_type=source,
        file_name=fname,
        face_score=p_fake,
        video_score=video["score"] if video else None,
        seam_score=seam,
        fft_index=gen_index,
    )

    return jsonify(
        ok=True,
        face={"x": x0 / W, "y": y0 / H, "w": (x1 - x0) / W, "h": (y1 - y0) / H, "fallback": fallback},
        p_fake=p_fake, p_real_raw=real_p, video=video,
        regions=regions, maps=maps,
        fft={"img": fft_img, "ratio": ratio, "index": gen_index},
        seam=seam, eyes=eyes, crops=crops,
        ms=round((time.time() - t0) * 1000),
    )


@app.post("/api/audio")
def audio():
    m = MODELS["audio"]
    if m["model"] is None:
        return jsonify(ok=False, error="Audio model not loaded", detail=m["error"]), 503
    f = request.files.get("audio")
    if f is None:
        return jsonify(ok=False, error="no audio"), 400
    sid = (request.form.get("sid") or f"api-{uuid.uuid4().hex[:12]}")[:64]
    source = (request.form.get("source") or "audio")[:32]
    fname = (request.form.get("filename") or f.filename or "audio.wav")[:260]
    try:
        import soundfile as sf
        import librosa
        from audio_features import extract_lfcc_array, SR
        data, sr = sf.read(io.BytesIO(f.read()), dtype="float32", always_2d=False)
        if data.ndim > 1:
            data = data.mean(axis=1)
        if sr != SR:
            data = librosa.resample(data, orig_sr=sr, target_sr=SR)
        feats = extract_lfcc_array(data)
        x = torch.from_numpy(feats).unsqueeze(0).unsqueeze(0).to(device)
        with lock, torch.inference_mode():
            probs = torch.softmax(m["model"](x).float(), 1)[0]
    except Exception as e:
        return jsonify(ok=False, error="audio analysis failed", detail=str(e)[:300]), 500
    fake_p = float(probs[1].item())
    score = cal(1 - fake_p, 1 - m["thr"])
    _record_db(session_id=sid, media_type=source, file_name=fname, audio_score=score)
    return jsonify(ok=True, fake=fake_p, real=float(probs[0].item()),
                   score=score, threshold=m["thr"])


MAX_FETCH_BYTES = 150 * 1024 * 1024
MEDIA_EXTS = (
    ".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tiff", ".tif",
    ".wav", ".mp3", ".ogg", ".flac", ".m4a", ".aac", ".opus", ".wma",
    ".mp4", ".webm", ".mov", ".mkv", ".avi", ".m4v",
)


def _validate_public_url(raw_url):
    parsed = urllib.parse.urlsplit((raw_url or "").strip())
    if parsed.scheme.lower() not in ("http", "https") or not parsed.hostname:
        raise ValueError("URL must start with http:// or https://")
    host = parsed.hostname
    try:
        infos = socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)
    except socket.gaierror as e:
        raise ValueError(f"Could not resolve host '{host}': {e}") from e
    if not infos:
        raise ValueError(f"No IP address resolved for '{host}'")
    for info in infos:
        ip_str = info[4][0].split("%")[0]
        ip = ipaddress.ip_address(ip_str)
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_multicast or ip.is_reserved or ip.is_unspecified:
            raise ValueError("Private, loopback, or reserved network addresses are blocked")
    return parsed.geturl()


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        _validate_public_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _extract_c2pa_details(raw_bytes, mime_hint=None):
    """Run cryptographic C2PA manifest verification using c2pa-python if installed."""
    try:
        import c2pa as c2pa_lib
    except ImportError:
        return {"available": False, "error": "c2pa-python not installed"}

    reader = None
    try:
        if mime_hint:
            try:
                reader = c2pa_lib.Reader.try_create(mime_hint, io.BytesIO(raw_bytes))
            except Exception:
                reader = None
        if reader is None:
            reader = c2pa_lib.Reader.try_create(io.BytesIO(raw_bytes))
        if reader is None:
            return {"available": True, "sdk_version": getattr(c2pa_lib, "__version__", ""), "has_manifest": False}

        with reader:
            active = reader.get_active_manifest() or {}
            v_state = reader.get_validation_state()
            v_results = reader.get_validation_results()
            embedded = reader.is_embedded()
            remote_url = reader.get_remote_url()

        sig = active.get("signature_info") or {}
        gen_info = active.get("claim_generator_info") or []
        gen_name = None
        if isinstance(gen_info, list) and gen_info:
            g0 = gen_info[0] or {}
            gen_name = g0.get("name") or g0.get("product")
        gen_name = gen_name or active.get("claim_generator")

        actions = []
        for a in active.get("assertions") or []:
            lbl = a.get("label") or ""
            data = a.get("data") or {}
            if lbl.startswith("c2pa.actions") and isinstance(data, dict):
                for act in data.get("actions") or []:
                    if isinstance(act, dict) and act.get("action"):
                        item = act["action"]
                        if act.get("digitalSourceType"):
                            item += f" ({str(act['digitalSourceType']).rsplit('/', 1)[-1]})"
                        actions.append(item)
            elif lbl:
                actions.append(lbl)

        return {
            "available": True,
            "sdk_version": getattr(c2pa_lib, "__version__", ""),
            "has_manifest": True,
            "validation_state": v_state,
            "validation_results": v_results,
            "title": active.get("title"),
            "generator": gen_name,
            "signer": {
                "issuer": sig.get("issuer"),
                "common_name": sig.get("common_name"),
                "time": sig.get("time"),
                "alg": sig.get("alg"),
            },
            "assertions": actions[:12],
            "embedded": embedded,
            "remote_url": remote_url,
        }
    except Exception as e:
        return {"available": True, "sdk_version": getattr(c2pa_lib, "__version__", ""), "error": str(e)[:300]}


@app.post("/api/fetch_url")
def fetch_url():
    """Fetch a direct public image/audio/video URL safely for local analysis."""
    payload = request.get_json(silent=True) or {}
    raw_url = payload.get("url") or request.form.get("url") or ""
    try:
        safe_url = _validate_public_url(raw_url)
    except ValueError as e:
        return jsonify(ok=False, error=str(e)), 400

    opener = urllib.request.build_opener(_SafeRedirectHandler)
    req = urllib.request.Request(safe_url, headers={"User-Agent": "SynthShield/3.2"})
    try:
        with opener.open(req, timeout=25) as resp:
            ctype = (resp.headers.get("Content-Type") or "").split(";")[0].strip().lower()
            clen = resp.headers.get("Content-Length")
            if clen and clen.isdigit() and int(clen) > MAX_FETCH_BYTES:
                return jsonify(ok=False, error=f"Remote file exceeds {MAX_FETCH_BYTES // (1024 * 1024)} MB limit"), 413

            chunks = []
            total = 0
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                total += len(chunk)
                if total > MAX_FETCH_BYTES:
                    return jsonify(ok=False, error=f"Remote file exceeds {MAX_FETCH_BYTES // (1024 * 1024)} MB limit"), 413
                chunks.append(chunk)
            final_url = resp.geturl()
    except urllib.error.HTTPError as e:
        return jsonify(ok=False, error=f"Remote server returned HTTP {e.code}"), 502
    except Exception as e:
        return jsonify(ok=False, error=f"Failed to fetch URL: {str(e)[:200]}"), 502

    path_name = os.path.basename(urllib.parse.urlsplit(final_url).path) or "remote_media"
    path_name = re.sub(r"[^A-Za-z0-9._-]", "_", path_name)[:120] or "remote_media"
    ext = os.path.splitext(path_name)[1].lower()
    is_media_ct = ctype.startswith(("image/", "audio/", "video/"))
    if not is_media_ct and not (ctype in ("", "application/octet-stream", "binary/octet-stream") and ext in MEDIA_EXTS):
        return jsonify(ok=False, error=f"URL returned '{ctype or 'unknown'}' instead of a direct image, audio, or video file"), 415

    if ext not in MEDIA_EXTS and is_media_ct:
        guessed = mimetypes.guess_extension(ctype) or ""
        if guessed:
            path_name += guessed

    return Response(
        b"".join(chunks),
        mimetype=ctype or "application/octet-stream",
        headers={"X-Synthshield-Filename": path_name},
    )


@app.post("/api/c2pa")
def c2pa():
    """Inspect C2PA / JUMBF markers and perform cryptographic signature verification via c2pa-python."""
    f = request.files.get("file")
    if f is None:
        return jsonify(ok=False, error="no file"), 400
    raw = f.read()
    size = len(raw)
    markers = {mk: (mk in raw) for mk in (b"c2pa", b"jumb", b"contentauth", b"c2pa.claim")}
    found = markers[b"c2pa"] or markers[b"jumb"]

    crypto = _extract_c2pa_details(raw, mime_hint=f.mimetype or None)
    if crypto.get("has_manifest"):
        found = True
        v_state = crypto.get("validation_state") or "Unknown"
        note = f"Cryptographic verification completed via c2pa-python (state: {v_state})."
    elif crypto.get("available"):
        note = (
            f"Verification error: {crypto['error']}" if crypto.get("error")
            else "No valid C2PA manifest store found via c2pa-python."
        )
    else:
        note = "Marker presence only (install c2pa-python for cryptographic signature verification)."

    return jsonify(
        ok=True,
        filename=f.filename,
        bytes=size,
        manifest_found=found,
        markers=[mk.decode() for mk, v in markers.items() if v],
        c2pa=crypto,
        note=note,
    )


def _record_db(**kwargs):
    try:
        return db.upsert_detection(**kwargs)
    except Exception as e:
        print("[synthshield] db warning:", e)
        return None


@app.get("/api/detections")
def detections_list():
    try:
        limit = max(1, min(500, int(request.args.get("limit", 100))))
        offset = max(0, int(request.args.get("offset", 0)))
        media_type = request.args.get("media_type") or None
        verdict = request.args.get("verdict") or None
        items, total = db.list_detections(limit=limit, offset=offset, media_type=media_type, verdict=verdict)
        return jsonify(ok=True, items=items, total=total)
    except Exception as e:
        return jsonify(ok=False, error="database read failed", detail=str(e)[:300]), 500


@app.post("/api/detections")
def detections_save():
    data = request.get_json(silent=True)
    if not isinstance(data, dict) or not data.get("session_id"):
        return jsonify(ok=False, error="session_id required"), 400
    try:
        item = db.upsert_detection(
            session_id=data["session_id"],
            media_type=data.get("media_type") or "unknown",
            file_name=data.get("file_name") or "—",
            overall_score=data.get("overall_score"),
            face_score=data.get("face_score"),
            video_score=data.get("video_score"),
            audio_score=data.get("audio_score"),
            bio_score=data.get("bio_score"),
            seam_score=data.get("seam_score"),
            fft_index=data.get("fft_index"),
            duration_s=data.get("duration_s"),
            flags_count=data.get("flags_count", 0),
            details=data.get("details"),
        )
        return jsonify(ok=True, item=item)
    except Exception as e:
        return jsonify(ok=False, error="database write failed", detail=str(e)[:300]), 500


@app.delete("/api/detections/<int:det_id>")
def detections_delete(det_id):
    try:
        deleted = db.delete_detection(det_id)
        return jsonify(ok=deleted), (200 if deleted else 404)
    except Exception as e:
        return jsonify(ok=False, error="database delete failed", detail=str(e)[:300]), 500


@app.delete("/api/detections")
def detections_clear():
    try:
        removed = db.clear_detections()
        return jsonify(ok=True, removed=removed)
    except Exception as e:
        return jsonify(ok=False, error="database clear failed", detail=str(e)[:300]), 500


@app.get("/api/detections/export")
def detections_export():
    try:
        csv_text = db.export_csv()
        return Response(
            csv_text,
            mimetype="text/csv",
            headers={"Content-Disposition": "attachment; filename=synthshield_detections.csv"},
        )
    except Exception as e:
        return jsonify(ok=False, error="database export failed", detail=str(e)[:300]), 500


load_all()
try:
    db.init_db()
    print(f"[synthshield] database ready ({db.DB_PATH})")
except Exception as e:
    print("[synthshield] database init warning:", e)

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", 5000)), debug=False, threaded=True)
