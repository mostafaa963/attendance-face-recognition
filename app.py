#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Smart Attendance System - FastAPI backend for the custom web UI.

Loads the model committed in this repo (PCA fitted on train only + SVM + the
tuned distance threshold T) and serves the plain HTML/CSS/JS front end.

Nothing is retrained here. The detection, alignment, PCA and threshold path is
the same code the notebook (section 9) and streamlit_app.py use:

    grayscale -> Haar Cascade -> best aligned crop -> resize 112x92 -> /255
    -> pca.transform -> SVM label -> distance to the nearest train image of
    that label -> compare with T.
"""

from __future__ import annotations

import datetime
import io
import os
import threading
import time
import uuid
from collections import OrderedDict
from pathlib import Path

import cv2
import joblib
import numpy as np
from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response

BASE_DIR = Path(__file__).resolve().parent

IMG_H, IMG_W = 112, 92

# Same alignment grid as the notebook (section 9.ج).
ALIGN_SCALES = tuple(np.round(np.arange(1.00, 1.56, 0.05), 2))
ALIGN_SHIFTS = tuple(np.round(np.arange(-0.20, 0.21, 0.05), 2))

# Same detector settings as the notebook (section 9.ب).
SCALE_FACTOR = 1.1
MIN_NEIGHBORS = 5
MIN_SIZE = 30

THRESHOLD_MIN, THRESHOLD_MAX = 2.0, 25.0

# Uploaded phone photos are downscaled before detection so the Haar sweep stays
# quick; the bundled classroom.jpg (880x580) is never resized.
MAX_SIDE = 1600

MAX_CACHED_IMAGES = 8
MAX_SESSIONS = 200

DEFAULT_IMAGE = BASE_DIR / "classroom.jpg"


def find_model_path() -> Path:
    """face_recognizer.joblib, or any name that carries the GitHub upload prefix."""
    exact = BASE_DIR / "face_recognizer.joblib"
    if exact.exists():
        return exact
    candidates = sorted(BASE_DIR.glob("*face_recognizer.joblib"))
    if candidates:
        return candidates[0]
    raise FileNotFoundError("face_recognizer.joblib not found next to app.py")


class FaceRecognizer:
    """Recognise a face crop and reject strangers by distance against T."""

    def __init__(self, pca, classifier, train_features, train_labels, threshold,
                 model_name="model", img_size=(IMG_H, IMG_W)):
        self.pca = pca
        self.classifier = classifier
        self.train_features = train_features
        self.train_labels = train_labels
        self.threshold = float(threshold)
        self.model_name = model_name
        self.img_size = img_size

    def preprocess(self, face_gray):
        face = np.asarray(face_gray)
        face = cv2.resize(face.astype(np.float32), (self.img_size[1], self.img_size[0]),
                          interpolation=cv2.INTER_AREA)
        if face.max() > 1.0:
            face = face / 255.0
        return face.reshape(1, -1)

    def predict(self, face_gray, threshold=None):
        thr = self.threshold if threshold is None else float(threshold)
        z = self.pca.transform(self.preprocess(face_gray))
        label = int(self.classifier.predict(z)[0])

        same = self.train_features[self.train_labels == label]
        distance = float(np.min(np.linalg.norm(same - z, axis=1)))

        # Nearest different person, kept for the reviewer's eyes only.
        other = self.train_features[self.train_labels != label]
        other_labels = self.train_labels[self.train_labels != label]
        d_other = np.linalg.norm(other - z, axis=1)

        return {
            "label": label,
            "student": f"s{label}",
            "distance": distance,
            "threshold": thr,
            "is_known": distance <= thr,
            "runner_up": int(other_labels[int(np.argmin(d_other))]),
            "runner_up_distance": float(np.min(d_other)),
        }


class CascadeCache:
    def __init__(self):
        path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.cascade = cv2.CascadeClassifier(path)
        if self.cascade.empty():
            raise RuntimeError("could not load the Haar cascade from this OpenCV build")

    def detect(self, gray):
        boxes = self.cascade.detectMultiScale(
            gray, scaleFactor=SCALE_FACTOR, minNeighbors=MIN_NEIGHBORS,
            minSize=(MIN_SIZE, MIN_SIZE),
        )
        # detectMultiScale returns an empty tuple when it finds nothing.
        boxes = [list(map(int, box)) for box in np.asarray(boxes).reshape(-1, 4)] if len(boxes) else []
        return sorted(boxes, key=lambda b: (b[1] // 100, b[0]))


def best_aligned_crop(image, box, recognizer):
    """Lowest-distance framing around a Haar box, exactly like the notebook."""
    x, y, w, h = box
    H, W = image.shape
    best = None
    for s in ALIGN_SCALES:
        for dx in ALIGN_SHIFTS:
            for dy in ALIGN_SHIFTS:
                cw, ch = w * s, h * s
                cx, cy = x + w / 2 + dx * w, y + h / 2 + dy * h
                x0, y0 = int(round(cx - cw / 2)), int(round(cy - ch / 2))
                if x0 < 0 or y0 < 0 or x0 + cw > W or y0 + ch > H:
                    continue
                crop = image[y0:y0 + int(ch), x0:x0 + int(cw)]
                res = recognizer.predict(crop)
                if best is None or res["distance"] < best["distance"]:
                    best = res
    return best


def draw_annotated(gray, faces, threshold):
    """Green = known student, red = Unknown, same rule as the notebook."""
    canvas = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    font = cv2.FONT_HERSHEY_SIMPLEX
    # Labels are drawn a little larger than the notebook so they stay readable
    # when the page shows the result at phone width.
    scale = 0.75
    for face in faces:
        x, y, w, h = face["box"]
        known = face["distance"] <= threshold
        color = (0, 170, 0) if known else (0, 0, 220)
        text = (f"{face['student']} d={face['distance']:.1f}" if known
                else f"Unknown d={face['distance']:.1f}")

        cv2.rectangle(canvas, (x, y), (x + w, y + h), color, 3)
        (tw, th), _ = cv2.getTextSize(text, font, scale, 2)
        chip_top = y - th - 14
        if chip_top < 0:
            chip_top = y + 3
        cv2.rectangle(canvas, (x, chip_top), (x + tw + 16, chip_top + th + 12), color, -1)
        cv2.putText(canvas, text, (x + 8, chip_top + th + 4), font, scale,
                    (255, 255, 255), 2, cv2.LINE_AA)
    return canvas


def encode_jpeg(bgr, quality=88):
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("could not encode the result image")
    return buf.tobytes()


# --------------------------------------------------------------------------- #
# Model, detector and state
# --------------------------------------------------------------------------- #

MODEL_PATH = find_model_path()
BUNDLE = joblib.load(MODEL_PATH)
RECOGNIZER = FaceRecognizer(
    BUNDLE["pca"], BUNDLE["classifier"], BUNDLE["train_features"],
    BUNDLE["train_labels"], BUNDLE["threshold"], BUNDLE["model_name"],
)
TUNED_THRESHOLD = float(BUNDLE["threshold"])
CASCADE = CascadeCache()

_state_lock = threading.Lock()
_images: "OrderedDict[str, dict]" = OrderedDict()
_sessions: "OrderedDict[str, dict]" = OrderedDict()


def _analyse(gray):
    """Per-face recognition for one image. Threshold-independent, so it is cached."""
    faces = []
    for i, box in enumerate(CASCADE.detect(gray), 1):
        res = best_aligned_crop(gray, box, RECOGNIZER)
        if res is None:
            continue
        faces.append({
            "face": i,
            "box": [int(v) for v in box],
            "label": res["label"],
            "student": res["student"],
            "distance": round(res["distance"], 3),
            "runner_up": res["runner_up"],
            "runner_up_distance": round(res["runner_up_distance"], 3),
        })
    return faces


def _remember(gray, name, faces):
    image_id = uuid.uuid4().hex[:12]
    with _state_lock:
        _images[image_id] = {"gray": gray, "name": name, "faces": faces,
                             "created": time.time()}
        while len(_images) > MAX_CACHED_IMAGES:
            _images.popitem(last=False)
    return image_id


def _get_image(image_id):
    with _state_lock:
        item = _images.get(image_id)
        if item is not None:
            _images.move_to_end(image_id)
        return item


def _session(sid):
    with _state_lock:
        sess = _sessions.get(sid)
        if sess is None:
            sess = {"rows": [], "seen": {}}
            _sessions[sid] = sess
            while len(_sessions) > MAX_SESSIONS:
                _sessions.popitem(last=False)
        else:
            _sessions.move_to_end(sid)
        return sess


def _apply_threshold(item, threshold, sid):
    """Turn cached distances into the report the page shows."""
    today = datetime.date.today().isoformat()
    now = datetime.datetime.now().strftime("%H:%M:%S")
    sess = _session(sid)

    rows = []
    counts = {"detected": len(item["faces"]), "new": 0, "already": 0, "unknown": 0}
    for face in item["faces"]:
        known = face["distance"] <= threshold
        if not known:
            attendance, recorded_at = "Not recorded", None
            counts["unknown"] += 1
        else:
            key = (face["student"], today)
            if key in sess["seen"]:
                attendance, recorded_at = "Present (already recorded)", sess["seen"][key]
                counts["already"] += 1
            else:
                recorded_at = now
                sess["seen"][key] = now
                sess["rows"].append({"Student": face["student"], "Date": today,
                                     "Time": recorded_at})
                attendance = "Present (new)"
                counts["new"] += 1
        rows.append({
            "face": face["face"],
            "box": face["box"],
            "student": face["student"] if known else "Unknown",
            "distance": face["distance"],
            "threshold": round(float(threshold), 3),
            "attendance": attendance,
            "recorded_at": recorded_at,
            "runner_up": f"s{face['runner_up']}" if known else None,
            "runner_up_distance": face["runner_up_distance"] if known else None,
        })

    return {
        "image_id": None,
        "image_name": item["name"],
        "threshold": round(float(threshold), 3),
        "tuned_threshold": round(TUNED_THRESHOLD, 3),
        "date": today,
        "time": now,
        "faces": rows,
        "summary": counts,
        "csv_rows": len(sess["rows"]),
    }


def _read_upload(data: bytes):
    array = np.frombuffer(data, np.uint8)
    gray = cv2.imdecode(array, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return None
    h, w = gray.shape
    if max(h, w) > MAX_SIDE:
        scale = MAX_SIDE / max(h, w)
        gray = cv2.resize(gray, (max(1, int(w * scale)), max(1, int(h * scale))),
                          interpolation=cv2.INTER_AREA)
    return gray


_default_image_id = None


def _warm_default_image():
    """Analyse classroom.jpg once at startup so the first page load is instant."""
    global _default_image_id
    try:
        if DEFAULT_IMAGE.exists():
            gray = cv2.imread(str(DEFAULT_IMAGE), cv2.IMREAD_GRAYSCALE)
            if gray is not None:
                _default_image_id = _remember(gray, DEFAULT_IMAGE.name, _analyse(gray))
    except Exception:
        pass


threading.Thread(target=_warm_default_image, daemon=True).start()

# --------------------------------------------------------------------------- #
# App
# --------------------------------------------------------------------------- #

app = FastAPI(title="Smart Attendance System", docs_url=None, redoc_url=None)


def _sid(request: Request):
    """Session id from the cookie, minting one when the browser has none yet."""
    sid = request.cookies.get("att_sid")
    if sid:
        return sid, False
    return uuid.uuid4().hex, True


def _respond(payload, sid, is_new):
    response = JSONResponse(payload)
    if is_new:
        response.set_cookie("att_sid", sid, max_age=86400, httponly=True, samesite="lax")
    return response


@app.get("/")
def index():
    return FileResponse(BASE_DIR / "index.html", media_type="text/html; charset=utf-8")


@app.get("/styles.css")
def styles():
    return FileResponse(BASE_DIR / "styles.css", media_type="text/css; charset=utf-8")


@app.get("/app.js")
def script():
    return FileResponse(BASE_DIR / "app.js", media_type="application/javascript; charset=utf-8")


@app.get("/api/info")
def info():
    results = BUNDLE.get("results")
    models = []
    if results is not None:
        for _, row in results.iterrows():
            models.append({
                "name": str(row["Model"]),
                "accuracy": round(float(row["Accuracy"]), 4),
                "macro_f1": round(float(row["Macro F1"]), 4),
                "weighted_f1": round(float(row["Weighted F1"]), 4),
            })
    return {
        "model_name": BUNDLE["model_name"],
        "accuracy": round(float(results.iloc[0]["Accuracy"]), 4) if results is not None else None,
        "macro_f1": round(float(results.iloc[0]["Macro F1"]), 4) if results is not None else None,
        "weighted_f1": round(float(results.iloc[0]["Weighted F1"]), 4) if results is not None else None,
        "n_components": int(BUNDLE["n_components"]),
        "explained_variance": round(float(BUNDLE["pca"].explained_variance_ratio_.sum()), 4),
        "threshold": round(TUNED_THRESHOLD, 3),
        "threshold_percentile": 90,
        "train_images": int(len(BUNDLE["train_labels"])),
        "test_images": 80,
        "dataset": {"images": 400, "classes": 40, "size": f"{IMG_H}x{IMG_W}"},
        "saved_at": str(BUNDLE.get("saved_at", "")),
        "models": models,
        "threshold_range": [THRESHOLD_MIN, THRESHOLD_MAX],
        "default_image": DEFAULT_IMAGE.name,
    }


@app.get("/api/sample")
def sample_image():
    if not DEFAULT_IMAGE.exists():
        return JSONResponse({"error": "classroom.jpg is missing"}, status_code=404)
    return FileResponse(DEFAULT_IMAGE, media_type="image/jpeg")


@app.post("/api/recognize")
async def recognize(request: Request, file: UploadFile | None = File(default=None),
                    threshold: float | None = Form(default=None)):
    thr = TUNED_THRESHOLD if threshold is None else float(threshold)
    if not (THRESHOLD_MIN <= thr <= THRESHOLD_MAX):
        return JSONResponse({"error": "threshold out of range"}, status_code=400)

    if file is not None:
        data = await file.read()
        gray = _read_upload(data)
        if gray is None:
            return JSONResponse({"error": "unreadable_image"}, status_code=400)
        faces = _analyse(gray)
        image_id = _remember(gray, file.filename or "upload", faces)
    else:
        if not DEFAULT_IMAGE.exists():
            return JSONResponse({"error": "classroom.jpg is missing"}, status_code=404)
        image_id = _default_image_id
        if image_id is None or _get_image(image_id) is None:
            gray = cv2.imread(str(DEFAULT_IMAGE), cv2.IMREAD_GRAYSCALE)
            if gray is None:
                return JSONResponse({"error": "classroom.jpg is unreadable"}, status_code=500)
            image_id = _remember(gray, DEFAULT_IMAGE.name, _analyse(gray))

    item = _get_image(image_id)
    sid, is_new = _sid(request)
    return _respond(_payload(item, thr, sid, image_id), sid, is_new)


@app.post("/api/threshold")
async def retune(request: Request):
    """Re-run the threshold rule on an image already analysed, without reloading."""
    body = await request.json()
    image_id = str(body.get("image_id", ""))
    try:
        thr = float(body.get("threshold"))
    except (TypeError, ValueError):
        return JSONResponse({"error": "threshold must be a number"}, status_code=400)
    if not (THRESHOLD_MIN <= thr <= THRESHOLD_MAX):
        return JSONResponse({"error": "threshold out of range"}, status_code=400)

    item = _get_image(image_id)
    if item is None:
        return JSONResponse({"error": "unknown_image"}, status_code=404)

    sid, is_new = _sid(request)
    return _respond(_payload(item, thr, sid, image_id), sid, is_new)


def _payload(item, thr, sid, image_id):
    data = _apply_threshold(item, thr, sid)
    data["image_id"] = image_id
    data["image_url"] = f"/api/image/{image_id}?t={round(float(thr), 3)}"
    data["plain_url"] = f"/api/image/{image_id}?mode=plain"
    return data


@app.get("/api/image/{image_id}")
def image(image_id: str, t: float | None = None, mode: str = "annotated"):
    item = _get_image(image_id)
    if item is None:
        return JSONResponse({"error": "unknown_image"}, status_code=404)
    gray = item["gray"]
    if mode == "plain":
        return Response(encode_jpeg(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)),
                        media_type="image/jpeg")
    thr = TUNED_THRESHOLD if t is None else float(t)
    return Response(encode_jpeg(draw_annotated(gray, item["faces"], thr)),
                    media_type="image/jpeg")


@app.get("/api/csv")
def attendance_csv(request: Request):
    sid = request.cookies.get("att_sid")
    sess = _session(sid) if sid else {"rows": []}
    buffer = io.StringIO()
    buffer.write("Student,Date,Time\n")
    for row in sess["rows"]:
        buffer.write(f"{row['Student']},{row['Date']},{row['Time']}\n")
    return Response(
        buffer.getvalue().encode("utf-8"),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="attendance.csv"'},
    )


@app.get("/api/health")
def health():
    return {"ok": True, "model": BUNDLE["model_name"], "threshold": TUNED_THRESHOLD}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", 7860)))
