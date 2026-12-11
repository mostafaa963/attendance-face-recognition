# -*- coding: utf-8 -*-
"""نظام حضور ذكي بالتعرف على الوجه — واجهة Streamlit.

بيستخدم نفس الموديل المحفوظ في face_recognizer.joblib:
PCA + SVM (RBF) + عتبة T لرفض الوشوش الغريبة.
"""

import datetime
import io
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

BASE_DIR = Path(__file__).parent
def _find_model():
    """بيلاقي ملف الموديل: الاسم الأساسي، أو أي نسخة مرفوعة باسم فيه بادئة رقمية."""
    exact = BASE_DIR / "face_recognizer.joblib"
    if exact.exists():
        return exact
    candidates = sorted(BASE_DIR.glob("*face_recognizer.joblib"))
    return candidates[0] if candidates else exact


MODEL_PATH = _find_model()
DEFAULT_IMAGE = BASE_DIR / "classroom.jpg"
IMG_H, IMG_W = 112, 92

# نفس شبكة المحاذاة اللي في النوتبوك
ALIGN_SCALES = tuple(np.round(np.arange(1.00, 1.56, 0.05), 2))
ALIGN_SHIFTS = tuple(np.round(np.arange(-0.20, 0.21, 0.05), 2))

st.set_page_config(page_title="نظام الحضور بالتعرف على الوجه", page_icon="🎓", layout="wide")


class FaceRecognizer:
    """يتعرف على الوش ويقبل/يرفض الغرباء بمقارنة المسافة بعتبة T."""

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
        return {
            "label": label,
            "student": f"s{label}",
            "distance": distance,
            "threshold": thr,
            "is_known": distance <= thr,
        }


@st.cache_resource(show_spinner=False)
def load_bundle(path: str):
    return joblib.load(path)


@st.cache_resource(show_spinner=False)
def load_cascade():
    path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    cascade = cv2.CascadeClassifier(path)
    if cascade.empty():
        raise RuntimeError("مش قادر أحمّل Haar Cascade من نسخة OpenCV")
    return cascade


def best_aligned_crop(image, box, recognizer, threshold):
    """أفضل تأطير حوالين صندوق Haar (المحاذاة) — نفس منطق النوتبوك."""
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
                res = recognizer.predict(crop, threshold)
                if best is None or res["distance"] < best["distance"]:
                    best = res
    return best


def process_image(gray, recognizer, cascade, threshold, scale_factor, min_neighbors, min_size):
    boxes = cascade.detectMultiScale(gray, scaleFactor=scale_factor,
                                     minNeighbors=min_neighbors, minSize=(min_size, min_size))
    boxes = sorted(boxes, key=lambda b: (b[1] // 100, b[0]))
    today = datetime.date.today().isoformat()
    now = datetime.datetime.now().strftime("%H:%M:%S")

    annotated = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    rows, recorded = [], set()

    for i, (x, y, w, h) in enumerate(boxes, 1):
        res = best_aligned_crop(gray, (x, y, w, h), recognizer, threshold)
        if res is None:
            continue
        if not res["is_known"]:
            attendance, color = "Not recorded", (0, 0, 220)
            text = f"Unknown d={res['distance']:.1f}"
        else:
            key = (res["student"], today)
            if key in recorded:
                attendance = "Present (already recorded)"
            else:
                attendance = "Present (new)"
                recorded.add(key)
            color = (0, 170, 0)
            text = f"{res['student']} d={res['distance']:.1f}"

        rows.append({
            "Face": i,
            "Student": res["student"] if res["is_known"] else "Unknown",
            "Distance": round(res["distance"], 3),
            "Threshold": round(threshold, 3),
            "Attendance": attendance,
        })
        cv2.rectangle(annotated, (x, y), (x + w, y + h), color, 2)
        cv2.putText(annotated, text, (x, max(y - 8, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

    df = pd.DataFrame(rows, columns=["Face", "Student", "Distance", "Threshold", "Attendance"])
    return annotated, df, today, now


def attendance_csv(df, today, now):
    records = df[df["Attendance"] == "Present (new)"][["Student"]].copy()
    records["Date"] = today
    records["Time"] = now
    buf = io.StringIO()
    records.to_csv(buf, index=False)
    return buf.getvalue()


# ================= الواجهة =================
bundle = load_bundle(str(MODEL_PATH))
recognizer = FaceRecognizer(bundle["pca"], bundle["classifier"], bundle["train_features"],
                            bundle["train_labels"], bundle["threshold"], bundle["model_name"])
tuned_threshold = float(bundle["threshold"])
results = bundle.get("results")

st.title("🎓 نظام الحضور الذكي بالتعرف على الوجه")
st.caption("Pattern Recognition (BIT482) — PCA + SVM على داتا ORL/att_faces، كشف الوشوش بـ Haar Cascade")

c1, c2, c3, c4 = st.columns(4)
acc = float(results.loc[results["Model"] == bundle["model_name"], "Accuracy"].iloc[0]) if results is not None else float("nan")
f1 = float(results.loc[results["Model"] == bundle["model_name"], "Macro F1"].iloc[0]) if results is not None else float("nan")
c1.metric("دقة الموديل (test 80 صورة)", f"{acc*100:.2f}%")
c2.metric("Macro F1", f"{f1:.4f}")
c3.metric("عدد مكوّنات PCA", str(bundle.get("n_components", "-")))
c4.metric("العتبة T المضبوطة", f"{tuned_threshold:.3f}")

with st.sidebar:
    st.header("الإعدادات")
    threshold = st.slider("عتبة الرفض T (المسافة في مساحة PCA)", min_value=2.0, max_value=25.0,
                          value=float(round(tuned_threshold, 2)), step=0.05,
                          help="زيادة T = قبول أشخاص أكتر (وممكن غرباء). تقليلها = رفض أكتر للغرباء "
                               "وممكن كمان رفض طلاب مسجلين.")
    st.caption(f"القيمة المضبوطة من الـ train: {tuned_threshold:.3f} (percentile 90)")
    with st.expander("إعدادات كشف الوشوش (Haar)"):
        scale_factor = st.slider("scaleFactor", 1.05, 1.40, 1.10, 0.05)
        min_neighbors = st.slider("minNeighbors", 3, 10, 5, 1)
        min_size = st.slider("minSize (بكسل)", 20, 80, 30, 5)
    st.divider()
    st.caption("الموديل: " + str(bundle["model_name"]))
    st.caption("اتحفظ: " + str(bundle.get("saved_at", "-")))

uploaded = st.file_uploader("ارفع صورة فصل (اختياري)", type=["jpg", "jpeg", "png"])
if uploaded is not None:
    image = Image.open(uploaded).convert("L")
    gray = np.array(image)
    source = uploaded.name
else:
    gray = cv2.imread(str(DEFAULT_IMAGE), cv2.IMREAD_GRAYSCALE)
    source = DEFAULT_IMAGE.name
    st.caption(f"مفيش صورة مرفوعة — بنستخدم الصورة المرفقة مع المشروع: {source}")

if gray is None:
    st.error("مش لاقي صورة الفصل الافتراضية classroom.jpg في المشروع.")
    st.stop()

left, right = st.columns(2)
with left:
    st.subheader("الصورة الأصلية")
    st.image(gray, channels="GRAY", width="stretch")

annotated, df, today, now = process_image(gray, recognizer, load_cascade(), threshold,
                                          scale_factor, min_neighbors, min_size)

with right:
    st.subheader("النتيجة")
    st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), width="stretch")

n_new = int((df["Attendance"] == "Present (new)").sum())
n_dup = int((df["Attendance"] == "Present (already recorded)").sum())
n_unknown = int((df["Attendance"] == "Not recorded").sum())

m1, m2, m3 = st.columns(3)
m1.metric("وشوش مكتشفة", len(df))
m2.metric("Present (new)", n_new)
m3.metric("Unknown / Not recorded", n_unknown)

st.subheader("تقرير الحضور")
st.dataframe(df, width="stretch", hide_index=True)

csv_text = attendance_csv(df, today, now)
st.download_button("⬇️ تحميل attendance.csv", data=csv_text.encode("utf-8"),
                   file_name="attendance.csv", mime="text/csv")

st.info("الوش اللي مسافته أكبر من T بيتسجل **Unknown** ومش بيتضاف للحضور — نفس قاعدة النوتبوك. "
        "الطالب اللي اتسجل مرة في نفس اليوم مبيتكررش (Present (already recorded)).")

with st.expander("أرقام الموديل الحقيقية والقيود"):
    if results is not None:
        st.dataframe(results, width="stretch", hide_index=True)
    st.markdown(
        "- النتائج فوق مقاسة على 80 صورة test من داتا ORL (40 شخص × 2 صورة)، والـ PCA اتدرب على الـ train بس.\n"
        "- الموديل متدرب على صور ORL (studio)، فمش مضمون على وشوش كاميرا حقيقية من غير تدريب إضافي.\n"
        "- الصورة الافتراضية مركّبة من صور test لنفس الأشخاص المسجلين؛ أي وش مش من الـ 40 هيتسجل Unknown وده سلوك صح.\n"
        "- العتبة T مضبوطة على الـ train (percentile 90): قبول 90% للطلاب المسجلين ورفض 92% للغرباء."
    )
