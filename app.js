/* Smart Attendance System - front end logic (vanilla JS, no build step). */

const state = {
  imageId: null,
  threshold: 9.65,
  tuned: 9.65,
  min: 2,
  max: 25,
  view: "annotated",
  faces: [],
  summary: { detected: 0, new: 0, already: 0, unknown: 0 },
  busy: false,
  seq: 0,
  imageUrl: "",
  plainUrl: "",
  imageName: "classroom.jpg",
  date: "",
  time: "",
};

const $ = (id) => document.getElementById(id);
const fmt = (value, digits = 3) => Number(value).toFixed(digits);

const els = {
  status: $("status"),
  fileChip: $("file-chip"),
  dropzone: $("dropzone"),
  fileInput: $("file-input"),
  sample: $("btn-sample"),
  img: $("result-img"),
  frame: $("image-frame"),
  shimmer: $("shimmer"),
  caption: $("caption"),
  body: $("faces-body"),
  empty: $("faces-empty"),
  csv: $("btn-csv"),
  csvCount: $("csv-count"),
  range: $("threshold"),
  thresholdValue: $("threshold-value"),
  thresholdNote: $("threshold-note"),
  resetT: $("btn-reset-t"),
  tick: $("range-tick"),
  tunedLabel: $("tuned-label"),
  modelChip: $("model-chip"),
};

/* ---------- status line ---------- */

function setStatus(text, kind) {
  els.status.textContent = text || "";
  els.status.className = "status" + (kind ? " is-" + kind : "");
}

function setBusy(busy) {
  state.busy = busy;
  els.frame.classList.toggle("is-loading", busy);
  els.shimmer.hidden = !busy;
  els.sample.disabled = busy;
  els.range.disabled = busy;
}

/* ---------- rendering ---------- */

function render(data, options = {}) {
  state.imageId = data.image_id;
  state.threshold = data.threshold;
  state.faces = data.faces;
  state.summary = data.summary;
  state.imageUrl = data.image_url;
  state.plainUrl = data.plain_url;
  state.imageName = data.image_name;
  state.date = data.date;
  state.time = data.time;

  els.fileChip.textContent = data.image_name;
  els.img.src = state.view === "plain" ? data.plain_url : data.image_url;

  const { detected, new: fresh, already, unknown } = data.summary;
  document.querySelectorAll("[data-sum]").forEach((node) => {
    node.textContent = String(data.summary[node.dataset.sum] ?? 0);
  });
  document.querySelector('[data-sum="new"]').parentElement.classList.toggle("is-ok", fresh > 0);
  document.querySelector('[data-sum="unknown"]').parentElement.classList.toggle("is-bad", unknown > 0);

  if (detected === 0) {
    els.caption.textContent = `${data.image_name} — مفيش وشوش اتكشفت.`;
  } else {
    const known = detected - unknown;
    const name = document.createElement("bdi");
    name.className = "fname";
    name.textContent = data.image_name;
    els.caption.textContent = "";
    els.caption.append(name, document.createTextNode(
      ` · ${detected} وشوش · ${known} معروف · ${unknown} غير معروف`));
    const stamp = document.createElement("span");
    stamp.className = "stamp";
    stamp.dir = "ltr";
    stamp.textContent = `${data.date} · ${data.time}`;
    els.caption.appendChild(stamp);
  }

  renderTable(data.faces);
  els.csvCount.textContent = String(data.csv_rows);
  els.csv.disabled = data.csv_rows === 0;

  if (!options.keepSlider) {
    els.range.value = fmt(data.threshold, 2);
  }
  els.thresholdValue.textContent = fmt(data.threshold, 2);
  updateThresholdNote();
}

function renderTable(faces) {
  els.body.textContent = "";
  els.empty.hidden = faces.length > 0;

  faces.forEach((face) => {
    const tr = document.createElement("tr");

    const faceCell = document.createElement("td");
    faceCell.className = "c-face";
    faceCell.textContent = String(face.face);

    const studentCell = document.createElement("td");
    studentCell.className = "c-student";
    studentCell.textContent = face.student;
    if (face.runner_up) {
      const runner = document.createElement("span");
      runner.className = "runner";
      runner.textContent = `أقرب شخص تاني: ${face.runner_up} · ${fmt(face.runner_up_distance, 2)}`;
      studentCell.appendChild(runner);
    }

    const distCell = document.createElement("td");
    distCell.className = "c-dist";
    const value = document.createElement("b");
    value.textContent = fmt(face.distance, 3);
    const meter = document.createElement("span");
    meter.className = "meter";
    const bar = document.createElement("i");
    const ratio = Math.max(0.04, Math.min(1, face.distance / face.threshold));
    bar.style.width = (ratio * 100).toFixed(1) + "%";
    bar.className = face.attendance === "Not recorded" ? "bad" : "ok";
    meter.appendChild(bar);
    distCell.append(value, meter);

    const thrCell = document.createElement("td");
    thrCell.className = "c-thr";
    thrCell.textContent = fmt(face.threshold, 3);

    const attCell = document.createElement("td");
    attCell.className = "c-att";
    const pill = document.createElement("span");
    const kind = face.attendance === "Present (new)" ? "new"
      : face.attendance === "Present (already recorded)" ? "already" : "unknown";
    pill.className = "pill " + kind;
    pill.textContent = face.attendance;
    const sub = document.createElement("span");
    sub.className = "pill-sub";
    sub.textContent = face.recorded_at ? `اتسجل ${face.recorded_at}` : "مش متسجل";
    attCell.append(pill, sub);

    tr.append(faceCell, studentCell, distCell, thrCell, attCell);
    els.body.appendChild(tr);
  });
}

function updateThresholdNote() {
  const diff = state.threshold - state.tuned;
  if (Math.abs(diff) < 0.005) {
    els.thresholdNote.textContent = "دي العتبة المضبوطة من التدريب.";
  } else if (diff > 0) {
    els.thresholdNote.textContent = `أعلى من المضبوطة بـ ${fmt(diff, 2)}: قبول أكتر وممكن غرباء يتسجلوا.`;
  } else {
    els.thresholdNote.textContent = `أقل من المضبوطة بـ ${fmt(-diff, 2)}: رفض أكتر وممكن طلاب مسجلين يتصنفوا Unknown.`;
  }
}

/* ---------- requests ---------- */

async function readError(response) {
  let payload = null;
  try {
    payload = await response.json();
  } catch (err) {
    payload = null;
  }
  const code = payload && payload.error;
  if (code === "unreadable_image") return "الصورة مش مقروءة. جرّب JPG أو PNG.";
  if (code === "unknown_image") return "الصورة دي خلصت من الذاكرة، ارفعها تاني.";
  return "حصل خطأ في السيرفر (" + response.status + "). جرّب تاني.";
}

async function recognize(file) {
  const seq = ++state.seq;
  setBusy(true);
  setStatus(file ? "بنحلل الصورة…" : "بنستخدم classroom.jpg الافتراضية…", "busy");
  const started = performance.now();

  const body = new FormData();
  body.append("threshold", String(state.threshold));
  if (file) body.append("file", file);

  try {
    const response = await fetch("/api/recognize", { method: "POST", body });
    if (seq !== state.seq) return;
    if (!response.ok) {
      setStatus(await readError(response), "error");
      return;
    }
    const data = await response.json();
    if (seq !== state.seq) return;
    render(data);
    const seconds = (performance.now() - started) / 1000;
    const took = seconds < 0.1 ? "أقل من 0.1" : seconds.toFixed(1);
    setStatus(
      `خلص في ${took} ثانية · ${data.summary.detected} وشوش · ${data.summary.new} حاضر جديد`,
    );
  } catch (err) {
    if (seq === state.seq) setStatus("مش قادر أوصل للسيرفر. جرّب تحديث الصفحة.", "error");
  } finally {
    if (seq === state.seq) setBusy(false);
  }
}

async function retune(threshold) {
  if (!state.imageId) return;
  const seq = ++state.seq;
  try {
    const response = await fetch("/api/threshold", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ image_id: state.imageId, threshold }),
    });
    if (seq !== state.seq) return;
    if (!response.ok) {
      setStatus(await readError(response), "error");
      return;
    }
    const data = await response.json();
    if (seq !== state.seq) return;
    render(data, { keepSlider: true });
    setStatus(`العتبة T = ${fmt(data.threshold, 3)} · ${data.summary.new} حاضر جديد · ${data.summary.unknown} Unknown`);
  } catch (err) {
    if (seq === state.seq) setStatus("مش قادر أطبّق العتبة الجديدة. جرّب تاني.", "error");
  }
}

/* ---------- model numbers ---------- */

function renderInfo(info) {
  state.tuned = info.threshold;
  state.threshold = info.threshold;
  state.min = info.threshold_range[0];
  state.max = info.threshold_range[1];

  document.querySelector('[data-stat="accuracy"]').textContent = (info.accuracy * 100).toFixed(2) + "%";
  document.querySelector('[data-stat="f1"]').textContent = fmt(info.macro_f1, 4);
  document.querySelector('[data-stat="pca"]').textContent = String(info.n_components);
  document.querySelector('[data-stat="t"]').textContent = fmt(info.threshold, 3);

  document.querySelector('[data-num="accuracy"]').textContent = (info.accuracy * 100).toFixed(2) + "%";
  document.querySelector('[data-num="f1"]').textContent = fmt(info.macro_f1, 4);
  document.querySelector('[data-num="wf1"]').textContent = fmt(info.weighted_f1, 4);
  document.querySelector('[data-num="pca"]').textContent =
    `${info.n_components} · ${(info.explained_variance * 100).toFixed(1)}%`;
  document.querySelector('[data-num="t"]').textContent = fmt(info.threshold, 3);
  document.querySelector('[data-num="split"]').textContent =
    `${info.train_images} / ${info.test_images}`;

  els.modelChip.textContent = info.model_name;
  els.tunedLabel.textContent = `المضبوطة: ${fmt(info.threshold, 3)}`;
  els.range.min = String(info.threshold_range[0]);
  els.range.max = String(info.threshold_range[1]);
  els.range.value = fmt(info.threshold, 2);
  els.thresholdValue.textContent = fmt(info.threshold, 2);

  const percent = ((info.threshold - info.threshold_range[0]) /
    (info.threshold_range[1] - info.threshold_range[0])) * 100;
  els.tick.style.left = percent.toFixed(2) + "%";

  const modelsBody = $("models-body");
  modelsBody.textContent = "";
  (info.models || []).forEach((model) => {
    const tr = document.createElement("tr");
    if (model.name === info.model_name) tr.className = "is-best";
    [model.name, fmt(model.accuracy, 4), fmt(model.macro_f1, 4), fmt(model.weighted_f1, 4)]
      .forEach((text) => {
        const td = document.createElement("td");
        td.textContent = text;
        tr.appendChild(td);
      });
    modelsBody.appendChild(tr);
  });
}

/* ---------- wiring ---------- */

let thresholdTimer = null;

els.range.addEventListener("input", () => {
  const value = parseFloat(els.range.value);
  els.thresholdValue.textContent = fmt(value, 2);
  state.threshold = value;
  updateThresholdNote();
  clearTimeout(thresholdTimer);
  thresholdTimer = setTimeout(() => retune(value), 150);
});

els.resetT.addEventListener("click", () => {
  state.threshold = state.tuned;
  els.range.value = fmt(state.tuned, 2);
  els.thresholdValue.textContent = fmt(state.tuned, 2);
  updateThresholdNote();
  retune(state.tuned);
});

els.sample.addEventListener("click", () => {
  state.threshold = parseFloat(els.range.value);
  recognize(null);
});

els.dropzone.addEventListener("click", () => els.fileInput.click());

els.dropzone.addEventListener("keydown", (event) => {
  if (event.key === "Enter" || event.key === " ") {
    event.preventDefault();
    els.fileInput.click();
  }
});

["dragenter", "dragover"].forEach((name) => {
  els.dropzone.addEventListener(name, (event) => {
    event.preventDefault();
    els.dropzone.classList.add("is-over");
  });
});

["dragleave", "drop"].forEach((name) => {
  els.dropzone.addEventListener(name, (event) => {
    event.preventDefault();
    els.dropzone.classList.remove("is-over");
  });
});

els.dropzone.addEventListener("drop", (event) => {
  const file = event.dataTransfer && event.dataTransfer.files && event.dataTransfer.files[0];
  if (file) {
    state.threshold = parseFloat(els.range.value);
    recognize(file);
  }
});

els.fileInput.addEventListener("change", () => {
  const file = els.fileInput.files && els.fileInput.files[0];
  if (file) {
    state.threshold = parseFloat(els.range.value);
    recognize(file);
  }
  els.fileInput.value = "";
});

document.querySelectorAll(".seg").forEach((button) => {
  button.addEventListener("click", () => {
    state.view = button.dataset.view;
    document.querySelectorAll(".seg").forEach((other) => {
      const active = other === button;
      other.classList.toggle("is-active", active);
      other.setAttribute("aria-pressed", String(active));
    });
    els.img.src = state.view === "plain" ? state.plainUrl : state.imageUrl;
  });
});

els.csv.addEventListener("click", () => {
  const link = document.createElement("a");
  link.href = "/api/csv";
  link.download = "attendance.csv";
  document.body.appendChild(link);
  link.click();
  link.remove();
});

async function boot() {
  setBusy(true);
  try {
    const response = await fetch("/api/info");
    if (response.ok) renderInfo(await response.json());
  } catch (err) {
    /* the recognition request below reports connection problems */
  }
  setBusy(false);
  await recognize(null);
}

boot();
