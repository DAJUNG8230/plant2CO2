"use strict";
const el = id => document.getElementById(id);
const modelNames = {deeplabv3plus:"DeepLabV3+", pspnet:"PSPNet", segformer:"SegFormer", unet:"U-Net"};
let allStages = [];
let stages = [];
let job = null;
let original = null;
let mode = "overlay";
let busy = false;
const results = new Map();
const cards = new Map();
const format = value => Number(value).toLocaleString("zh-TW", {maximumFractionDigits:2});
const family = () => el("stageModel").value;
const parameterModel = new URLSearchParams(location.search).get("model");
if (modelNames[parameterModel]) el("stageModel").value = parameterModel;

function status(message, error=false) {
  el("stageStatus").textContent = message;
  el("stageStatus").classList.toggle("error", error);
}
let activeIndex = 0;
function selected() {
  return stages.filter(stage => stage.enabled).map(stage => stage.id);
}
function selectionCount() {
  el("runStages").disabled = busy || !selected().length;
}
function rememberSelection() {}
function alignComparisonImages() {
  const active = cards.get(stages[activeIndex]?.id);
  const originalHeading = el("originalHeading");
  const resultHeading = active?.querySelector(".comparison-heading-content");
  if (!originalHeading || !resultHeading) return;
  const height = Math.ceil(Math.max(originalHeading.getBoundingClientRect().height, resultHeading.getBoundingClientRect().height));
  el("stageCards").closest(".comparison").style.setProperty("--comparison-heading-height", height + "px");
}
const headingObserver = new ResizeObserver(() => requestAnimationFrame(alignComparisonImages));
headingObserver.observe(el("originalHeading"));
function showStage(index) {
  activeIndex = Math.max(0, Math.min(stages.length - 1, index));
  const stage = stages[activeIndex];
  if (!stage) return;
  el("stageTimeline").value = activeIndex;
  el("stageTimeline").setAttribute("aria-valuetext", stage.label);
  el("timelineCurrent").textContent = (activeIndex + 1) + " / " + stages.length + " · " + stage.label;
  for (const [id, card] of cards) card.hidden = id !== stage.id;
  const labels = [...el("timelineLabels").children];
  labels.forEach((label, i) => label.setAttribute("aria-pressed", String(i === activeIndex)));
  const label = labels[activeIndex];
  if (label) el("timelineLabels").scrollTo({left:label.offsetLeft - el("timelineLabels").offsetLeft - el("timelineLabels").clientWidth / 2 + label.clientWidth / 2, behavior:"smooth"});
  el("previousStage").disabled = activeIndex === 0;
  el("nextStage").disabled = activeIndex === stages.length - 1;
  requestAnimationFrame(alignComparisonImages);
  el("nativeLegend").replaceChildren();
  for (const cls of results.get(stage.id)?.class_stats || []) {
    const item = document.createElement("span");
    item.style.setProperty("--color", cls.color);
    item.textContent = cls.label;
    el("nativeLegend").append(item);
  }
}
el("stageTimeline").oninput = event => showStage(Number(event.target.value));
el("previousStage").onclick = () => showStage(activeIndex - 1);
el("nextStage").onclick = () => showStage(activeIndex + 1);
function resetInput() {
  job = null;
  original = null;
  results.clear();
  renderModel();
  el("stageOriginal").hidden = true;
  el("stageOriginal").removeAttribute("src");
  el("originalHint").hidden = false;
  el("imageSettings").textContent = "";
  status("設定已更新，執行時會使用新的影像與參數。");
}
for (const id of ["imageFile", "stageGsd", "stageCoeff"]) el(id).addEventListener("change", resetInput);

function makeCard(stage) {
  const card = document.createElement("article");
  card.className = "stage-card";
  const heading = document.createElement("h2");
  heading.textContent = modelNames[stage.model] + " · " + stage.label;
  const meta = document.createElement("small");
  meta.textContent = stage.version_note;
  if (stage.time_basis) {
    meta.textContent = "時間依據 · " + stage.time_basis + "\n" + stage.architecture + "\n" + stage.training_summary;
  }
  const state = document.createElement("p");
  state.className = "card-status";
  state.textContent = "等待推論";
  const header = document.createElement("div");
  header.className = "comparison-heading";
  const content = document.createElement("div");
  content.className = "comparison-heading-content";
  content.append(heading, meta);
  if (stage.common_validation_miou != null) {
    const metric = document.createElement("p");
    metric.className = "common-validation-score";
    const score = stage.common_validation_miou;
    metric.textContent = "共同驗證六類 mIoU · " + (typeof score === "number" ? score.toFixed(2) + "%" : score);
    metric.title = stage.common_validation_source || "";
    content.append(metric);
  }
  content.append(state);
  header.append(content);
  card.append(header);
  headingObserver.observe(content);
  if (stage.history_url && stage.history_url.startsWith("/static/training-records/")) {
    const link = document.createElement("a");
    link.className = "stage-history";
    link.href = stage.history_url;
    link.download = "";
    link.textContent = "原始訓練紀錄 CSV（" + stage.history_rows + " 筆）";
    content.append(link);
  }
  cards.set(stage.id, card);
  return card;
}
function showResult(stage, data) {
  const card = cards.get(stage.id);
  card.querySelector(".card-status").textContent = "推論完成 · " + format(data.elapsed_seconds) + " 秒";
  const preview = document.createElement("button");
  preview.type = "button";
  preview.className = "preview";
  preview.setAttribute("aria-label", "放大 " + modelNames[stage.model] + " " + stage.label + " 的原圖與辨識結果");
  const image = document.createElement("img");
  image.alt = stage.label + " 辨識結果";
  image.src = data[mode + "_url"];
  preview.append(image);
  preview.onclick = () => {
    el("dialogTitle").textContent = modelNames[stage.model] + " · " + stage.label;
    el("dialogCaption").textContent = mode === "mask" ? "分類遮罩" : "半透明疊圖";
    el("dialogOriginal").src = original;
    el("dialogResult").src = data[mode + "_url"];
    el("imageDialog").showModal();
  };
  const metrics = document.createElement("p");
  metrics.className = "numbers";
  metrics.textContent = "植被覆蓋 " + format(data.vegetation_pct) + "% · " + format(data.vegetation_area_m2) + " m² · 年度情境估值 " + format(data.carbon_sink_kg_co2e_per_year) + " kg CO₂e/年";
  const coverage = document.createElement("div");
  coverage.className = "coverage-grid";
  coverage.setAttribute("aria-label", "各類覆蓋比例");
  for (const cls of data.class_stats) {
    const item = document.createElement("div");
    item.className = "coverage-item";
    const swatch = document.createElement("div");
    swatch.className = "coverage-color";
    swatch.style.background = /^#[\da-f]{6}$/i.test(cls.color) ? cls.color : "#64748b";
    const name = document.createElement("span");
    name.className = "coverage-name";
    name.textContent = cls.label;
    const percentage = document.createElement("strong");
    percentage.textContent = format(cls.pct) + "% · " + format(cls.pixels) + " px · " + format(cls.area_m2) + " m²";
    item.append(swatch, name, percentage);
    coverage.append(item);
  }
  card.append(preview, metrics, coverage);
}
function renderModel() {
  stages = allStages.filter(stage => stage.model === family());
  // Keep supplied experimental order and place the deployed best checkpoint last.
  stages = ["unet", "pspnet"].includes(family()) ? stages.sort((a,b) => a.timeline_order - b.timeline_order) : [...stages.filter(stage => stage.version !== "best"), ...stages.filter(stage => stage.version === "best")];
  const available = stages.filter(stage => stage.enabled).length;
  el("familyInfo").textContent = modelNames[family()] + " · " + stages.length + " 個版本 · " + available + " 個可分析";
  el("stageTimeline").max = Math.max(0, stages.length - 1);
  el("stageTimeline").disabled = stages.length < 2;
  el("timelineLabels").replaceChildren();
  for (const card of cards.values()) headingObserver.unobserve(card.querySelector(".comparison-heading-content"));
  cards.clear();
  el("stageCards").replaceChildren();
  stages.forEach((stage,index) => {
    const label = document.createElement("button");
    label.type = "button";
    label.textContent = (stage.time_basis ? stage.time_basis + "\n" : "") + stage.label;
    label.title = stage.version_note;
    label.onclick = () => showStage(index);
    el("timelineLabels").append(label);
    const card = makeCard(stage);
    el("stageCards").append(card);
    if (results.has(stage.id)) showResult(stage, results.get(stage.id));
    else card.querySelector(".card-status").textContent = "等待分析，可先切換查看其他已完成版本。";
  });
  el("previousStage").disabled = true;
  el("nextStage").disabled = stages.length < 2;
  el("nativeLegend").replaceChildren();
  el("timelineCurrent").textContent = "目前沒有可分析的版本";
  showStage(0);
  selectionCount();
  status(stages.length ? "僅列出可分析版本。分析後可拖曳時間軸切換，切換模型沿用同一張影像與參數。" : "目前沒有可分析的版本，請確認權重檔後重新整理。", !stages.length);
}
el("stageModel").onchange = renderModel;
function setBusy(value) {
  busy = value;
  el("stageModel").disabled = value || !allStages.length;
  document.querySelectorAll(".controls input,.stage-picker button").forEach(input => input.disabled = value);
  selectionCount();
  el("runStages").textContent = value ? "正在逐階段推論…" : "分析全部版本／重試";
}
async function request(url, options) {
  const response = await fetch(url, options);
  let body;
  try {body = await response.json();} catch (_) {throw new Error("伺服器回應格式錯誤。");}
  if (!response.ok) throw new Error(body.message || "請求失敗");
  return body;
}
document.querySelectorAll("[data-mode]").forEach(button => button.onclick = () => {
  mode = button.dataset.mode;
  document.querySelectorAll("[data-mode]").forEach(other => other.setAttribute("aria-pressed", String(other === button)));
  for (const [id, data] of results) {
    const image = cards.get(id)?.querySelector(".preview img");
    if (image) image.src = data[mode + "_url"];
  }
});
el("closeDialog").onclick = () => el("imageDialog").close();
el("runStages").onclick = async () => {
  if (busy) return;
  const ids = selected();
  const gsd = Number(el("stageGsd").value), coefficient = Number(el("stageCoeff").value);
  const file = el("imageFile").files[0];
  if (!ids.length || !file || !Number.isFinite(gsd) || gsd <= 0 || el("stageCoeff").value === "" || !Number.isFinite(coefficient) || coefficient < 0) {
    status("請上傳影像並輸入正確的 GSD 與年度係數。", true); return;
  }
  if (file.size > 25*1024*1024) {status("影像上限為 25 MB。", true); return;}
  rememberSelection();
  setBusy(true);
  let failed = 0;
  try {
    if (!job) {
      const form = new FormData();
      form.append("image", file);
      form.append("gsd", gsd);
      form.append("coefficient", coefficient);
      status("正在讀取影像…");
      const uploaded = await request("/api/training-comparison/upload", {method:"POST", body:form});
      job = uploaded.job;
      original = uploaded.original_url;
      el("stageOriginal").src = original;
      el("stageOriginal").hidden = false;
      el("originalHint").hidden = true;
      el("imageSettings").textContent = "GSD " + format(uploaded.gsd) + " cm/px · 年度係數 " + format(uploaded.coefficient) + " kg CO₂e/m²/年";
    }
    const ordered = stages.filter(stage => ids.includes(stage.id));
    for (let index=0; index<ordered.length; index++) {
      const stage = ordered[index];
      if (results.has(stage.id)) continue;
      status("正在執行 " + (index+1) + " / " + ordered.length + " · " + stage.label + "。已完成結果可直接查看。");
      const state = cards.get(stage.id).querySelector(".card-status");
      state.textContent = "推論中…";
      try {
        const data = await request("/api/training-comparison/" + job + "/" + stage.id, {method:"POST"});
        results.set(stage.id, data);
        showResult(stage, data);
        showStage(activeIndex);
      } catch (error) {
        failed++;
        state.textContent = error.message;
        state.classList.add("error");
      }
    }
    status(failed ? "已保留完成的結果，" + failed + " 個階段失敗，可再次執行重試。" : modelNames[family()] + " 的 " + ordered.length + " 個階段已完成，可切換顯示或點圖放大。", failed>0);
  } catch (error) {status(error.message, true);}
  finally {setBusy(false);}
};
(async () => {
  try {
    const data = await request("/api/training-stages?model=all");
    allStages = data.stages.filter(stage => stage.enabled);
    const select = el("stageModel");
    for (const option of [...select.options]) {
      if (!allStages.some(stage => stage.model === option.value)) option.remove();
    }
    select.disabled = !allStages.length;
    renderModel();
  } catch (error) {status(error.message, true);}
})();

