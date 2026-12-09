"use strict";
const $ = id => document.getElementById(id);
const models = [
  {id:"deeplabv3plus", name:"DeepLabV3+"},
  {id:"unet", name:"U-Net"},
  {id:"pspnet", name:"PSPNet"},
  {id:"segformer", name:"SegFormer"}
];
const results = new Map();
const cards = new Map();
const availableVersions = new Map();
const activeModels = () => models.filter(model => availableVersions.get(model.id)?.length);
const selectedVersions = new Map(models.map(model => [model.id, "best"]));
const resultCache = new Map();
const urls = {original:null, mask:null, overlay:null};
let currentFile = null;
let busy = false;
let loading = false;
let selectionId = 0;
let focusId = 0;
let compareMode = "mask";
let focusedModel = "deeplabv3plus";
let analysisKey = null;
let literatureRevision = 0;
const number = n => n == null ? "待確認" : Number(n).toLocaleString("zh-TW", {maximumFractionDigits:2});
const percent = n => number(n) + "%";
const imageUrl = data => compareMode === "mask" ? data.mask_url : data.overlay_url;
const feedback = (message, error=false) => {
  $("feedback").textContent = message;
  $("feedback").style.color = error ? "var(--red)" : "var(--muted)";
};
const colorOf = value => /^#[0-9a-f]{6}$/i.test(value) ? value : "#64748b";

function buildCards() {
  $("fourModelGrid").replaceChildren();
  cards.clear();
  const active = activeModels();
  const focusSelect = $("focusModelSelect");
  focusSelect.replaceChildren();
  for (const model of active) {
    const option = document.createElement("option");
    option.value = model.id;
    option.textContent = model.name;
    focusSelect.append(option);
  }
  if (!active.some(model => model.id === focusedModel)) focusedModel = active[0]?.id || null;
  focusSelect.value = focusedModel || "";
  focusSelect.disabled = !active.length;
  $("analyze").disabled = busy || loading || !currentFile || !active.length;
  for (const model of active) {
    const card = document.createElement("article");
    card.className = "model-result";
    const heading = document.createElement("h4");
    heading.textContent = model.name;
    const stageField = document.createElement("label");
    stageField.className = "stage-field";
    stageField.textContent = model.name + " 訓練階段";
    const stageSelect = document.createElement("select");
    stageSelect.id = model.id + "Version";
    const options = availableVersions.get(model.id);
    if (!options.some(entry => entry.id === selectedVersions.get(model.id))) {
      selectedVersions.set(model.id, (options.find(entry => entry.id === "best") || options[0]).id);
    }
    for (const entry of options) {
      const option = document.createElement("option");
      option.value = entry.id;
      option.textContent = entry.label;
      option.disabled = !entry.enabled;
      option.title = entry.note || "";
      stageSelect.append(option);
    }
    stageSelect.value = selectedVersions.get(model.id);
    stageSelect.onchange = () => {
      selectedVersions.set(model.id, stageSelect.value);
      results.delete(model.id);
      const cached = resultCache.get(model.id + "/" + stageSelect.value + "/" + analysisKey);
      if (cached) results.set(model.id, cached);
      buildCards();
      for (const item of models) if (results.has(item.id)) renderResult(item, results.get(item.id));
      focusModel();
      feedback("已切換 " + model.name + " 的訓練階段，可按卡片上的「分析此階段」。");
    };
    stageField.append(stageSelect);
    const runVersion = document.createElement("button");
    runVersion.type = "button";
    runVersion.className = "run-version";
    runVersion.textContent = "分析此階段";
    runVersion.disabled = !currentFile || busy;
    runVersion.onclick = () => {focusedModel = model.id; focusModel(); runModels([model]);};
    const version = document.createElement("p");
    version.className = "version";
    version.textContent = options.find(entry => entry.id === selectedVersions.get(model.id))?.label || "尚未選擇訓練階段";
    const state = document.createElement("p");
    state.className = "state";
    state.textContent = "等待影像分析";
    const image = document.createElement("img");
    image.className = "thumb";
    image.alt = model.name + " 辨識結果";
    image.hidden = true;
    const waiting = document.createElement("div");
    waiting.className = "waiting";
    waiting.textContent = "尚未分析";
    const metrics = document.createElement("p");
    metrics.className = "metrics-line";
    const bar = document.createElement("div");
    bar.className = "class-coverage";
    const detail = document.createElement("details");
    const summary = document.createElement("summary");
    summary.textContent = "分類比例／權重";
    const classes = document.createElement("div");
    const evidence = document.createElement("div");
    const chosen = options.find(entry => entry.id === selectedVersions.get(model.id));
    if (chosen && chosen.note) {
      const note = document.createElement("p");
      note.textContent = chosen.note;
      evidence.append(note);
    }
    if (chosen && chosen.history_url && chosen.history_url.startsWith("/static/training-records/")) {
      const link = document.createElement("a");
      link.href = chosen.history_url;
      link.download = "";
      link.textContent = "下載原始訓練紀錄 CSV（" + chosen.history_rows + " 筆）";
      evidence.append(link);
    }
    detail.append(summary, version, evidence, classes);
    const view = document.createElement("button");
    view.type = "button";
    view.className = "view-model";
    view.textContent = "放大檢視／框選量測";
    view.disabled = true;
    const open = () => {
      focusedModel = model.id;
      focusModel();
      location.hash = "workspace";
    };
    view.onclick = open;
    image.onclick = open;
    card.append(heading, stageField, runVersion, state, image, waiting, metrics, bar, detail, view);
    $("fourModelGrid").append(card);
    cards.set(model.id, {card, version, state, image, waiting, metrics, bar, classes, view, stageSelect, runVersion});
  }
}

function renderResult(model, data) {
  const card = cards.get(model.id);
  card.state.classList.remove("error");
  card.state.textContent = "分析完成 · " + number(data.inference_time) + " s";
  card.version.textContent = (data.version_label || "") + " · " + (data.checkpoint_filename || "網站目前設定的最佳權重");
  card.image.src = imageUrl(data);
  card.image.hidden = false;
  card.waiting.hidden = true;
  card.metrics.textContent = "植被覆蓋 " + percent(data.vegetation_pct) + " · 面積 " + number(data.vegetation_area_m2) + " m²\n" + literatureUI.summary(data);
  card.bar.replaceChildren();
  card.classes.replaceChildren();
  for (const cls of data.class_stats) {
    const segment = document.createElement("span");
    segment.style.width = cls.pct + "%";
    segment.style.background = colorOf(cls.color);
    segment.title = cls.label + " " + percent(cls.pct);
    card.bar.append(segment);
    const line = document.createElement("div");
    line.textContent = cls.label + " · " + percent(cls.pct);
    card.classes.append(line);
  }
  literatureUI.mini(card.card,data);
  card.view.disabled = false;
}

function updateSlider() {
  const value = Number($("compareRange").value);
  $("compareTop").style.clipPath = "inset(0 " + (100-value) + "% 0 0)";
  $("compareDivider").style.left = value + "%";
}
function updateImages() {
  for (const [id, data] of results) cards.get(id).image.src = imageUrl(data);
  const data = results.get(focusedModel);
  if (data) $("resultImg").src = imageUrl(data);
  else $("resultImg").removeAttribute("src");
  $("leftLabel").textContent = compareMode.toUpperCase();
  $("compareControlLabel").textContent = compareMode.toUpperCase();
}

$("focusModelSelect").onchange = () => {
  focusedModel = $("focusModelSelect").value;
  focusModel();
};
async function focusModel() {
  const revision = ++focusId;
  const id = focusedModel;
  const model = models.find(m => m.id === id);
  if (!model) {
    region.reset();
    $("focusedName").textContent = "目前沒有可分析的模型";
    $("focusedVersion").textContent = "";
    $("focusModelHint").textContent = "請確認模型權重後重新整理。";
    $("resultImg").removeAttribute("src");
    return;
  }
  $("focusedName").textContent = model.name;
  $("focusModelSelect").value = id;
  for (const [key, card] of cards) card.card.classList.toggle("active-detail", key === id);
  region.reset();
  const data = results.get(id);
  $("focusModelHint").textContent = data ? "顯示此模型的分析與量測結果" : "此模型尚未完成分析，請先執行模型分析。";
  $("focusedVersion").textContent = data ? data.version_label : "所選階段尚未完成此影像分析";
  updateImages();
  $("dynamicClasses").replaceChildren();
  if (!data) {
    for (const metric of ["vegRate","vegArea","carbon","time","miou","modelName","encoderName"]) $(metric).textContent = "—";
    $("classesInfo").textContent = "—";
    $("note").textContent = model.name + " 尚未完成此次影像分析。";
    literatureUI.show(null);
    return;
  }
  $("vegRate").textContent = percent(data.vegetation_pct);
  $("vegArea").textContent = number(data.vegetation_area_m2) + " m²";
  $("carbon").textContent = "依類別分項";
  literatureUI.show(data);
  $("time").textContent = number(data.inference_time) + " s";
  $("modelName").textContent = data.model;
  $("encoderName").textContent = data.encoder;
  $("classesInfo").textContent = data.num_classes + " Classes";
  $("miou").textContent = data.validation_miou == null ? "未提供" : percent(data.validation_miou * 100);
  $("note").textContent = "權重 " + (data.checkpoint_filename || model.name) + "。驗證指標取自 checkpoint 紀錄，各實驗資料與選模規則可能不同。";
  for (const cls of data.class_stats) {
    const row = document.createElement("div");
    row.className = "bar";
    const head = document.createElement("div");
    head.className = "barhead";
    const name = document.createElement("b");
    name.textContent = cls.id + " · " + cls.label;
    const value = document.createElement("span");
    value.textContent = percent(cls.pct);
    head.append(name, value);
    const track = document.createElement("div");
    track.className = "track";
    const fill = document.createElement("div");
    fill.className = "fill";
    fill.style.background = colorOf(cls.color);
    fill.style.width = cls.pct + "%";
    track.append(fill);
    row.append(head, track);
    $("dynamicClasses").append(row);
  }
  try {
    await region.load(data);
  } catch (error) {
    if (revision === focusId) {
      region.reset();
      $("regionResult").textContent = "此模型的選區遮罩讀取失敗，請重新選取模型重試。";
    }
  }
}

async function load(file) {
  if (busy || loading) return;
  if (file.size > 25*1024*1024) {feedback("影像上限為 25 MB。",true); return;}
  const revision = ++selectionId;
  const displayName = file.name;
  loading = true;
  $("analyze").disabled = true;
  try {
    if (/\.tiff?$/i.test(file.name)) {
      feedback("正在讀取 TIFF 影像…");
      const body = new FormData();
      body.append("image", file);
      const response = await fetch("/api/tiff-preview", {method:"POST", body});
      if (!response.ok) throw new Error((await response.json()).message);
      file = new File([await response.blob()], file.name.replace(/\.tiff?$/i,".png"), {type:"image/png"});
    }
    if (revision !== selectionId) return;
    if (!/\.(png|jpe?g)$/i.test(file.name)) throw new Error("支援 JPG、PNG、TIF、TIFF。");
    if (urls.original) URL.revokeObjectURL(urls.original);
    currentFile = file;
    urls.original = URL.createObjectURL(file);
    $("originalImg").src = urls.original;
    $("overviewOriginal").src = urls.original;
    $("overviewOriginal").hidden = false;
    $("empty").classList.add("hidden");
    $("uploadLabel").textContent = "已選取：" + displayName;
    $("meta").textContent = "FILE / " + displayName;
    ++literatureRevision;literatureUI.reset();
    results.clear();
    analysisKey = null;
    resultCache.clear();
    buildCards();
    await focusModel();
    $("mode").value = "等待模型分析";
    feedback("影像已載入，填入 GSD 後即可執行可用模型分析。");
  } catch (error) {feedback(error.message,true);}
  finally {loading = false; $("analyze").disabled = !currentFile || !activeModels().length;}
}

$("drop").onclick = () => {if (!busy && !loading) $("file").click();};
$("drop").onkeydown = event => {if (event.key === "Enter" || event.key === " ") {event.preventDefault(); $("drop").click();}};
$("drop").ondragover = event => {event.preventDefault(); $("drop").classList.add("dragover");};
$("drop").ondragleave = () => $("drop").classList.remove("dragover");
$("drop").ondrop = event => {event.preventDefault(); $("drop").classList.remove("dragover"); if (event.dataTransfer.files[0]) load(event.dataTransfer.files[0]);};
$("file").onchange = () => {if ($("file").files[0]) load($("file").files[0]);};
$("compareRange").oninput = updateSlider;
document.querySelectorAll(".compare-btn").forEach(button => button.onclick = () => {
  compareMode = button.dataset.compare;
  document.querySelectorAll(".compare-btn").forEach(other => {
    other.classList.toggle("active",other===button);
    other.setAttribute("aria-pressed",String(other===button));
  });
  updateImages();
});
async function runModels(requestedModels) {
  if (!currentFile || busy || loading) return;
  requestedModels = requestedModels.filter(model => availableVersions.get(model.id)?.length);
  if (!requestedModels.length) return;
  const gsd = Number($("gsd").value);
  if (!Number.isFinite(gsd) || gsd<=0) {
    feedback("請輸入有依據、且大於零的GSD。",true); return;
  }
  const key = gsd + "/" + JSON.stringify(literatureUI.conditions());
  if (analysisKey !== key) {results.clear(); buildCards(); await focusModel();}
  analysisKey = key;
  busy = true;
  literatureUI.lock(true);
  for (const id of ["analyze","reset","file","gsd"]) $(id).disabled = true;
  for (const card of cards.values()) {card.stageSelect.disabled = true; card.runVersion.disabled = true;}
  $("progress").classList.remove("hidden");
  $("progressFill").style.width = "0%";
  let failures = 0;
  try {
    for (let index=0; index<requestedModels.length; index++) {
      const model = requestedModels[index];
      const selectedVersion = selectedVersions.get(model.id);
      const cacheKey = model.id + "/" + selectedVersion + "/" + key;
      if (resultCache.has(cacheKey)) {
        results.set(model.id, resultCache.get(cacheKey));
        renderResult(model, results.get(model.id));
        if (focusedModel === model.id) await focusModel();
      } else {
        const card = cards.get(model.id);
        card.state.classList.remove("error");
        card.state.textContent = "模型推論中…";
        $("mode").value = (index+1) + " / " + requestedModels.length + " · " + model.name;
        feedback("正在分析 " + model.name + " 的所選階段，已完成的結果可直接查看。");
        const fd = new FormData();
        fd.append("image",currentFile);
        fd.append("model",model.id);
        fd.append("version",selectedVersion);
        fd.append("gsd",String(gsd));
        fd.append("site_conditions",JSON.stringify(literatureUI.conditions()));
        try {
          const response = await fetch("/api/analyze", {method:"POST", body:fd});
          const data = await response.json();
          if (!response.ok || !data.success) throw new Error(data.message || "推論失敗");
          results.set(model.id,data);
          resultCache.set(cacheKey,data);
          renderResult(model,data);
          if (focusedModel === model.id) await focusModel();
        } catch (error) {
          failures++;
          card.state.textContent = "分析失敗，可再次執行重試。";
          card.state.classList.add("error");
          card.waiting.textContent = error.message;
        }
      }
      $("progressFill").style.width = ((index+1)*100/requestedModels.length) + "%";
    }
    $("mode").value = results.size + " / " + activeModels().length + " 個模型完成";
    feedback(failures ? "已保留完成的結果，可重試失敗模型。" : "所選模型分析完成。點選結果可在上方主視覺查看與框選量測。", failures>0);
  } finally {
    busy = false;
    literatureUI.lock(false);
    for (const id of ["analyze","reset","file","gsd"]) $(id).disabled = false;
    for (const card of cards.values()) {card.stageSelect.disabled = false; card.runVersion.disabled = false;}
    $("analyze").disabled = !currentFile || !activeModels().length;
    $("progress").classList.add("hidden");
  }
}
$("analyze").onclick = () => runModels(activeModels());

$("reset").onclick = () => {
  if (busy) return;
  ++literatureRevision;literatureUI.reset();
  ++selectionId;
  if (urls.original) URL.revokeObjectURL(urls.original);
  currentFile = null;
  urls.original = null;
  results.clear();
  resultCache.clear();
  analysisKey = null;
  $("file").value = "";
  for (const id of ["originalImg","overviewOriginal","resultImg"]) $(id).removeAttribute("src");
  $("overviewOriginal").hidden = true;
  $("empty").classList.remove("hidden");
  $("uploadLabel").textContent = "拖曳影像，或點擊選擇";
  $("meta").textContent = "FILE / NO IMAGE SELECTED";
  $("mode").value = "等待模型分析";
  $("analyze").disabled = true;
  $("compareRange").value = 50;
  updateSlider();
  buildCards();
  focusModel();
  feedback("");
};
buildCards();
updateSlider();
focusModel();

(async () => {
  try {
    const response = await fetch("/api/model-versions");
    if (!response.ok) throw new Error("訓練階段選單讀取失敗，請重新整理。");
    const data = await response.json();
    for (const model of models) availableVersions.set(model.id, data.versions.filter(row => row.model === model.id && row.enabled));
    buildCards();
    await focusModel();
    if (!activeModels().length) feedback("目前沒有可分析的模型，請確認權重檔後重新整理。", true);
    for (const model of activeModels()) if (results.has(model.id)) renderResult(model, results.get(model.id));
  } catch (error) {feedback(error.message,true);}
})();



literatureUI.onChange=async()=>{if(busy)return;const revision=++literatureRevision,site=literatureUI.conditions(),scale=Number($("gsd").value);resultCache.clear();for(const [id,data] of results){data.literature_analysis=null;data.vegetation_area_m2=null;renderResult(models.find(m=>m.id===id),data);}literatureUI.show(null);for(const [id,data] of results){try{const analysis=await literatureUI.recalc(data,null,site,scale);if(revision!==literatureRevision)return;data.literature_analysis=analysis;data.vegetation_area_m2=analysis.vegetation_area_m2;data.gsd_cm_per_pixel=scale;renderResult(models.find(m=>m.id===id),data);}catch(e){if(revision!==literatureRevision)return;feedback(e.message,true);}}if(revision===literatureRevision)await focusModel();};
$("gsd").addEventListener('change',()=>literatureUI.onChange());
