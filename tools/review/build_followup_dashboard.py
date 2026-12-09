"""Build a self-contained offline research report from actual measured CSVs."""
import base64
import csv
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
REVIEW=ROOT/'final_review'
OUT=REVIEW/'13_followup_20261209/02_offline_dashboard'
OUT.mkdir(parents=True,exist_ok=True)


def rows(path):
    with path.open(encoding='utf-8-sig') as stream:return list(csv.DictReader(stream))


def img(path):return 'data:image/png;base64,'+base64.b64encode(path.read_bytes()).decode()


names={'unet':'U-Net Stage4 E8','deeplabv3plus':'DeepLabV3+ v4','pspnet':'PSPNet E46','segformer':'SegFormer Full E26'}
metrics=rows(REVIEW/'02_common_validation/common_validation_metrics.csv')
carbon={r['model']:r for r in rows(REVIEW/'03_gt_carbon_validation/gt_carbon_summary.csv')}
classes=rows(REVIEW/'02_common_validation/per_class_metrics.csv')
uncertainty=rows(REVIEW/'13_followup_20261209/01_uncertainty/paired_model_differences.csv')
records=[]
for row in metrics:
    key=row['model'];c=carbon[key]
    records.append(dict(id=key,name=names[key],miou=float(row['macro_iou'])*100,
        binary_iou=float(row['binary_vegetation_iou'])*100,coverage_mae=float(row['coverage_mae_pp']),
        area_mae=float(c['area_mae_m2']),scenario_mae=float(c['scenario_mae_kg_co2e_year']),
        total_relative_bias=float(c['dataset_relative_bias'])*100,
        classes=[dict(name=r['class_name'],iou=float(r['iou'])*100,gt_pixels=int(r['gt_pixels']),pred_pixels=int(r['pred_pixels'])) for r in classes if r['model']==key]))
pair=next(r for r in uncertainty if r['scheme']=='paired_department_year_proxy' and r['model_a']=='unet' and r['model_b']=='segformer' and r['metric']=='coverage_mae_difference_pp')
data=dict(models=records,pair=pair)
payload=json.dumps(data,ensure_ascii=False).replace('<','\\u003c')
case=img(REVIEW/'03_gt_carbon_validation/representative_gt_comparison.png')
interval=img(REVIEW/'13_followup_20261209/01_uncertainty/model_metric_uncertainty.png')
html='''<!doctype html><html lang="zh-Hant"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>plant2CO2｜研究驗證報表</title>
<style>
:root{--green:#15803d;--ink:#173f2b;--muted:#52665b;--paper:#f6f7f1;--line:#d7e1d6}*{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--ink);font-family:"Noto Sans TC","Microsoft JhengHei",sans-serif;line-height:1.65}.wrap{max-width:1160px;margin:auto;padding:36px 24px}header{border-bottom:2px solid var(--green);padding-bottom:24px}.eyebrow{letter-spacing:.14em;font-size:12px;color:var(--green)}h1{font-size:34px;line-height:1.35;margin:12px 0}h2{font-size:23px;margin:0 0 12px}h3{font-size:17px}p{margin:8px 0}.scope{background:#fff4d8;border-left:4px solid #b7791f;padding:14px 18px}.grid{display:grid;grid-template-columns:1fr 1fr;gap:22px}section{margin-top:24px;background:white;padding:24px;border:1px solid var(--line);border-radius:12px}select{padding:9px;border:1px solid var(--line);border-radius:6px;background:white;color:var(--ink);font-size:15px}label{display:inline-block;margin:0 12px 12px 0}.kpis{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}.kpi{background:#f0f7ee;padding:14px}.kpi strong{display:block;font-size:25px}.kpi span{font-size:13px;color:var(--muted)}table{width:100%;border-collapse:collapse;font-size:14px}th,td{text-align:left;border-bottom:1px solid var(--line);padding:10px 6px}th{background:#f0f7ee}svg{display:block;width:100%;height:auto}img{width:100%;height:auto}.small{font-size:13px;color:var(--muted)}.tag{display:inline-block;padding:2px 9px;border-radius:12px;background:#edf6eb;font-size:12px}.overflow{overflow:auto}footer{padding:26px 0;font-size:13px;color:var(--muted)}@media(max-width:750px){.grid{grid-template-columns:1fr}.kpis{grid-template-columns:1fr}h1{font-size:27px}.wrap{padding:20px 14px}}@media print{body{background:white}.wrap{max-width:none}section{break-inside:avoid}select{border:0}}
</style></head><body><main class="wrap"><header><div class="eyebrow">PLANT2CO2 / RESEARCH EVIDENCE</div><h1>植被提取技術與影像來源分析建立碳匯系統</h1><p>共同驗證、GT面積誤差與年度情境估值｜可離線開啟的互動報表</p><span class="tag">200張固定影像</span> <span class="tag">195張有效GT</span> <span class="tag">43,430,852有效像素</span> <span class="tag">CPU FP32 新推論</span></header>
<section class="scope"><strong>這份報表能證明什麼？</strong><p>比較四份指定權重在同一批GT有效範圍的分類、覆蓋率及面積誤差。資料曾用於PSPNet選模，不能稱獨立Test或統一訓練的架構排名。DeepLab為回收的<strong>v4</strong>，不能標成v5。</p><p>年度數值採<strong>假設係數 r=0.400</strong>，20 cm/px依資料來源聲明作受控尺度前提；缺原始GeoTIFF地理轉換與現地碳庫量測。GT情境估值也不是實際碳匯或可認證碳權。</p></section>
<section><h2>同一批資料，分開比較分類與面積</h2><label for="metric">比較指標 <select id="metric"><option value="miou">六類 mIoU (%)，較高較好</option><option value="coverage_mae">覆蓋率 MAE（百分點），較低較好</option><option value="area_mae">植被面積 MAE (m²)，較低較好</option><option value="scenario_mae">假設年度情境估值 MAE (kg CO2e/年)</option></select></label><div id="metricChart" role="img" aria-label="四份指定權重比較圖"></div><p id="metricExplanation" class="small"></p></section>
<section><h2>逐模型與逐類結果</h2><label for="model">選擇權重 <select id="model"><option value="unet">U-Net Stage4 E8</option><option value="deeplabv3plus">DeepLabV3+ v4</option><option value="pspnet">PSPNet E46</option><option value="segformer">SegFormer Full E26</option></select></label><div class="kpis"><div class="kpi"><span>六類 mIoU</span><strong id="selectedMiou"></strong></div><div class="kpi"><span>覆蓋率 MAE（百分點）</span><strong id="selectedMae"></strong></div><div class="kpi"><span>總植被面積相對偏差</span><strong id="selectedBias"></strong></div></div><div class="overflow"><table><thead><tr><th>類別</th><th>IoU (%)</th><th>GT像素</th><th>預測像素（GT有效區）</th></tr></thead><tbody id="classRows"></tbody></table></div><p class="small">總量偏差可能互相抵銷，不能替代逐張MAE；裸地與其他非植被不計入植被面積。</p></section>
<section><h2>非常接近的MAE，足以排出高下嗎？</h2><p id="uncertaintyText"></p><img src="__INTERVAL__" alt="逐圖與來源群組成對bootstrap區間"><p class="small">各5,000次重抽樣，seed=20261209。群組以檔名D編號＋年份作代理，共8群；不是已證明獨立的地塊。區間是固定共同驗證資料的條件式分析，不能推廣為所有法國或臺灣場景的效能保證。重抽樣比例不是p值，未宣稱兩模型統計等效。</p></section>
<section><h2>真實原圖、GT與四模型輸出</h2><img src="__CASE__" alt="相同真實原圖、GT與四個指定權重的分割結果"><p class="small">按GT支持類別數及檔名選例，未依預測表現挑選。灰色GT Ignore區域在所有模型計分時一致排除。</p></section>
<div class="grid"><section><h2>計算方式與係數限制</h2><p><strong>A = N × (GSD_cm / 100)²</strong></p><p><strong>C_scenario = A × r</strong></p><p>目前是四類植被面積加總後乘同一個管理情境係數；不是替每種植物指定相同的實際固碳能力。固定r時，估值MAE只是面積MAE按r縮放，不是額外的碳匯準確性證據。</p><p class="small">土地管理與土壤碳匯來源、假設中點及適用限制已列於原交付的05_carbon_sources。</p></section><section><h2>尚未完成的驗證</h2><p>SegFormer E26的1,275張獨立Test仍缺原始影像、GT及完整train/val/test清單。新找到的Epoch4／50張資料不能替代。</p><p>未取得GPU環境，CPU效率不能代表RTX3070Ti。程式HTTP測試與DOM模擬已通過，真瀏覽器操作仍受執行檔缺失限制。</p><p class="small">本報表呈現已產生的研究資料，不會代替模型進行新的圖片分析。</p></section></div>
<footer>資料來源：前輪reinference_selected與本輪成對bootstrap CSV。所有模型與資料版本保留，不覆寫原始研究檔案。FLAIR資料歸屬與授權見原交付00_inventory/FLAIR_SOURCE_AND_LICENSE.txt。</footer>
</main><script id="reviewData" type="application/json">__DATA__</script><script>
"use strict";
const data=JSON.parse(document.getElementById('reviewData').textContent);
const labels={miou:['六類mIoU (%)','分類品質；各類等權平均，不等於面積誤差。'],coverage_mae:['覆蓋率MAE（百分點）','195張有效影像等權平均，較低較好。'],area_mae:['植被面積MAE (m²)','20 cm/px受控尺度前提；逐張絕對誤差平均，較低較好。'],scenario_mae:['假設年度情境值MAE (kg CO2e/年)','固定假設r=0.400；非現地實測碳匯誤差。']};
const esc=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
function chart(){const key=document.getElementById('metric').value;const maximum=Math.max(...data.models.map(m=>m[key]));let svg='<svg viewBox="0 0 960 248" xmlns="http://www.w3.org/2000/svg">';data.models.forEach((model,i)=>{const y=15+i*55;const width=model[key]/maximum*590;svg+='<text x="0" y="'+(y+22)+'" fill="#173f2b" font-size="16">'+esc(model.name)+'</text><rect x="235" y="'+y+'" width="'+width+'" height="33" rx="3" fill="#15803d"/><text x="'+(245+width)+'" y="'+(y+23)+'" fill="#173f2b" font-size="16">'+model[key].toFixed(4)+'</text>';});document.getElementById('metricChart').innerHTML=svg+'</svg>';document.getElementById('metricExplanation').textContent=labels[key][1];}
function model(){const chosen=data.models.find(m=>m.id===document.getElementById('model').value);document.getElementById('selectedMiou').textContent=chosen.miou.toFixed(4)+'%';document.getElementById('selectedMae').textContent=chosen.coverage_mae.toFixed(4);document.getElementById('selectedBias').textContent=chosen.total_relative_bias.toFixed(4)+'%';document.getElementById('classRows').innerHTML=chosen.classes.map(c=>'<tr><td>'+esc(c.name)+'</td><td>'+c.iou.toFixed(2)+'</td><td>'+c.gt_pixels.toLocaleString('en-US')+'</td><td>'+c.pred_pixels.toLocaleString('en-US')+'</td></tr>').join('');}
const pair=data.pair;document.getElementById('uncertaintyText').textContent='U-Net減SegFormer的覆蓋率MAE差為 '+Number(pair.point_a_minus_b).toFixed(6)+' 個百分點；來源群組重抽樣的95%條件式區間為 ['+Number(pair.percentile_low).toFixed(4)+', '+Number(pair.percentile_high).toFixed(4)+']。區間包含0，這份資料不足以支持只憑這個微小差距就宣稱U-Net的覆蓋率誤差較低。';
document.getElementById('metric').onchange=chart;document.getElementById('model').onchange=model;chart();model();
</script></body></html>'''
html=html.replace('__CASE__',case).replace('__INTERVAL__',interval).replace('__DATA__',payload)
path=OUT/'plant2CO2_research_dashboard.html';path.write_text(html,encoding='utf-8')
(OUT/'dashboard_data.json').write_text(json.dumps(data,ensure_ascii=False,indent=2))
(OUT/'provenance.json').write_text(json.dumps(dict(source_run='final_review/02_common_validation/reinference_selected',
    source_metrics_sha256=hashlib.sha256((REVIEW/'02_common_validation/common_validation_metrics.csv').read_bytes()).hexdigest(),
    models=list(names),is_model_inference_service=False,is_offline_measured_data_report=True),indent=2))
print(path,path.stat().st_size)
