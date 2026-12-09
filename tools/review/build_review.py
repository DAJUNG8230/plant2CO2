"""Reproducible evidence inventory, arithmetic audits and labelled analytical figures."""
import ast
import csv
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'final_review'
sys.path.insert(0, str(ROOT/'web'))
from carbon_calculation import SCENARIOS, calculate_scenario

DIRS = ['00_inventory','01_model_mapping','02_common_validation','03_gt_carbon_validation',
        '04_independent_test','05_carbon_sources','06_sensitivity_analysis','07_benchmark',
        '08_training_comparison','09_system_architecture','10_website_tests','11_presentation_figures','12_final_report']
for folder in DIRS:
    (OUT/folder).mkdir(parents=True, exist_ok=True)


def md(path, text):
    (OUT/path).write_text(text.strip()+'\n', encoding='utf8')


def csv_out(path, rows):
    with (OUT/path).open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def assignment(path, name):
    tree = ast.parse((ROOT/path).read_text(encoding='utf-8-sig'))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t,ast.Name) and t.id == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise ValueError(name)


def figure(path, title, xlabel='', ylabel=''):
    plt.title(title, fontsize=13, pad=14)
    plt.xlabel(xlabel); plt.ylabel(ylabel)
    plt.grid(axis='y', alpha=.15)
    plt.tight_layout()
    plt.savefig(OUT/path, dpi=300, facecolor='white')
    plt.close()


font = Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
if font.exists():
    font_manager.fontManager.addfont(str(font))
    plt.rcParams['font.family'] = font_manager.FontProperties(fname=str(font)).get_name()
plt.rcParams.update({'axes.unicode_minus':False,'figure.figsize':(9,5),'axes.spines.top':False,'axes.spines.right':False})
names_zh = ['裸地','其他非植被','草本','灌木','樹木','栽培植被']
names_en = ['Bare Soil','Other Non-Veg','Herbaceous','Shrub','Trees','Cultivated']
colors = ['#9A6740','#64748B','#84CC16','#16A34A','#15803D','#EAB308']
source_files = sorted(p for p in ROOT.rglob('*') if p.is_file() and '.git' not in p.parts and '__pycache__' not in p.parts and 'final_review' not in p.parts)
inventory = []
for p in source_files:
    rel = p.relative_to(ROOT)
    kind = 'checkpoint' if p.suffix in ('.pth','.pt','.ckpt','.safetensors') else 'source/config/log'
    inventory.append(dict(path=str(p.resolve()), relative_path=str(rel), bytes=p.stat().st_size,
                          sha256=hashlib.sha256(p.read_bytes()).hexdigest(), kind=kind,
                          status='present; execution depends on runtime/data' if p.suffix=='.py' else 'present'))
csv_out('00_inventory/files.csv',inventory)
catalog = json.loads((ROOT/'models/catalog.json').read_text())
version_rows = []
for row in catalog:
    declared = row.get('num_classes')
    if declared is None:
        declared = 6 if row.get('format') in ('smp','unet_full_checkpoint','pspnet_raw_resize','segformer_v3','segformer_official') else 'unknown'
    path = ROOT/row['path'] if row.get('path') else None
    version_rows.append(dict(model=row['model'],version=row['id'],label=row['label'],
        declared_classes=declared, class_definition_source='catalog or loader; not checkpoint inspection',
        class_names=json.dumps(row.get('class_names',names_en if declared==6 else []),ensure_ascii=False),
        format=row.get('format'),enabled=row['enabled'],configured_path=row.get('path','deployed resolver'),
        checkpoint_file_present=bool(path and path.is_file()),sha256_recorded=row.get('sha256',''),
        actual_checkpoint_verified=False,note=row.get('note','')))
csv_out('01_model_mapping/model_versions.csv',version_rows)
full = assignment('training/deeplab/data_preparation/prepare_flair_6class.py','FLAIR_TO_6')
paper = assignment('training/deeplab/data_preparation/prepare_flair_paper.py','FLAIR_TO_6')
raw_names = ['undefined','building','pervious surface','impervious surface','bare soil','water','coniferous','deciduous','brushwood','vineyard','herbaceous vegetation','agricultural land','plowed land','swimming pool','snow','clear cut','mixed','ligneous','greenhouse','other']
mapping=[]
for k,name in enumerate(raw_names):
    for revision,lut in [('v5_unet_aligned',full),('paper_common_validation',paper)]:
        target=lut.get(k,255)
        mapping.append(dict(source='FLAIR original 19-class values',raw_id=k,raw_name=name,
                            official_challenge_id=min(k,13) if k else 'undefined',revision=revision,
                            target_id=target,target_zh=names_zh[target] if target<6 else 'Ignore',
                            target_en=names_en[target] if target<6 else 'Ignore',
                            color=colors[target] if target<6 else '#505050'))
for label,target in assignment('training/deeplab/data_preparation/prepare_dataset.py','CLASS_MAP').items():
    mapping.append(dict(source='Label Studio CLASS_MAP',raw_id=label,raw_name=label,official_challenge_id='',revision='prepare_dataset.py',target_id=target,target_zh=names_zh[target],target_en=names_en[target],color=colors[target]))
csv_out('01_model_mapping/class_mapping.csv',mapping)
diffs=[k for k in range(20) if full.get(k,255)!=paper.get(k,255)]
md('01_model_mapping/class_mapping.md',f'''# 六類標籤稽核

本次讀取程式定義，不代表已檢查缺失權重內的標籤。
最終 ID 0..5：{'、'.join(names_zh)}；植被 ID 2,3,4,5；Ignore=255。
顯示顏色來自 web/inference.py；舊評估圖 PALETTE 不同，顏色不能用來推定 ID。

## 關鍵差異

- `prepare_flair_6class.py` 的 U-Net aligned LUT 與 `prepare_flair_paper.py` / 共同評估 LUT 在原始 ID {diffs} 不一致。
- U-Net aligned：2、12、15 → 裸地；14 → 其他非植被；16 → 樹木；17 → 灌木。
- paper/common：上述六個原始 ID → 255。共同驗證數量與有效像素必須依明確 LUT 重新核對。
- 官方 FLAIR 原始值為 1..19；挑戰 13 類版本把大於 12 的值合併為 13。若只剩挑戰版標籤，不能再將 ID13 當成原始 swimming pool 還原，須取得真正原始 19 類標註。
- Label Studio 的現有轉換程式只明確映射草地→2、裸地→0；其餘標註名稱未在 CLASS_MAP 中。不能宣稱自建資料具有完整六類標註。
- 歷史 PSPNet 七類把針葉樹／闊葉樹分開，合成六類時需合併 ID4/5→樹木、ID6→栽培植被；不能直接用同一個數字 ID。
- SemanticDrone 四類及 AA 六類有另一套語意與植被集合，僅能按已驗證映射比較；不可直接當作最終六類。
- DeepLab 五類歷史 checkpoint、原始分類表與訓練紀錄本環境缺件，無法證實灌木當時被合併到哪一類。六類現行 loader 不能證明五類歷史版本。
- 訓練程式與 SegFormer metadata 皆宣告 Ignore=255；實際遮罩仍未檢查。
- 各模型資料量不同：存在 domain 分割、兩套 LUT、自建資料取樣比例（train.py 30%、train_paper.py 15%）及跨來源分支，但缺 manifest，不能把這些設定當成所有筆數差異的已證原因。

## 類別範例狀態

`six_class_examples.png` 未生成：缺原始航空影像及 GT。上游 SegFormer examples 明確為合成圖，不能冒充真實資料集範例。
''')
fig,ax=plt.subplots(figsize=(10,3.3))
for k in range(6):
    ax.barh(5-k,1,color=colors[k]);ax.text(.03,5-k,f'{k}  {names_zh[k]} / {names_en[k]}   {colors[k]}',va='center',color='white' if k in (0,1,3,4) else '#173F2B',fontsize=12)
ax.set_axis_off();figure('01_model_mapping/class_color_mapping.png','網站最終六類與實際程式色票')

baseline={'U-Net':62.23,'DeepLabV3+':46.28,'PSPNet':62.41,'SegFormer':56.81}
paper_summary={'U-Net':62.24,'DeepLabV3+':62.35,'PSPNet':62.42,'SegFormer':56.81}
paper_iou={'U-Net':[31.28,88.25,57.01,32.79,82.62,81.46], 'DeepLabV3+':[13.40,86.40,47.65,33.88,83.34,12.99],
           'PSPNet':[57.26,82.97,50.22,28.38,80.29,75.38], 'SegFormer':[69.19,89.73,37.28,42.45,84.68,17.55]}
reconciliation=[]
for model,values in paper_iou.items():
    avg=float(np.mean(values))
    reconciliation.append(dict(model=model,old_slide_miou=baseline[model],thesis_table_4_25_miou=paper_summary[model],
        arithmetic_mean_table_4_26_iou=avg,difference_pp=paper_summary[model]-avg,
        source='user thesis PDF physical p68, tables 4.25/4.26; old slide supplied in task',
        status='internal arithmetic conflict' if abs(paper_summary[model]-avg)>.011 else 'consistent within rounded-input tolerance',
        is_new_model_evaluation=False))
csv_out('02_common_validation/historical_reconciliation.csv',reconciliation)
gt_counts=[913628,13102584,7440499,1868804,9739377,10365960]
md('02_common_validation/validation_reconciliation.md',f'''# 共同驗證對帳（非重跑結果）

本次沒有四模型權重、200 張清單、原圖、GT 或預測遮罩，故未重新推論。
數據來源：可讀取的使用者書面 PDF《植被提取技術與影像來源分析建立碳匯系統_11_29_格式已修正版(1).pdf》，實體頁 31、67–69。

## 已證實的內部衝突

第4.25表 DeepLab mIoU=62.35%，但第4.26表六類 IoU 平均={np.mean(paper_iou['DeepLabV3+']):.6f}%。
差 {paper_summary['DeepLabV3+']-np.mean(paper_iou['DeepLabV3+']):.6f} 個百分點，遠大於各欄四捨五入誤差；不能同時宣稱同一權重／資料／定義。
書面表4.27 MAE=2.02 與舊基準14.42亦不同，需取得逐圖結果核實，不能選擇有利者。
第4.26表 GT 六類像素加總={sum(gt_counts):,}，與43,430,852的總數相符；這僅通過表格加總，無法證實195張或每張的 Ignore 區域。

## U-Net 68.89% 與 62.23%

書面第31頁把68.89%連到Stage4 Epoch8，62.24%連到Comparison BEST Epoch48；程式部署 U-Net 固定 Stage4 SHA ff26cad1c30a5c3571d6e0de3cdb8c30205e2bdbbac361c408848b9fa8a39d3a。
然而書面第67–69頁未提供其沿用預測檔的 checkpoint hash，不能證實62.23/62.24確實來自哪個權重。現階段只能確認紀錄指向不同版本，不能證實所有推論檔對應正確。
原始紀錄保留，禁止用68.89替代共同驗證值或把它與其他權重比較宣稱提升。

## 評估規則

既有 evaluator 以 GT!=255 的相同範圍累積6×7矩陣；第7欄為未映射預測錯誤，不能忽略。
macro 目前採 GT-supported；SegFormer獨立Test紀錄則採 GT或Prediction存在（union）。當GT缺類時兩者不同，必須明記，不能為符合簡報換公式。
共同影像曾用於PSPNet選模，不能稱獨立測試；其餘模型重疊亦待查。

歷史 mIoU/MAE 不填入新的 metrics CSV；缺件欄位留白並附 blocked 狀態。
''')
x=np.arange(4);plt.figure(figsize=(9,5));plt.bar(x-.18,list(paper_summary.values()),.36,label='書面表4.25');plt.bar(x+.18,[np.mean(v) for v in paper_iou.values()],.36,label='書面表4.26逐類算術平均');plt.xticks(x,list(paper_iou));plt.legend();figure('02_common_validation/reported_metric_consistency.png','歷史書面表格算術對帳（非本次模型驗證）',ylabel='mIoU (%)')

tp,fp,fn=99928829,2824829,3314277
gt_veg,pred_veg=tp+fn,tp+fp
binary=tp/(tp+fp+fn)
net=(pred_veg-gt_veg)/gt_veg
historical=dict(model='SegFormer E26',binary_vegetation_iou_recalculated=binary,gt_veg_px_derived=gt_veg,
    pred_veg_px_derived=pred_veg,net_area_relative_bias_recalculated=net,source='user thesis physical p54 binary TP/FP/FN',
    status='historical arithmetic replay only; no independent inference',independence_proven=False)
csv_out('04_independent_test/historical_arithmetic_replay.csv',[historical])
area_cases=[('草本',246.49,237.77),('灌木',18.58,41),('樹木',147.90,128.94),('栽培植被',0,3.31)]
csv_out('04_independent_test/historical_class_area_replay.csv',[dict(class_name=n,gt_area_ha=a,pred_area_ha=b,bias_ha=b-a,
    bias_pct=100*(b-a)/a if a else '',status='from rounded historical thesis table4.17, not new inference') for n,a,b in area_cases])
plt.figure(figsize=(8,4.8));plt.bar([n for n,a,b in area_cases],[b-a for n,a,b in area_cases],color=['#F59E0B','#15803D','#F59E0B','#15803D']);plt.axhline(0,color='#64748B',lw=1);figure('04_independent_test/historical_bias_cancellation.png','歷史面積表重算：高估與低估相互抵銷（非重跑）',ylabel='預測－GT 面積 (ha，原表已四捨五入)')
md('04_independent_test/segformer_independent_summary.md',f'''# SegFormer 獨立測試複核

缺 best.pt、1,275張manifest、原始GT與全量混淆矩陣；未重新驗證。
上游 model_info.json 記錄E26、hash e273251ac35426bd2bd5b5bc3da0b46c0237752cdfba2db04b5a7736598c4e25、test_image_count=1275、split_status=待全組統一。
此為既有中繼資料，不是本次驗證通過。GT缺裸地與栽培植被，不能主張已驗證六類召回。

書面p54 TP={tp:,}、FP={fp:,}、FN={fn:,}：二元IoU重算={100*binary:.6f}%，總植被相對偏差={100*net:.6f}%，與94.21%、−0.47%在取位範圍內一致。
但缺單張結果，不能求MAE、RMSE、誤差分布或指出灌木主要混到哪些類別。
書面p53四類面積已能看出灌木高估、草本/樹木低估互相抵銷；圖表明記為歷史算術重算。
灌木IoU22.95%、面積偏差120.70%未有原始矩陣供重驗。依表中已取位的18.58/41.00ha重算會有微小取位差，不能當成新精確值。
資料是否獨立：缺train/val/test完整manifest及地理domain來源，不能證明；不是只檢查檔名即可。
未指定不同類別係數；缺可靠係數，不作類別固碳能力的實際比較。
''')

source_urls=['https://kmweb.moa.gov.tw/knowledgebase.php?func=&id=427194&keyword=&type=12717',
             'https://kmweb.moa.gov.tw/knowledgebase.php?func=&id=420283&keyword=&type=13296']
coefficient_rows=[]
for i,(key,scenario) in enumerate(SCENARIOS.items()):
    low,high=scenario['range_t_co2e_ha_year']
    coefficient_rows.append(dict(scenario=key,label=scenario['label'],source_author='廖崇億',source_year=2025 if i<2 else 2023,
        source_title='土壤碳匯效益' if i<2 else '農地土壤碳匯管理方法與效益',url=source_urls[0 if i<2 else 1],
        original_unit='Mg CO2e / ha / year',low=low,high=high,unit_conversion_factor=.1,
        assumed_midpoint_kg_co2e_m2_year=(low+high)/2*.1,existing_coefficient=scenario['coefficient'],
        midpoint_scientifically_validated=False,quantity='soil carbon stock increase under land management',
        application_to_vegetation_projection_area_validated=False))
csv_out('05_carbon_sources/carbon_coefficient_audit.csv',coefficient_rows)
csv_out('05_carbon_sources/class_carbon_mapping.csv',[dict(class_id=i,class_zh=names_zh[i],class_en=names_en[i],
    vegetation=i>=2,calculation='excluded' if i<2 else 'included in summed vegetation area',
    coefficient='same user-selected hypothetical scenario' if i>=2 else 'not applied',
    is_class_specific_measured_coefficient=False) for i in range(6)])
md('05_carbon_sources/carbon_coefficient_sources.md','''# 碳匯係數來源與適用性

查證日期：2026-12-09（Asia/Taipei）。非新增模型實驗。

1. 廖崇億，2025，〈土壤碳匯效益〉，農業部農業知識入口網，2025-05-19；臺中區農情月刊第309期。官方文章及附單頁PDF：
   https://kmweb.moa.gov.tw/knowledgebase.php?func=&id=427194&keyword=&type=12717
   https://kmweb.moa.gov.tw/redirect_files.php?id=690817&theme=knowledgebase
   PDF第1頁正文及「土壤增匯價值與作物生產收益比較」表可核對兩組管理區間。
2. 廖崇億，2023，〈農地土壤碳匯管理方法與效益〉，2023-06-28，臺中區農情月刊286期第4頁：
   https://kmweb.moa.gov.tw/knowledgebase.php?func=&id=420283&keyword=&type=13296
   果園草生區間見正文第二段。官方PDF抽取作者作「廖宗億」，入口網與改良場索引作「廖崇億」；引用以官方索引為準並保留此字形差異備查。

三組數字均以CO2e為單位，非Mg C；換成kg/m²時僅乘1000/10000=0.1，不再乘44/12。
44/12僅適用於明確的碳質量→CO2質量換算，不代表任意溫室氣體都能轉成CO2e。
區間中點0.400、0.350、0.235的算術正確，但文章未提供使用中點作場址最佳估計的統計依據。
來源為臺灣土地管理下土壤增匯的推廣整理，非針對每種植物投影面積的年度固碳係數；文中提到的國際原始研究未列完整可追溯引用，不能主張已找到該國際研究原始數據。
FLAIR為法國航照，不能據此證明管理措施、土層、基期、採樣或年度碳庫變化。
因此來源區間可查證，套用對象及取中點仍是假設；GT遮罩也不是實測碳匯。
''')
md('05_carbon_sources/carbon_calculation_audit.md','''# 前後端實際計算稽核

現行為方案A：植被ID2/3/4/5像素加總後，面積=N×(GSD_cm/100)²，再乘一個使用者手動選取的管理情境係數。
裸地0與其他非植被1排除。不是逐類乘不同係數的方案B。
web/inference.py負責全圖統計；web/static/region.js對同一預測遮罩建立植被積分圖，框選數量同樣乘(GSD_cm/100)²與同一係數。未發現重複cm→m或平方錯誤。
網站tile/resize推論把mask恢復為原始影像尺寸後才統計，因此內部推論resize本身不應改變面積像素尺度；但使用者上傳前的外部縮放仍需調整GSD，系統不能自動證明真實尺度。
GeoTIFF轉PNG只讀RGB並保留寬高，未使用地理轉換自動取GSD；前端GSD由使用者填入，不能當已驗證值。
歷史native worker會改類別集合：PSPNet七類取2..6、SemanticDrone取1/3、AA六類取1/2。這些是分類語意差異，不是可靠的類別固碳係數。

已修改：抽出carbon_calculation.py供單元測試；逐類返回area_m2；保存單通道ID mask供GT重驗；回傳假設與非實測聲明；前端統一改為情境估值並說明土壤面積適用限制。
確認缺陷：舊_get_model_path只要資料夾存在即當權重存在，導致只有config的SegFormer被列為可用；改用checkpoint_files.py檢查必要檔案，但不宣稱presence等於成功載入。
另加入有限值、溢位、圖片像素上限、情境與係數一致性驗證。
legacy carbon_sink_kg_co2e欄位保留以相容既有介面，新欄位annual_scenario_estimate_kg_co2e及scenario_assumptions明確界定語意。
''')

gsd_rows=[]
for gsd in [5,10,15,20,30]:
    calc=calculate_scenario(10000,gsd,.4)
    gsd_rows.append(dict(analysis='hypothetical scale; not true GSD alternatives for one image',vegetation_pixels=10000,gsd_cm_px=gsd,
        area_m2=calc['vegetation_area_m2'],scenario_kg_co2e_year=calc['annual_scenario_estimate_kg_co2e'],relative_to_20cm=(gsd/20)**2))
for delta in [-.2,-.1,-.05,0,.05,.1,.2]:
    gsd=20*(1+delta);calc=calculate_scenario(10000,gsd,.4)
    gsd_rows.append(dict(analysis='hypothetical relative perturbation about 20cm',vegetation_pixels=10000,gsd_cm_px=gsd,
        area_m2=calc['vegetation_area_m2'],scenario_kg_co2e_year=calc['annual_scenario_estimate_kg_co2e'],relative_to_20cm=(1+delta)**2))
csv_out('06_sensitivity_analysis/gsd_sensitivity.csv',gsd_rows)
plt.figure();plt.plot([r['gsd_cm_px'] for r in gsd_rows[:5]],[r['relative_to_20cm'] for r in gsd_rows[:5]],'o-',color='#15803D');plt.axhline(1,color='#64748B',ls='--');figure('06_sensitivity_analysis/gsd_sensitivity.png','假設尺度敏感度：面積與情境估值按GSD平方變化',xlabel='假設 GSD (cm/px)',ylabel='相對於20 cm/px的比值')
coef_rows=[]
for key,s in SCENARIOS.items():
    for label,value in [('low',s['range_t_co2e_ha_year'][0]*.1),('assumed_midpoint',s['coefficient']),('high',s['range_t_co2e_ha_year'][1]*.1)]:
        coef_rows.append(dict(scenario=s['label'],point=label,assumed_area_m2=400,coefficient=value,scenario_kg_co2e_year=400*value,
            status='range source verified; projection-area applicability and midpoint are hypothetical'))
csv_out('06_sensitivity_analysis/coefficient_sensitivity.csv',coef_rows)
plt.figure();y=[s['coefficient']*400 for s in SCENARIOS.values()];lo=[s['range_t_co2e_ha_year'][0]*40 for s in SCENARIOS.values()];hi=[s['range_t_co2e_ha_year'][1]*40 for s in SCENARIOS.values()]
plt.errorbar(range(3),y,yerr=[np.array(y)-lo,np.array(hi)-y],fmt='o',capsize=6,color='#15803D');plt.xticks(range(3),[s['label'] for s in SCENARIOS.values()]);figure('06_sensitivity_analysis/coefficient_sensitivity.png','假設400 m²面積：來源區間與假設中點（非信賴區間）',ylabel='年度情境估值 (kg CO2e/年，非量測)')
md('06_sensitivity_analysis/README.md','''# 解析式敏感度

本次實際執行公式，非模型效能實驗。固定假設10,000個植被像素，GSD基準20cm；改變尺度並不代表原圖有多個真實GSD。
−10%得到0.81倍，+10%得到1.21倍；係數固定時，估值與面積同比例變化。
係數圖固定假設面積400m²，誤差棒為文獻範圍，非統計信賴區間，不能當場址真實量測不確定性。
''')

evolution=[]
for p in sorted((ROOT/'web/static/training-records').glob('*.csv')):
    with p.open(encoding='utf-8-sig') as stream:
        for row in csv.DictReader(stream):
            metric=row.get('mIoU_percent',row.get('mIoU',row.get('val_miou','')))
            evolution.append(dict(file=str(p.relative_to(ROOT)),epoch=row.get('epoch',''),recorded_miou=metric,
                unit='percent' if 'mIoU_percent' in row else 'inspect original CSV column; no cross-run conversion',
                comparability='historical training log; split/checkpoint provenance not reverified'))
if evolution:
    csv_out('08_training_comparison/model_training_evolution.csv',evolution)
md('08_training_comparison/model_training_evolution.md','''# 訓練歷程可比性

保留並彙整上游CSV原值，不把不同資料切分或分類版本連成一條效能改善曲線。
58筆catalog含原生四類、六類、七類與4筆非可分析紀錄；無實際權重可供初期/最終同圖推論。
unet最佳metadata所宣稱76.367%屬原驗證條件，與共同驗證68.89/62.24不可直接相減作改善。
catalog明記U-Net歷史train/val重疊、PSPNet200張曾參與選模；需保留並揭露，不能當嚴格獨立測試。
未生成before_after_comparison.png，避免以合成RGB或不同場景冒充初期/最終對照。
''')

packages={}
for name in ['torch','torchvision','segmentation-models-pytorch','transformers','numpy','Pillow','Flask','rasterio','matplotlib']:
    try:packages[name]=importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:packages[name]='not installed'
environment=dict(python=sys.version,platform=platform.platform(),cpu=platform.processor(),logical_cpu_count=os.cpu_count(),
    memory_info=open('/proc/meminfo').read().splitlines()[:3] if Path('/proc/meminfo').exists() else 'not available',
    nvidia_smi=shutil.which('nvidia-smi'),packages=packages,
    observed_checkpoint_files=len([p for p in source_files if p.suffix in ['.pth','.pt','.ckpt','.safetensors']]),
    windows_local_project_mounted=False)
(OUT/'00_inventory/environment.json').write_text(json.dumps(environment,ensure_ascii=False,indent=2))
md('00_inventory/project_inventory.md',f'''# 專案盤點

實際工作副本：`{ROOT}`；上游來源commit `ad9706c1bde67e9536381ebe0289b92adc6fb1e2`。
這不是使用者Windows `C:\\Users\\wxes1\\OneDrive\\桌面\\plant2CO2`，無法宣稱已掃描該磁碟。
原先work/plant2CO2是前次部分副本且有修改；本輪另建plant2CO2_review，未覆蓋前次檔案。
Git為上游文字檔獨立快照，無完整Git歷史；無法追溯每份權重的所有歷史commit。

實際可讀取來源檔 {len(source_files)} 筆，逐檔路徑／大小／SHA見files.csv。
模型catalog有{len(catalog)}筆：DeepLab20、U-Net20、PSPNet11、SegFormer7。
實際checkpoint檔案0筆；data只有README，未找到FLAIR/Label Studio影像、GT、split manifest。
web/static/training-records存在6份CSV（詳files.csv）及5份SegFormer說明；這些是歷史訓練紀錄。
模型設定與六類metadata存在，實際模型未載入。上游SegFormer example明記為synthetic。
共同驗證的原始結果、混淆矩陣與ID預測遮罩未提供；僅書面報告有彙整數字。
外部upload有一份74頁論文PDF與一份DOCX；PDF僅讀取作數字對帳，未修改原檔。
程式目的：web/app.py API、web/inference.py推論/統計、model_versions.py版本、training_comparison.py比較；
training/deeplab/data_preparation兩套LUT；tools/evaluation/evaluate_four_models_same_set.py既有同GT計分器。
可執行狀態：公式、盤點、單元/API測試可執行；真實四模型分析／驗證／benchmark因無權重與資料而blocked。
''')
md('07_benchmark/benchmark_environment.md',f'''# 效率測試環境與限制

環境見00_inventory/environment.json。Linux、CPU版PyTorch {packages['torch']}、無NVIDIA/CUDA裝置，缺全部實際權重。
未執行真實模型benchmark；載入/前處理/forward/後處理/批次秒數、吞吐及GPU記憶體均不得填0或使用歷史validation_report當本次效能。
已有CPU套件可啟動Flask與執行結構測試，但不足以代表使用者RTX3070Ti部署速度。
缺人工計時資料，不提供人工/AI倍速比較。影像覆蓋面積若有重疊仍須去重，不能直接當真實獨立土地面積。
''')
for path in ['02_common_validation/common_validation_metrics.csv','02_common_validation/per_class_metrics.csv',
             '02_common_validation/per_image_metrics.csv','03_gt_carbon_validation/gt_carbon_comparison.csv',
             '03_gt_carbon_validation/gt_carbon_per_image.csv','03_gt_carbon_validation/gt_carbon_summary.csv',
             '04_independent_test/segformer_independent_test.csv','07_benchmark/inference_benchmark.csv']:
    if not (OUT/path).exists():
        csv_out(path,[dict(status='BLOCKED_NOT_EXECUTED',reason='No actual checkpoints / image-GT manifests in accessible environment',value='',is_new_model_result=False)])
md('03_gt_carbon_validation/gt_carbon_experiment.md','''# GT情境估值實驗

狀態：BLOCKED，未重新推論。缺四個權重、200張固定清單、原始影像、GT及GSD/縮放來源。
不使用93.png無GT案例充當準確性證明；未找到067195可讀取案例。
review_validation.py可重用既有六類mask讀取與LUT，逐張在相同GT有效像素累積混淆矩陣、六類像素及面積，輸出MAE/RMSE/median/mean/total。
需每張manifest明確提供gsd_m、gsd_source、scale_verified才輸出m²與情境值；否則僅計像素與覆蓋率，不擅自套20cm。
GT=0時相對誤差為NA，保留絕對誤差；ignore-only影像另記，不納入平均。
每張等權MAE、平均相對誤差、加總後相對偏差分開計算；輸出目錄必須不存在，防止覆蓋原研究結果。
本輪只使用明確標記為單元測試的人工矩陣驗證算式，不將其列為研究資料或圖表。
''')
print('Audit outputs:',OUT)


if __name__ == '__main__':
    pass
