"""Package measured round2 outputs with explicit origin and blocked tasks."""
from pathlib import Path
import csv,json,shutil,hashlib
import pandas as pd
ROOT=Path(__file__).resolve().parents[2];O=ROOT/'final_review_round2';P=O/'PRESENTATION_EVIDENCE';OLD=ROOT/'final_review'
def write(n,s):
 p=O/n;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(s,encoding='utf-8')
u25='https://kmweb.moa.gov.tw/knowledgebase.php?func=&id=427194&keyword=&type=12717'
pdf25='https://kmweb.moa.gov.tw/redirect_files.php?id=690817&theme=knowledgebase'
u23='https://kmweb.moa.gov.tw/knowledgebase.php?func=&id=420283&keyword=&type=13296'
pdf23='https://www.tcdares.gov.tw/upload/tcdares/files/web_structure/11628/TC05-0286-4-%E8%BE%B2%E5%9C%B0%E5%9C%9F%E5%A3%A4%E7%A2%B3%E5%8C%AF%E7%AE%A1%E7%90%86%E6%96%B9%E6%B3%95%E8%88%87%E6%95%88%E7%9B%8A.pdf'
source_rows=[]
for sid,label,title,year,url,pdf,lo,hi,rate,location,excerpt,management in [
 ('S1','草生栽培','土壤碳匯效益',2025,u25,pdf25,1.,7.,.4,'單頁PDF第1頁正文、第309期；表：土壤增匯價值與作物生產收益比較','草生栽培則約1-7 MgCO2e/ha/y','草生栽培管理；表中例為葡萄草生栽培'),
 ('S1','耕作田區','土壤碳匯效益',2025,u25,pdf25,3.,4.,.35,'單頁PDF第1頁正文、第309期；同頁水稻連作與水稻－大豆表列','耕作田區的碳匯量約3-4 MgCO2e/ha/y','管理適當的水稻、雜糧等耕作田區'),
 ('S2','果園草生','農地土壤碳匯管理方法與效益',2023,u23,pdf23,1.1,3.6,.235,'單頁PDF第1頁第二段；第286期第4頁依官方檔名與原索引，未重新核到整期版面','1.1-3.6 MgCO2e/ha','果園採草生栽培管理；非任意植被')]:
  source_rows.append(dict(source_id=sid,scenario=label,title=title,author='廖崇億（官方入口網索引）',publisher='農業部臺中區農業改良場',year=year,url=url,pdf_url=pdf,doi='官方推廣文章未列DOI',location=location,short_original_excerpt=excerpt,range_low=lo,range_high=hi,original_unit='Mg CO2e/ha/year（果園來源正文每年，單位行省略year）',quantity='土壤碳儲量增加的年度CO2e表述；非植被生物量、非完整淨生態系碳收支',management=management,area_basis='受管理土地每公頃；非航照植被投影面積',rate_kg_m2_year=rate,conversion='Mg/ha × 1000/10000 = ×0.1；來源已CO2e，不再乘44/12',midpoint_evidence='算術中點；沒有場址最佳估計或機率分布依據',projection_applicability='未支持；地理、土壤、基期、管理條件不足',primary_study_trace='原文提研究但未提供完整原始研究引用，尚未追溯完成',verification='本輪官方PDF文字與網頁核對；未下載到原始PDF檔'))
pd.DataFrame(source_rows).to_csv(O/'carbon_coefficient_audit.csv',index=False,encoding='utf-8-sig')
write('carbon_coefficient_sources.md',f'''# 碳匯係數來源複核（2026-12-09）

## 來源與定位

S1：廖崇億，2025，〈土壤碳匯效益〉，農業部臺中區農業改良場，《臺中區農情月刊》第309期；入口網發布2025-05-19。無已列DOI。
官方網頁：{u25}
官方單頁PDF：{pdf25}
位置：PDF第1頁正文與「土壤增匯價值與作物生產收益比較」表。取得的是單頁附件，未確定整期印刷頁碼，不能捏造整期頁碼。
短原文摘錄：「草生栽培則約1-7 MgCO2e/ha/y」；「耕作田區的碳匯量約3-4 MgCO2e/ha/y」。兩組都是年度土壤增匯，表列葡萄草生、水稻連作及水稻－大豆作例。

S2：廖崇億，2023，〈農地土壤碳匯管理方法與效益〉，臺中區農業改良場，《臺中區農情月刊》第286期；入口網發布2023-06-28。無已列DOI。
官方網頁：{u23}
官方PDF：{pdf23}
位置：附件PDF第1頁第二段；原索引/檔名標示月刊第4頁，但未另取得整期版面確認。短原文數值：「1.1-3.6 MgCO2e/ha」。上下文為果園草生管理每年增加的土壤碳匯。
作者差異：官方入口網與本輪PDF文字讀取為廖崇億，部分搜尋/過去文字抽取為廖宗億；不能據此認定兩位作者，以官方索引署名引用。

## 單位與用途

|管理情境|來源區間 Mg CO2e/ha/year|換算區間 kg CO2e/m²/year|現有假設中點|
|---|---:|---:|---:|
|草生栽培|1–7|0.1–0.7|0.400|
|耕作田區|3–4|0.3–0.4|0.350|
|果園草生|1.1–3.6|0.11–0.36|0.235|

每公頃是管理土地面積基準，來源未將它定義為草本、灌木或樹冠投影面積。文章為官方推廣整理，沒有可追溯的完整原始國際試驗書目、土層深度/取樣變異及場址適用係數。因此完成的是官方轉述來源核對，不能宣稱原始學術證據鏈已完整。
來源數值已是CO2e，不另乘44/12。若另取明確Mg C，僅碳質量轉對應CO2質量可用44/12；完整CO2e仍須確定氣體、GWP與核算邊界，不能把碳庫、排放或生物量任意混算。
中點計算沒有錯，但不是文獻建議的期望值、模型校準值或統計信賴區間。草生與果園草生區間也不是獨立可相加的固碳來源。

## 建議採用的科學表述與公式

1. 主要可驗證輸出：植被分類、覆蓋率與在尺度前提下的投影面積，A_veg=N_veg×GSD²。GT驗證的是分割/面積誤差，不是碳匯。
2. 保留受控試算 S_demo=A_veg×r_assumed，只供分割誤差傳遞與敏感度展示；明標「假設年度情境值，未驗證場址碳匯」，不可作土地管理碳庫估計或碳權。
3. 真正土壤管理估算應以另行確認的管理地塊面積 A_management（不是自動取植被像素）及可適用的土壤/氣候/管理與基期參數計算。土地面積來自地籍/管理區界；係數或模型須對照長期採樣與前後碳庫變化。資料不足時不輸出實際土壤固碳量。
4. 草本、灌木、樹木、栽培植被未有本案可用專屬係數，維持無類別實測係數；裸地與其他非植被在展示式植被試算中排除，不能據此斷言其土壤不固碳。

## 取得狀態與限制

本輪由官方PDF文字與官方入口網核對；直接下載PDF失敗（503），PDF截圖工具亦失敗。此目錄提供網址、定位、短摘錄及結構化稽核，不包含冒造的官方PDF或截圖。尚未找到文章提到的國際研究完整原始引用，該項維持未完成。
''')
pd.DataFrame([dict(class_id=i,class_zh=n,projection_formula='N_i*GSD^2',included_in_demo=i>=2,actual_class_carbon_rate='unknown; not assigned',demo_rate='user-selected shared scenario; not biological class rate' if i>=2 else 'excluded from vegetation demonstration only',soil_management_rate_applicability='requires independently delineated managed land and verified conditions') for i,n in enumerate(['裸地','其他非植被','草本','灌木','樹木','栽培植被'])]).to_csv(O/'class_carbon_mapping.csv',index=False,encoding='utf-8-sig')

metrics=pd.read_csv(O/'common_validation_metrics.csv');carbon=pd.read_csv(O/'gt_carbon_summary.csv')
table='|模型|六類mIoU %|二元植被IoU %|覆蓋率MAE pp|面積MAE m²|假設情境MAE kg/年|\n|---|---:|---:|---:|---:|---:|\n'
for m in metrics.to_dict('records'):
 c=carbon[carbon.model==m['model']].iloc[0]
 table+=f"|{m['model']}|{100*m['macro_iou']:.4f}|{100*m['binary_vegetation_iou']:.4f}|{m['coverage_mae_pp']:.4f}|{c.area_mae_m2:.4f}|{c.scenario_mae_kg_co2e_year:.4f}|\n"
write('FINAL_REVIEW_REPORT_V2.md',f'''# plant2CO2 第二輪專題複核報告

專題：植被提取技術與影像來源分析建立碳匯系統。日期2026-12-09。

## 實際執行範圍

已讀取上一輪保存的FINAL_REVIEW_REPORT.md與SLIDE_DATA.md，另建本輪目錄，保留原權重、資料與第一輪結果。本輪沒有重新訓練，也沒有新模型推論；執行的是既有800張ID預測遮罩的完整重新計分、1200項輸入SHA核對、25份權重包/設定/配套檔SHA核對及U-Net包內原始pth SHA核對。
掃描的是目前可存取的Linux工作檔案與研究封存檔，不是使用者Windows本機。Windows最新權重確認維持blocked，不能將檔案時間或目前保存版本冒稱Windows最新版本。

## 新執行結果與資料規模

200組原圖/GT；195有效，43,430,852有效像素；GT Ignore=255，四類植被為ID2–5。400份原圖/GT與800份預測SHA核對無差異。四模型各使用完全相同有效像素；逐類IoU/混淆矩陣/逐圖像素及面積全部重新計算。
{table}

以上與第一輪指定權重結果吻合（程式逐欄1e-12容差驗證）。它們是共同驗證，不能稱1,275張獨立測試。GSD=0.20m/px為來源文件條件，沒有原始GeoTIFF transform確認；面積與情境數值均須附此前提。r=0.400是假設係數。

## 本輪確認並修正的程式問題

review_validation.py原coverage_total_bias_pp實為逐張覆蓋率偏差加總，會產生不宜解釋的−303.163pp等數字。現改為100×全資料集淨植被像素偏差/總有效像素；原加總另命名coverage_sum_image_errors_pp。
修正後四模型全資料集覆蓋率偏差依序為−0.828372、−1.419185、−1.259209、−0.774222pp。這與逐張平均偏差、相對GT植被面積偏差是三種不同指標。mIoU、逐張MAE、面積MAE與假設情境MAE未改變。
新增不等有效像素兩張影像的CLI回歸測試，區分合併偏差、逐張平均與逐張加總；研究測試6項已通過，另有公式/Mask測試紀錄。本輪修改與檔案差異另附程式及patch。

## 已完成的簡報證據

新GT比較圖含原圖、GT與四模型，逐格列出覆蓋率、植被面積、年度假設情境值、絕對誤差與相對偏差。依GT類別最多再按檔名排序選例，未按模型優劣挑選。另附完整195張統計及逐圖CSV，不用單張有利案例代替全體結果。
IoU熱圖與混淆矩陣以本輪重計分產生。六類範例與系統架構沿用第一輪已追溯的真實資料/實作圖，清楚標明來源，沒有偽稱本輪新造資料。
官方來源三組區間及換算已再次核對；原始國際研究書目與管理係數對植被投影面積的適用性仍不足，已提出將面積驗證與碳匯試算分開的修正方法。

## 未完成項目與原因

- Windows最新模型：磁碟未掛載，沒有可對其所有專題資料夾讀取的工具。現有權重與第一輪相同，不觸發新權重重推論。
- 1,275張Test：可存取封存檔未找到完整原圖/GT及獨立split；E4 Test50、舊模型共同200張不能代替。未重驗歷史94.21%、−0.47%、22.95%、+120.70%，不輸出冒充新測試的數字。
- 碳匯學術證據：官方區間可定位，但文章未列完整國際研究引用；無場址土壤前後採樣、土地管理或投影面積適用性驗證。
- GPU測速：本輪沒有NVIDIA裝置/nvidia-smi，PyTorch也未安裝；未執行GPU benchmark。inference_benchmark.csv是第一輪實測CPU數據的標記副本，不是本輪新測。
- 網站真瀏覽器：Chromium缺失，Playwright安裝實際收到HTTP403；未連到Windows瀏覽器。website_screenshots只有blocked說明，沒有假截圖。完整網站/四模型API驗收本輪未重跑；第一輪實測API證據另存參考，不能替代本輪UI驗收。

## 可正式使用與應暫緩的聲明

可用：指定權重共同驗證、逐類表現、GT投影面積誤差、固定假設係數的誤差傳遞、GSD平方敏感度、模型版本差異及限制。U-Net Stage4 E8與SegFormer E26的覆蓋率MAE只差0.021601pp；先前配對來源群組bootstrap區間跨零，不能說差異可靠，也不能宣稱統計等效。
DeepLab本輪為v4，不可貼成v5；U-Net Stage4與舊Comparison之差是兩份訓練權重的比較，不是受控訓練消融因果證據。
不可用：未重驗的1,275獨立測試結論、GPU效率/人工倍速、Windows最新版本、實測碳匯或認證碳權。固定係數下估值誤差=面積誤差×r，不是新的碳匯準確性證據。

## 重現與追溯

執行round2_review.py讀取第一輪原始manifest與ID masks，以既有review_validation.py重計分並呼叫plot_validation.py畫圖。round2_report.py整理文獻與報告。完整命令、Git狀態、環境、SHA、測試日誌、來源映射與成果SHA清單均在本輪目錄。未改寫第一輪原始實驗結果。
''')
write('SLIDE_DATA_V2.md',f'''# 正式簡報資料 V2

所有數據均為第一輪實際推論ID mask的本輪重計分，非新推論。版本：U-Net Stage4 E8、DeepLab v4、PSPNet E46、SegFormer Full FLAIR E26。
共同驗證200張／195有效／43,430,852有效像素／GT Ignore255；不得改稱獨立測試。

{table}

## 建議投影片與檔案

1. 六類定義：six_class_examples.png、class_color_mapping.png；實際原圖與GT，沿用首輪。
2. 實際流程：system_architecture.svg或PNG；沿用首輪程式架構，非理想化新架構。
3. 類別辨識：class_iou_heatmap.png、confusion_matrix.png；本輪重計分，DeepLab v4灌木IoU為真實結果，不能用圖遮去以改變解讀。
4. GT驗證：representative_gt_comparison.png與representative_case_metrics.csv；原圖→GT→四模型，依GT類別多樣性選例。全體比較用gt_carbon_summary.csv與area_error_boxplot.png。
5. 係數：carbon_coefficient_sources.md與carbon_coefficient_audit.csv；區間來源是土壤管理，不是各植物固碳。
6. 方法限制：面積=N_veg×GSD²；情境S=A_veg×假設r。若估土壤固碳，改以已確認管理地塊面積與場址參數，不直接拿樹冠投影代替土地管理面積。
7. CPU效率：inference_benchmark.csv只能附「首輪CPU實測」及環境；GPU未測，不能宣稱加速倍數。

圖中面積與年度情境值須附：GSD=0.20m/px來源文件前提，r=0.400假設kg CO2e/m²/年，非實測碳匯、未地理去重。四張GT植被為零時相對誤差NA，絕對誤差保留。
本輪修正coverage_total_bias_pp是「全資料集合併有效像素覆蓋率偏差」；勿與coverage_mean_bias_pp逐張平均、dataset_relative_bias相對GT植被面積偏差混用。
1,275獨立測試、Windows最新權重、GPU測速、真網站截圖均blocked，不能放成已完成成果。
簡報可描述分類指標與植被面積誤差衡量不同用途；不能宣稱新模型架構、真實碳匯更準或碳權認證。固定r的情境誤差不是獨立碳匯驗證。
''')
write('TEACHER_FEEDBACK_CHECKLIST_V2.md','''# 第二輪任務對照

|任務|狀態|實際證據/缺件|
|---|---|---|
|Windows最新四模型|blocked|未掛載Windows；已核對25份已取得檔案與ZIP內U-Net SHA，不能證明本機最新|
|1,275獨立Test|blocked|封存檔搜尋紀錄；缺完整影像/GT/split及重疊證據|
|官方係數區間/單位/頁面定位|完成|carbon_coefficient_audit.csv、官方PDF連結與短摘錄|
|原始研究全文與場址適用性|未完成|官方文章未列可追溯原始國際研究；不支持直接作投影面積固碳係數|
|GPU測速|blocked|無GPU；CPU既有數據標示來源輪次|
|GT六格與數字比較圖|完成|representative_gt_comparison.png；GT-only選例，逐圖與全體CSV|
|網站真瀏覽器驗收/畫面|blocked|Chromium下載403，未提供假截圖|
|共同驗證重計分|完成|800預測、1200輸入SHA、195有效影像；非本輪新推論|
|評估欄位修正/回歸測試|完成|coverage_total_bias_pp合併像素修正；研究測試6項通過|
|簡報證據整理|完成（可取得部分）|PRESENTATION_EVIDENCE；缺項明列，不假造文獻/資料|
''')
write('REPRODUCE.md','''# 重現

依賴：Python、NumPy、Pillow、pandas、matplotlib。重新計分不需要PyTorch。先取得第一輪原圖/GT、指定權重與800張ID masks，保持manifest路徑可解析。
在專案根目錄執行：
```bash
python tools/review/round2_review.py
python -m unittest discover -s tests/review -v
python tools/review/round2_report.py
```
round2_review.py要求recomputed輸出不存在以免覆寫；重跑應先改OUT為另一個新目錄，不刪除原實驗。未提供原始資料的電腦不能只靠圖表重現推論；本包提供800份既有ID masks與來源manifest，圖中代表性原圖/GT另附。原權重和完整原圖/GT需原封存包。
套件版本、SHA及環境另附；網站與GPU阻擋狀態不因重計分成功而解除。
''')
write('README.md','# plant2CO2 第二輪複核\n\n先讀FINAL_REVIEW_REPORT_V2.md及TEACHER_FEEDBACK_CHECKLIST_V2.md，簡報用SLIDE_DATA_V2.md與PRESENTATION_EVIDENCE。此包有實際重新計分與圖表；Windows/GPU/Test1275/UI驗收仍blocked。未包含新的模型推論或重新訓練。\n')
write('CHANGELOG.md','# 本輪修改\n\n修正tools/review/review_validation.py的coverage_total_bias_pp定義；保留逐張加總為明確欄位。新增CLI回歸測試、round2_review.py、round2_report.py。上一輪原始結果未覆寫；既有網站功能未改動。\n')
for sub in ['01_figures','02_data','03_literature','04_methods','05_tests']:(P/sub).mkdir(exist_ok=True)
for f in O.glob('*.png'):shutil.copy2(f,P/'01_figures'/f.name)
shutil.copy2(O/'system_architecture.svg',P/'01_figures/system_architecture.svg')
for f in O.glob('*.csv'):shutil.copy2(f,P/'02_data'/f.name)
for n in ['carbon_coefficient_sources.md','carbon_coefficient_audit.csv']:shutil.copy2(O/n,P/'03_literature'/n)
for n in ['SLIDE_DATA_V2.md','FINAL_REVIEW_REPORT_V2.md','TEACHER_FEEDBACK_CHECKLIST_V2.md']:shutil.copy2(O/n,P/'04_methods'/n)
for f in O.glob('*tests.log'):shutil.copy2(f,P/'05_tests'/f.name)
for n in ['gt_vs_models_bar.png','carbon_error_boxplot.png']:
 shutil.copy2(O/'recomputed'/n,P/'01_figures'/n)
for n in ['gsd_sensitivity.png','coefficient_sensitivity.png']:
 shutil.copy2(OLD/'06_sensitivity_analysis'/n,P/'01_figures'/n)
for n in ['model_metric_uncertainty.png','paired_model_differences.csv','UNCERTAINTY_REPORT.md']:
 shutil.copy2(OLD/'13_followup_20261209/01_uncertainty'/n,P/('01_figures' if n.endswith('.png') else '04_methods')/n)
write('PRESENTATION_EVIDENCE/README.md','# 簡報證據\n\n01_figures：本輪重計分圖與GT數字比較；六類範例/系統架構/GSD敏感度/不確定性圖沿用首輪或後續補查。02_data：逐圖與全體數據，CPU benchmark非本輪新測。03_literature：官方文獻網址與稽核表，未假造原始PDF。04_methods：可用數據與限制。representative_raw：選例原圖、GT及四份預測ID。沒有網站截圖或1275測試。\n')
code=O/'program_changes';code.mkdir(exist_ok=True)
for p in ['tools/review/review_validation.py','tools/review/round2_review.py','tools/review/round2_report.py','tests/review/test_round2_coverage_bias.py']:
 dst=code/p;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/p,dst)
rows=[]
for f in sorted(O.rglob('*')):
 if f.is_file() and f.name!='DELIVERY_MANIFEST.csv':rows.append(dict(path=str(f.relative_to(O)),bytes=f.stat().st_size,sha256=hashlib.sha256(f.read_bytes()).hexdigest()))
pd.DataFrame(rows).to_csv(O/'DELIVERY_MANIFEST.csv',index=False)
print('report files',len(rows))
