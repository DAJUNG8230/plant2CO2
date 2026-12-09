"""Promote completed measured outputs and write the final evidence report."""
import csv
import hashlib
import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd
from PIL import Image

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'final_review'
RUN=OUT/'02_common_validation/reinference_selected'
REPLAY=OUT/'02_common_validation/archive_prediction_replay'


def md(path,text):
    (OUT/path).write_text(text.strip()+'\n',encoding='utf8')


def table(frame):
    columns=list(frame.columns)
    rows=['| '+' | '.join(columns)+' |','| '+' | '.join(['---']*len(columns))+' |']
    rows+=['| '+' | '.join(str(v) for v in row)+' |' for row in frame.itertuples(index=False,name=None)]
    return '\n'.join(rows)


def main():
    provenance=json.loads((RUN/'run_provenance.json').read_text())
    assert provenance['images']==200 and provenance['valid_images']==195 and provenance['valid_pixels']==43430852
    metrics=pd.read_csv(RUN/'common_validation_metrics.csv')
    carbon=pd.read_csv(RUN/'gt_carbon_summary.csv')
    perclass=pd.read_csv(RUN/'per_class_metrics.csv')
    perimage=pd.read_csv(RUN/'per_image_metrics.csv')
    config=json.loads((OUT/'00_inventory/selected_checkpoint_config.json').read_text())
    for filename in ['common_validation_metrics.csv','per_class_metrics.csv','per_image_metrics.csv',
                     'confusion_matrix.png','miou_comparison.png','vegetation_mae_comparison.png','class_iou_heatmap.png']:
        shutil.copy2(RUN/filename,OUT/'02_common_validation'/filename)
    for filename in ['gt_carbon_comparison.csv','gt_carbon_per_image.csv','gt_carbon_summary.csv','gt_vs_models_bar.png',
                     'gt_vs_models_scatter.png','carbon_error_boxplot.png','area_error_boxplot.png','representative_gt_comparison.png']:
        shutil.copy2(RUN/filename,OUT/'03_gt_carbon_validation'/filename)
    font='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
    font_manager.fontManager.addfont(font);plt.rcParams['font.family']=font_manager.FontProperties(fname=font).get_name()
    plt.rcParams['axes.unicode_minus']=False
    # Show trained version differences, never call this untrained vs trained.
    case=json.loads((OUT/'08_training_comparison/before_after_case.json').read_text())
    row=perimage[(perimage.model=='segformer')&(perimage.image==case['image'])].iloc[0]
    palette=np.array([[154,103,64],[100,116,139],[132,204,22],[22,163,74],[21,128,61],[234,179,8]],dtype=np.uint8)
    def color(path):
        mask=np.asarray(Image.open(path));out=np.full((*mask.shape,3),80,dtype=np.uint8);valid=mask!=255;out[valid]=palette[mask[valid]];return out
    fig,axs=plt.subplots(1,4,figsize=(16,4.8))
    for ax,image,label in zip(axs,[Image.open(case['image']),color(row.gt_path),color(OUT/'08_training_comparison/early_segformer_v3_recomputed.png'),color(row.prediction_path)],['原圖','GT','較早已訓練V3（本次單張重推）','Full FLAIR E26（本次重推）']):
        ax.imshow(image);ax.set_title(label,fontsize=11);ax.axis('off')
    fig.suptitle('同一影像的兩份已訓練權重；非隨機初始化對照、非單因子消融',fontsize=13);fig.tight_layout();fig.savefig(OUT/'08_training_comparison/before_after_comparison.png',dpi=250,facecolor='white');plt.close(fig)
    # Hypothetical class-weight sensitivity, explicitly not a class-specific carbon coefficient claim.
    counts=pd.read_csv(RUN/'gt_carbon_comparison.csv')
    sensitivity=[]
    for name in metrics.model:
        grouped=counts[counts.model==name].groupby('class_id')[['gt_area_m2','pred_area_m2']].sum()
        for label,multipliers in [('uniform',[1,1,1,1]),('illustrative_only',[.5,1,2,.75])]:
            gt=sum(grouped.loc[i,'gt_area_m2']*.4*multipliers[i-2] for i in range(2,6))
            pred=sum(grouped.loc[i,'pred_area_m2']*.4*multipliers[i-2] for i in range(2,6))
            sensitivity.append(dict(model=name,scenario=label,dimensionless_multipliers_herb_shrub_tree_crop=str(multipliers),
                base_coefficient=.4,gt_hypothetical_weighted_value=gt,pred_hypothetical_weighted_value=pred,
                relative_bias=(pred-gt)/gt if gt else None,
                status='illustrative numerical sensitivity; no plant-specific measured coefficients'))
    pd.DataFrame(sensitivity).to_csv(OUT/'06_sensitivity_analysis/class_coefficient_sensitivity.csv',index=False,encoding='utf-8-sig')
    summary=metrics[['model','macro_iou','binary_vegetation_iou','coverage_mae_pp','coverage_rmse_pp','coverage_mean_bias_pp']].copy()
    summary.columns=['模型','六類mIoU(%)','二元植被IoU(%)','覆蓋率MAE(pp)','RMSE(pp)','平均偏差(pp)']
    summary.iloc[:,1:3]=summary.iloc[:,1:3]*100
    summary=summary.round(4)
    carbon_table=carbon[['model','area_mae_m2','area_rmse_m2','scenario_mae_kg_co2e_year','dataset_relative_bias']].copy()
    carbon_table.columns=['模型','面積MAE(m²)','面積RMSE(m²)','假設估值MAE(kg CO2e/年)','總量相對偏差(%)']
    carbon_table.iloc[:,-1]*=100;carbon_table=carbon_table.round(4)
    version_lines='\n'.join(f'- {name}：{data["version"]}；`{data["path"]}`。' for name,data in config.items())
    md('02_common_validation/validation_reconciliation.md',f'''# 共同驗證重新推論與歷史對帳

## 本次新推論（非沿用簡報）

{table(summary)}

固定200組，195組有效，43,430,852有效像素；所有原圖/GT與回收manifest的400份SHA均一致。
使用同一GT!=255有效範圍、同一LUT及巨集指標定義；單張等權覆蓋率誤差與累積混淆矩陣指標分別計算。
新推論、保存舊遮罩重算、原始ZIP均分開存放。`reinference_selected/run_provenance.json`包含腳本、manifest與每個選定權重檔的hash。

## 選定版本

{version_lines}

本次DeepLab為取得的v4_plowed_land_bare_soil六通道權重，並非已證實的簡報v5；雖best_miou與先前本機status同值，未取得本機當前權重hash，不宣稱完整同一性。
本輪重新推論使用目前程式的512滑窗；舊論文有DeepLab 768輸入紀錄，因此前處理亦可能不同。新舊數字不同不能全部歸因權重。

## 舊資料與書面衝突

- 舊ZIP預測重算：U-Net62.2350、DeepLab61.4285、PSPNet62.4171、SegFormer-V3 47.0186%，非目前簡報的v5/Full E26結果。
- 原簡報U-Net62.23/PSPNet62.41相對於舊ZIP重算62.24/62.42有約0.01pp差異；可能為取位、函式庫或預測版本，未找到完整未取位來源，不能直接宣稱重跑完全相同。
- 書面第4.25表DeepLab62.35%，卻與第4.26表六類IoU平均46.2767%不符，屬已證實內部算術衝突。
- 最新17頁簡報第9/10頁的DeepLab46.28與逐類平均一致，但第11頁MAE14.42不能用舊ZIP的3.50或新權重結果替換而不改版本說明。
- U-Net62.2350連到舊ZIP權重ec5ad19d...；Stage4 E8連到固定hash ff26cad1...，本次同GT重推可在新表直接核對其數字，已能證實兩份權重不同。68.89來自歷史Stage4紀錄，不應掛在Comparison權重名下。
- PSPNet200張已參與選模；並非共同獨立Test，也不能解讀為單純架構公平排名。

歷史表格來源及取位對帳另存historical_reconciliation.csv；原始ZIP與紀錄未修改。
''')
    md('03_gt_carbon_validation/gt_carbon_experiment.md',f'''# GT面積與假設情境估值比較（已完成）

與本次四模型新推論相同200張、195有效、相同GT有效範圍。六類逐圖GT/預測像素數、投影面積與偏差均有CSV。
依資料包原尺寸512px與官方FLAIR標稱0.20m/px作受控尺度前提；未取得原始GeoTIFF地理轉換，不能主張逐場址尺度已量測驗證。
固定假設r=0.400 kg CO2e/m²/年；GT值也是情境估值，非碳庫實測。未做跨影像地理重疊去除。

{table(carbon_table)}

相對誤差GT=0設NA，保留絕對誤差；整張Ignore不納入逐圖平均。總量相對偏差與平均逐圖相對偏差分欄，不與MAE混用。
代表圖按GT支持類別數降序及檔名升序選取，不按預測好壞選圖。六類範例也只按GT支持量選例。
單位：覆蓋率誤差是百分點；相對面積偏差CSV為0..1比值；面積m²；情境估值kg CO2e/年。
''')
    old=OUT/'01_model_mapping/class_mapping.md'
    text=old.read_text().replace('`six_class_examples.png` 未生成：缺原始航空影像及 GT。上游 SegFormer examples 明確為合成圖，不能冒充真實資料集範例。','`six_class_examples.png` 已使用回收共同驗證包的真實原圖及GT生成。逐類選例依據與來源見six_class_examples_manifest.json；上游合成examples未用作研究樣本。')
    text+='\n## 回收後補充\n\n取得DeepLab實際checkpoint宣告num_classes=6與v4_plowed_land_bare_soil；不能把簡報中「五類有效平均」直接解讀為五通道網路。歷史E14原始checkpoint仍缺件，灌木當時的訓練ignore/合併須另追。\n'
    old.write_text(text)
    md('08_training_comparison/model_training_evolution.md','''# 已訓練版本比較與可比範圍

有回收的U-Net舊Comparison權重與Stage4 E8，以及SegFormer V3與Full E26。原始ZIP及既有預測不變。
四模型新推論與舊遮罩重算使用相同GT；版本、函式庫及前處理差異均需揭露，不能把差值當成單一訓練技巧的因果改善。
before_after_comparison.png使用相同原圖/GT，較早V3本輪實際重推一張、E26使用新推論；不是隨機初始化模型，也不是聲稱官方預訓練模型未經訓練前的結果。
缺所有初期/中期權重與固定訓練切分的完整譜系；model_training_evolution.csv保留歷史CSV原值，不跨不同split畫單一改善曲線。
''')
    md('00_inventory/project_inventory.md',f'''# 最終盤點與執行邊界

程式工作副本 `{ROOT}`；來源上游ad9706c，原Windows磁碟未掛載，未直接更動使用者Windows網站。
本輪開始先掃描獨立文字快照，後從先前保存檔案回收6個ZIP；回收前缺件狀態已被後續找到的資料更新，不能再把snapshot無權重當最終結論。
回收來源與逐檔hash見recovered_archives.json。原始ZIP未覆蓋；解壓到工作副本之外的review_extracted；推論輸出只寫final_review及本輪runs/web。
已取得200張真實RGB+200張GT、四組舊預測共800份、四模型舊權重包、U-Net Stage4 E8、SegFormer Full E26、PSPNet50輪日誌與重建split清單。
模型catalog原有58筆（20 DeepLab、20 U-Net、11 PSPNet、7 SegFormer）；不代表58份權重都已取得。只對明確回收版本載入與執行。
PSPNet清單可核對FLAIR49562訓練+自建137、共同驗證200；其餘三模型全量訓練/驗證清單未取得，影像數差異原因仍不能完全證實。
未取得SegFormer獨立Test1275張原圖/GT及其完整manifest，因此該項僅完成歷史算術重算。
無NVIDIA GPU；新推論為CPU FP32，不能代表Windows RTX3070Ti推論速度。環境與安裝版本有JSON/benchmark紀錄。
完整文字檔清單見files.csv；本機host補充盤點見initial_host_inventory；外部資料與模型另以回收包記錄。
''')
    md('README.md','''# plant2CO2 最終研究複核

先讀FINAL_REVIEW_REPORT.md；簡報可用數字與圖片見SLIDE_DATA.md；重現命令見REPRODUCE.md。
本輪已完成200張四模型實際新推論、195張有效GT的分類與面積/假設情境估值比較，以及舊預測遮罩重新計分。
新結果位於02_common_validation/reinference_selected，舊遮罩重算位於archive_prediction_replay，原ZIP另存未修改。
03_gt_carbon_validation為新推論結果的整理，不是實測碳匯。
04_independent_test仍為歷史算術核對；1275張原始資料缺件。GPU benchmark不可執行，CPU benchmark另明記。
此為Linux獨立副本的實際工作，不表示Windows本機已被更新。Git變更可審核後套用。
''')
    md('FINAL_REVIEW_REPORT.md',f'''# plant2CO2 專題研究複核報告

## 1. 本次實際完成工作

掃描Git/環境，取得並逐檔核對程式；先稽核公式與來源，再從保存檔案找回實際權重、共同驗證資料及歷史結果。
200組原圖/GT的400個SHA與manifest完全一致。四模型已重新推論全部200張，195張有效，共43,430,852像素。
舊800份預測另行重新計分，未覆寫原始資料。完成GT面積/假設年度情境值、逐類混淆矩陣、誤差分布、六類真實範例與架構圖。

## 2. 實際執行程式與指令

`inventory_local.py`、`build_review.py`、`review_validation.py`（舊預測）、`run_selected_models.py --infer`（新推論）、`plot_validation.py`、網站unittest與HTTP測試；完整命令與條件見REPRODUCE.md及execution_commands.md。
無重新訓練。缺GPU，本次推論CPU；CPU benchmark與真實模型API測試有各自紀錄，瀏覽器如未通過則不標成通過。

## 3. 新推論數據

{table(summary)}

{table(carbon_table)}

## 4. 與原始簡報一致及不同之處

一致：200/195/43,430,852的資料規模已由實檔確認。GSD平方、係數換算與固定係數誤差傳遞通過算式測試。
不同：舊ZIP的DeepLab與SegFormer權重/預測版本不同於簡報v5/Full E26；新選定U-Net為Stage4 E8，也不同於舊Comparison權重。詳02的版本對帳。
書面DeepLab摘要62.35與其逐類平均46.2767存在明確衝突；不能挑有利數字混用。
U-Net原62.23/62.24對應舊權重ec5ad19d...；Stage4另有固定hash ff26cad1...，已分開推論保存。

## 5. 造成差異的可證範圍

已證權重SHA不同、部分前處理與歷史LUT不同；不能把所有差異單歸因架構或訓練技巧。
本次CPU套件版本亦與歷史環境不同，沒有為迎合原數字修改公式。
PSPNet共用資料曾用於選模；訓練資料與選模條件不統一，因此結果是指定權重在指定共同驗證集的表現。

## 6. 程式修改與前後差異

- 原本模型資料夾存在就可被列入選單；改為檢查必要權重/設定檔完整性，仍不把存在誤稱載入成功。
- 原本只保存彩色Mask；新增單通道ID Mask，供逐像素驗證並保留原彩色/疊圖功能。
- 原本僅總植被面積；新增每類area_m2與明確情境欄位。
- 抽出共用公式，檢查非有限值、溢位、負數、圖片尺寸及情境/係數不一致；新增單元/API測試。
- 前端改為假設情境係數與年度情境估值，說明土壤管理係數、投影面積差異、非實測/非碳權；保留介面與歷史版本功能。
- 原始權重、訓練資料與結果未修改，Git diff及CHANGELOG可追溯。

## 7. 已回答的老師問題

已建立同GT面積及估值誤差比較，不再以93.png模型間差距當正確性證據。
已核對三組係數的官方來源與單位，確認取中點及用於投影面積仍是假設。
已證實兩套LUT及歷史版本口徑不同，並以明確版本、hash與相同有效區重跑。
已提供實際系統流程、六類GT範例與可重現的分類/面積評估；這些是方法與證據建置，本身不直接冒稱研究創新。

## 8. 仍未解決

未取得1275張Test完整資料，不能重驗其獨立性、逐圖大誤差或灌木混淆去向。
未掛載Windows當前工作目錄，不能保證回收權重就是本機所有最新版本；仍需本機hash核對。
原始GeoTIFF地理轉換與場址土地管理、土壤採樣、跨期碳庫變化缺失，不能量測真實碳匯。
缺GPU、人工計時、統一訓練條件及多次種子消融；不能主張GPU速度、人工倍速或架構優越性。
瀏覽器引擎缺失且下載受限時，HTTP/API通過不等於已完成真瀏覽器視覺驗收，見10目錄。

## 9. 可放簡報的內容

本次新推論表格、逐類IoU、同GT面積/假設情境誤差、六類真實範例、來源稽核及解析式GSD敏感度。
使用相同權重版本標籤及限制，不將舊v3/Comparison數字貼到新E26/Stage4。
CPU效率只能按實測環境與512px/batch1標示。實際發現須由新表支持：分類指標排序與面積誤差是否一致，見SLIDE_DATA。

## 10. 只能當假設性情境的數值

r=0.400/0.350/0.235為文獻管理區間之假設中點；四類投影面積共乘單一係數（方案A），不是各植物實測固碳能力。
20cm面積依包裝與官方原尺寸聲明作受控尺度前提；缺原始地理變換，不能聲稱場址尺度量測通過。
三情境不能相加，地理重疊未去除，GT情境基準不是實際碳匯量。

## 11. 研究貢獻的可證表述

可將經資料支持的應用發現表述為：在指定共同驗證條件下，模型的細分類與投影面積估算呈現不同誤差特性；若只以總量偏差或mIoU選模型，可能忽略另一種應用誤差。
本輪不能宣稱發明新架構、優於所有現有方法、提升真實碳匯準確度，亦不能把系統整合本身當研究創新。

## 12. 完整性與缺件

各要求輸出是否已生成、缺件原因見OUTPUT_STATUS.csv與TEACHER_FEEDBACK_CHECKLIST.md。未執行的數值保持空白/blocked，不填零、不沿用歷史數字冒充新測試。
''')
    md('TEACHER_FEEDBACK_CHECKLIST.md','''# 老師意見完成狀態

|項目|狀態|證據／限制|
|---|---|---|
|專案與版本盤點|部分完成|已查程式與回收包；Windows磁碟未掛載|
|六類與歷史映射|完成現有資料|兩套LUT與native版本已列；歷史E14仍缺權重|
|共同驗證|完成|200新推論／195有效／43,430,852像素；非獨立Test|
|GT面積與情境值|完成受控實驗|相同有效區；r是假設，20cm依來源聲明|
|係數來源|完成官方文章核對|中點與投影面積適用性未獲實證|
|GSD敏感度|完成|−10%→81%，+10%→121%；是假設尺度|
|SegFormer1275獨立Test|未完成|缺原圖/GT/manifest；僅歷史算術核對|
|推論效率|CPU可測／GPU未測|無GPU，不使用歷史秒數冒充|
|初期與最終比較|部分完成|兩份已訓練SegFormer同圖；非隨機初始化對照|
|網站修正|已實作並測試|單元/HTTP真實模型測試；瀏覽器受環境限制須另驗|
|研究貢獻|限可證應用發現|不宣稱新架構、因果改善或實際碳匯準確度|
''')
    md('CHANGELOG.md','''# 本輪變更

基準為上游ad9706c，修改另存獨立副本。原始ZIP/權重/GT/歷史遮罩不變。
新增carbon_calculation.py、checkpoint_files.py與研究驗證/盤點/繪圖/benchmark工具。
更新app.py、inference.py、三份前端JS及兩份模板；新增研究算式與API合約測試。
修正候選權重僅檢查資料夾存在的缺陷；新增單通道ID mask及逐類面積；統一情境假設標示。
新增final_review分類指標、逐圖面積情境值、歷史對帳、原始manifest/hash、真實GT圖、架構及限制報告。
README中的初期缺件判定已依後續回收資料更新；未把原始研究結果覆寫。
''')
    md('REPRODUCE.md','''# 重現與本機套用

## 輸入

回收包與SHA見00_inventory/recovered_archives.json。原ZIP各自解壓，保留原始檔。
00_inventory/selected_checkpoint_config.json目前為本次工作環境實際路徑；在Windows重跑時必須改成自己的解壓路徑，不能直接沿用Linux絕對路徑。
共同manifest同理：image與mask指向同一200組，保留SHA核對，不重新抽樣。
GSD前提見來源與實驗說明；如有外部縮放應調整尺度，或不提供scale_verified而只評像素。

## 安全規則

每次指定新的輸出目錄，例如final_review/local_run_01。推論工具拒絕覆寫已存在的run目錄；不重訓、不刪資料。
本次CPU PyTorch及依賴實際版本見00_inventory/environment.json；舊環境差異請保留。

```powershell
python tools/review/inventory_local.py --root . --out final_review/local_inventory_01 --hash-weights
python tools/review/run_selected_models.py --model-config final_review/00_inventory/selected_checkpoint_config.json --manifest final_review/00_inventory/recovered_common_manifest.csv --out final_review/local_run_01 --gt-encoding six-class
python tools/review/plot_validation.py final_review/local_run_01 --label "本機四模型重新推論"
python -m unittest discover -s tests/web -v
python -m flask --app web.app run --host 127.0.0.1 --port 5000
```

重算已保存遮罩用review_validation.py --pred NAME=DIR（四個模型重複指定），不將其稱為重新推論。
benchmark_selected.py支援指定相同config/manifest及新out；warm-up2次、重複5次，512px batch1；先與網站單tile結果逐像素核對。
test_live_models.py用真實權重與原圖啟動HTTP後檢驗API，保留實際回應；不影響Windows當前部署路徑。
test_browser.py需可用Chromium；本輪下載403時須在實際主機另做視覺操作驗證，不能忽略失敗。
''')
    best_miou=metrics.loc[metrics.macro_iou.idxmax(),'model']
    best_area=carbon.loc[carbon.area_mae_m2.idxmin(),'model']
    md('SLIDE_DATA.md',f'''# 可直接放簡報的本次數據

## 版本與資料標示（表格旁必放）

200張共同驗證／195有效／43,430,852有效像素；GT Ignore=255；CPU FP32；四模型現有指定權重重新推論，非統一重訓架構競賽。
{version_lines}

## 共同驗證新表

{table(summary)}

圖：02_common_validation/miou_comparison.png、vegetation_mae_comparison.png、class_iou_heatmap.png、confusion_matrix.png。
依本次結果，mIoU最高為{best_miou}，面積MAE最低為{best_area}；是否不同請如實解讀，不預設一定存在排序反轉。

## GT面積與假設情境估值

{table(carbon_table)}

圖：03_gt_carbon_validation/gt_vs_models_bar.png、gt_vs_models_scatter.png、carbon_error_boxplot.png、area_error_boxplot.png、representative_gt_comparison.png。
表頭請寫「GT基準情境估值／模型情境估值」，不能寫實測碳匯量。固定r=0.400；20cm依來源聲明作受控前提；未地理去重。

## 六類與方法

圖：01_model_mapping/class_color_mapping.png、six_class_examples.png；09_system_architecture/system_architecture.svg（可放大）及PNG。
簡報第4頁「19→官方13→6」應改成「原始19類依本研究LUT→6；官方挑戰13類為另一路合併定義」，避免暗示能由官方13類還原原始類別。

## 係數與GSD

0.400/0.350/0.235為官方土壤管理區間中點的試算假設，非各植物實測係數；詳細作者/年份/網址在05_carbon_sources。
GSD−10%→面積81%、+10%→121%，圖06_sensitivity_analysis/gsd_sensitivity.png。
區間圖coefficient_sensitivity.png不是信賴區間；不同類別係數的額外敏感度CSV僅為人為示例權重，不能拿去宣稱樹木實際吸碳為草本幾倍。

## 仍應暫緩的投影片聲明

1275張獨立性、94.21/−0.47/22.95/+120.70仍屬歷史數字，其中前兩項只完成歷史TP/FP/FN算術核對，未重新測試。
不要混用DeepLab46.28與62.35；不要把U-Net62.23貼到Stage4權重名下；不要用93.png模型最大差當真實誤差。
簡報最後一頁「共同評估／誤差分析／系統整合」可改稱研究方法與成果，不直接稱創新貢獻。
可證的應用發現須由本次分類/面積誤差支持；無法證明優於現有所有模型、真實碳匯更準或GPU倍速。
''')
    for src in list((OUT/'02_common_validation').glob('*.png'))+list((OUT/'03_gt_carbon_validation').glob('*.png'))+list((OUT/'06_sensitivity_analysis').glob('*.png'))+[OUT/'01_model_mapping/six_class_examples.png',OUT/'01_model_mapping/class_color_mapping.png',OUT/'09_system_architecture/system_architecture.png',OUT/'08_training_comparison/before_after_comparison.png']:
        shutil.copy2(src,OUT/'11_presentation_figures'/src.name)
    shutil.copy2(OUT/'FINAL_REVIEW_REPORT.md',OUT/'12_final_report/FINAL_REVIEW_REPORT.md')
    print('Final report promoted from completed real inference')


if __name__=='__main__':main()
