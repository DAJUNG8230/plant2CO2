"""Produce traceable release reports; no synthetic research performance data."""
from pathlib import Path
import csv,json,hashlib,platform,subprocess,sys
ROOT=Path(__file__).resolve().parents[1];O=ROOT/'website_update_report'
sys.path.insert(0,str(ROOT))
from carbon_literature import references
refs=references()['references']
def write(name,text): (O/name).write_text(text,encoding='utf-8')
rows=[]
for key,r in refs.items():
 rows.append(dict(reference_key=key,class_id=r['class_id'],class_name=r['class_name'],authors='; '.join(r['authors']),year=r['year'],title=r['title'],url=r['url'],doi=r['doi'],location=r['location'],original_values='; '.join(r['original_values']),original_unit=r['original_unit'],converted_kg_co2_m2_year='; '.join(map(str,r['coefficient_kg_co2_m2_year'])),area_denominator=r['area_basis'],carbon_pool=r['carbon_pool'],conditions=r['conditions'],verification=r['verification'],allow_conditional_calculation=r['allow_calculation'],allow_measured_site_claim=False))
with (O/'carbon_coefficient_audit.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
literature='''# 文獻固碳分析 V2

日期2026-12-10。各篇完整書目、原始值、換算、表格/段落、面積分母與條件，以carbon_coefficient_sources.json及本目錄carbon_coefficient_audit.csv為準；網站API由同一份原始設定計算，不由HTML/JS硬編碼係數。

|類別|核對結論|網站計算規則|
|---|---|---|
|裸地/其他非植被|不納入本植被分項；不能推論土壤碳為零|不計算|
|草本|Flude正文§3.1列0.59–3.82 Mg C/ha/year；Table 2還有5.10與0.32–5.54，正文區間不是所有研究界限或信賴區間|只有確認適用都市草坪且提供實際草坪土地面積，才輸出正文範圍的條件參考上下限；不取中點|
|灌木|Ren§2.3.2以模型與種植面積估計，§3.1的0.2出現在71.84%樣本敘述，不能認定為通用均值或冠層投影係數|候選係數保留可追溯資料，正式分項計算停用，顯示文獻係數待確認|
|樹木|Nowak PDF第3頁/期刊p.231及Table 2：樣本淨值0.205 kg C/m²/year，分母tree cover；國家尺度季節調整後另有0.226，不混用|只在使用者確認美國都市條件參考及樹冠面積分母相符時，以AI樹冠投影面積計算|
|一年生作物|IPCC §5.3.1.1 p.5.39：後續年度生物量生長與收穫損失相抵的預設淨變化0|需確認作物、年度收支條件與土地面積；不是不吸碳，也不是土壤碳為0|
|溫帶蘋果園|IPCC Table 5.3 p.5.12：G=0.43±46% Mg C/ha/year；成熟/收穫週期20±42%年|需實際作物地塊面積、溫帶多年生單作條件；只算地上生物量增長參考，不聲稱扣損失後淨碳匯|

Flude、Ren已核對出版社HTML全文相關段落/表格，PDF下載未取得，未捏造PDF頁碼。Nowak已核對USDA官方八頁PDF。IPCC直接PDF連線不穩，透過官方章節索引全文核對表格及條文；不是其他文獻轉引。
灌木補查可見其他研究的每株參數或模型/物種條件；尚無足以對本案所有AI灌木投影面積啟用的替代通用係數，故不自訂數值。

## 公式與界線

A_i=N_i×(GSD_cm/100)²，Ignore255排除；先核對模型原始ID映射，不從彩色Mask反推。
C_i=B_i×r_i，B_i是文獻定義的實際面積。草坪與作物面積不得自動以AI類別像素代替。樹木只在tree cover對應確認時直接使用A_i。
1 Mg C/ha=0.1 kg C/m²；CO2=C×44/12。結果為kg CO2/年，不稱完整CO2e盤查。內部由原始數值換算，顯示才四捨五入。
草坪SOC、全樹淨生物量與作物地上增長口徑不同；沒有可加總的完整共同碳收支定義，annual_total_kg_co2固定null，禁止無條件加總。

GSD不預設5或20。只有使用者確認原始未縮放FLAIR 512×512時才帶入20；此確認不是程式驗證原始GeoTIFF。其他影像須自行提供有依據尺度。
FLAIR官方文件：https://github.com/IGNF/FLAIR/blob/main/FLAIR1/flair_1.md ；記載512×512、0.2m。官方#1資料引用年份2022，不能把它與2023 FLAIR#2版本混成同一書目。

## 與簡報第13頁比對

依本次使用者提供的第13頁參數表核對，未另讀取可能有多版本的簡報檔。0.216–1.401、0.752及0.158是顯示近似值，換算算術可保留。
須修正文義：草本不是通用生物量係數；灌木0.733不能啟用通用計算；樹木0.752為美國都市樣本參考；蘋果園0.158為地上增長而非完整淨值；一年生0僅在條件成立時才顯示。不同碳庫不得直接相加。
'''
write('CARBON_LITERATURE.md',literature)
(ROOT/'CARBON_LITERATURE.md').write_text(literature,encoding='utf-8')
actual=json.loads((O/'actual_http_results.json').read_text())
status='|模型|實際CPU HTTP狀態|結果|\n|---|---:|---|\n'
for r in actual['results']:
 if 'model' in r:status+=f"|{r['model']}|{r['status']}|{r.get('literature_status') or r.get('message')}|\n"
write('TEST_RESULTS.md',f'''# 實際測試結果

## 已通過

- Python unittest：45項通過（28公式/映射、17 API契約）。API契約使用明確的合成ID mask測試資料，不是模型準確度驗證。
- 實際出貨前端JS經LinkeDOM及HTTP fixtures完成8類行為檢查：同圖四模型共同尺度/條件、禁自訂係數、六列、新圖片清除、切換模型、選區重確認、清除、遲到回應不污染新圖片。不是瀏覽器視覺驗收。
- node --check、Python compile及git diff --check通過。
- 真實Flask TCP服務在測試程序啟動，首頁/status/文獻來源/JS四路由HTTP200，測畢關閉。

## 真實影像與權重嘗試（非Windows部署）

{status}

使用先前已保存的FLAIR原圖與回收權重、CPU PyTorch2.15.0+cpu、SMP0.6.0、batch1；測試程序只在記憶體指定檔案路徑，沒有修改正式模型設定或權重。
U-Net與PSPNet真實推論成功，但回收raw state_dict缺類別語意metadata，文獻計算維持mapping_unverified；不能以六通道自動當成已核對六類映射。
DeepLab真實推論與文獻模組回傳成功；未提供場址確認，因此年度分項仍為待確認，而非捏造固碳量。
SegFormer E26回收包不是此main舊載入器支援的HF save_pretrained格式，實測HTTP500。未拿舊版inference.py覆寫以掩蓋不相容，未改權重；這是尚未通過的相容性驗收。

## 未完成

Windows原有.venv/CUDA與當前權重無法直接存取；未停止或重啟使用者Flask程序。
真瀏覽器Chromium launch實際失敗（缺可執行檔），沒有真網站截圖。website_screenshots有失敗紀錄，不放示意圖冒充。
歷史版本、訓練時間軸及既有選區功能不在所提供main追蹤檔案中，無法聲稱已驗收其保留；本輪另提供共用ID-mask文獻選區重計算。
結論：計算/契約測試通過，不等於整體驗收通過；不可合併正式main。
''')
write('UPDATE_REPORT.md','''# plant2CO2 Literature Carbon V2 更新報告

## 基礎與備份

本次唯一程式基礎：使用者從本機main發布至feature/literature-carbon-v2的提交 **eef71866abf760cd4d5aa5bbf688b9a142415acd**，原提交訊息fix: use true full-size image clipping for comparison slider。
使用者同步建立backup/main-before-literature-v2-20261210，起點相同。此為Git已提交程式的備份，不包含未追蹤權重/資料/虛擬環境的完整磁碟備份。
使用者先前稱11/25版本，實際收到提交為eef7186；報告依實際SHA記錄，不以口述日期替代。GitHub正式main仍為4114b3a290461cdf1963c7bb89c3c1e72c72b1ee，與本機有分歧；本輪不更新或合併它。
沒有切換literature-carbon-by-class，沒有合併PR16，沒有搬用其他分支app.py/inference.py/index.html，沒有刪除分支或強制推送。

## 修改

- carbon_literature.py：共用原始ID/歷史語意映射、Ignore、尺度、條件與分項計算；不提供跨碳庫總量。
- carbon_coefficient_sources.json：原始C數值、換算、作者/題名/DOI/表格、面積、碳庫、適用性、核對與啟用狀態；任意係數輸入被拒絕。
- inference.py：只修改文獻計算、原始ID遮罩保存、Ignore統計、映射閘門與相關顯示統計；不改模型建構或前處理，不改權重。
- app.py：接收場址/尺度、停用舊係數、加入文獻來源與伺服器端原始mask重計算API，綁定analysis_id，選區用原始像素座標。
- templates/index.html、static/literature.js：保留原綠色CSS、上傳與滑軌Mask/Overlay，將係數區替換為條件確認及分項表，來源可展開、加入實際四模型逐一分析與文獻選區表；新圖片清空條件，延遲回應不污染新圖。
- tests：公式、API與前端資料切換契約；README及本目錄交付文件。

已停止原草生/耕作/果園中點、任意係數與總植被×單一係數的執行路徑。歷史實驗數值及訓練檔案未修改；舊研究結果若在其他資料夾，仍應標記legacy情境法，不能重新解讀為V2文獻量。

## 文獻與簡報

完整書目/原值/換算/定位/限制及與使用者提供簡報參數表的差異，見CARBON_LITERATURE.md與carbon_coefficient_audit.csv。
草本上下限、樹木條件參考與作物分類閘門已落實；灌木候選值不計算。未知值null，不以0替代；只有已確認的一年生作物條件分項可出現明確0。

## 功能盤點與驗收限制

提供的main只有17個追蹤檔案，網站原路由為首頁、status、outputs、analyze；沒有Git追蹤的歷史模型版本/訓練時間軸/歷史類別切換/四模型同頁比較/選區程式。不能承諾未取得的本機未追蹤功能已完整保留，也不從別的分支補蓋。
既有四模型選項、上傳、原圖、Mask、Overlay、滑軌、模型mIoU資訊保留；本次增加的是實際同圖逐模型分析與文獻選區重算，不新增假的訓練版本或評估資料。
45個Python測試及前端8類契約通過；四模型真實HTTP嘗試結果含SegFormer失敗，細節見TEST_RESULTS.md。Windows/GPU及真瀏覽器畫面仍未完成，**不可宣稱全部驗收通過或合併main**。

## 啟動

本機需先安全取得功能分支並確認未提交檔案不會被覆寫；使用原有環境，不重新安裝CUDA或PyTorch：
```powershell
cd "C:\\Users\\wxes1\\OneDrive\\桌面\\plant2CO2"
git fetch origin
git switch feature/literature-carbon-v2
.\\.venv\\Scripts\\python.exe -m unittest discover -s tests -v
.\\.venv\\Scripts\\python.exe -m flask --app app run --host 0.0.0.0 --port 5000
```
切換如被未追蹤檔案或修改阻擋，停止，不使用force、reset或clean。本輪沒有直接操作Windows程序；若5000仍有服務，須先查明PID/命令屬於本專案，再停止，不一次終止所有python。
網站底部與/api/status會顯示Literature Carbon V2及執行中Git commit；以此驗收，不能只看網址相同就認定已更新。
''')
write('CHANGELOG.md','# 本輪變更\n\n從使用者發布main的eef7186衍生功能分支，未改正式main。統一類別文獻計算；禁舊情境/任意係數；條件及土地面積閘門；原始ID Mask及Ignore；分項、不加總；前端切換防舊值；公式/API/前端契約與真實HTTP紀錄。沒有訓練、權重、資料、虛擬環境或歷史實驗變更。\n')
env={'platform':platform.platform(),'python':sys.version,'base_commit':'eef71866abf760cd4d5aa5bbf688b9a142415acd','windows_local_access':False,'actual_http':actual.get('platform'),'torch':actual.get('torch'),'cuda':actual.get('cuda')}
write('environment.json',json.dumps(env,ensure_ascii=False,indent=2))
print('Reports generated; production acceptance NOT passed')
