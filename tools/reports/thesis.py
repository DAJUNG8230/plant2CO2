
# Resolve shared imports from the project root after directory classification.
import sys as _sys
import os as _os
from pathlib import Path as _Path
_project_root = next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())
_sys.path.insert(0, str(_project_root))
from project_paths import PROJECT_ROOT, checkpoint_path, configure_imports
configure_imports()
if __name__ == "__main__":
    _os.chdir(PROJECT_ROOT)
from pathlib import Path
import csv
from docx import Document
from docx.shared import Cm,Pt,RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.enum.text import WD_ALIGN_PARAGRAPH
import pypdfium2 as pdf
root=Path.cwd()
data=root/'runs/evaluation/common_20_cases/results_rerun'
out=root/'docs/reports'
d=Document(); sec=d.sections[0]
sec.page_width=Cm(21);sec.page_height=Cm(29.7);sec.left_margin=sec.right_margin=Cm(2.4);sec.top_margin=sec.bottom_margin=Cm(2)
for key,sz in [('Normal',11),('Title',21),('Heading 1',16),('Heading 2',13)]:
 st=d.styles[key];st.font.name='Times New Roman';st.font.size=Pt(sz);st.font.color.rgb=RGBColor(0,0,0)
 st.element.get_or_add_rPr().rFonts.set(qn('w:eastAsia'),'新細明體')
st=d.styles['Normal'];st.paragraph_format.space_after=Pt(6);st.paragraph_format.line_spacing=1.35
footer=sec.footer.paragraphs[0];footer.alignment=WD_ALIGN_PARAGRAPH.CENTER
fld=OxmlElement('w:fldSimple');fld.set(qn('w:instr'),'PAGE');footer._p.append(fld)
def head(s,new=False):
 p=d.add_heading(s,1);p.paragraph_format.page_break_before=new
def para(s):
 p=d.add_paragraph(s);p.paragraph_format.first_line_indent=Cm(.78)
def caption(s):
 p=d.add_paragraph(s);p.alignment=WD_ALIGN_PARAGRAPH.CENTER
def picture(path,w=None,h=None):
 p=d.add_paragraph();p.alignment=WD_ALIGN_PARAGRAPH.CENTER
 p.add_run().add_picture(str(path),width=Cm(w) if w else None,height=Cm(h) if h else None)
def table(rows):
 t=d.add_table(rows=0,cols=len(rows[0]));t.style='Light Shading Accent 1';t.autofit=True
 for row in rows:
  for cell,v in zip(t.add_row().cells,row):
   cell.text=v
   for p in cell.paragraphs:
    p.paragraph_format.space_after=Pt(3);p.paragraph_format.space_before=Pt(3)
def read(file):
 with (data/file).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
d.add_paragraph('航照影像植被分割與面積估算之模型比較','Title')
head('1　資料與評估方法')
para('本研究比較四種語意分割模型在相同航照影像上辨識地表類別與估算植被面積的表現。評估採用 FLAIR 共同驗證子集。該資料集的航照影像地面取樣距離為 20 cm [1]。共同子集共有 200 張影像，其中 195 張具有有效參考標註，共計 43,430,852 個有效像素。所有模型均使用相同的有效像素範圍計分。')
para('本次以共同評估包 [2] 內的既有預測遮罩重新計分。U-Net 使用 Comparison 版本，DeepLabV3+ 使用網站 v4，PSPNet 使用第 46 個訓練週期的權重，SegFormer 使用 v3。參考標註分為裸土、其他非植被、草本、灌木、樹木及耕作地六類，其中後四類合併為植被。參考標註值 255 排除於計算之外。有效標註區內無法對應至六類的預測計為分類錯誤。')
d.add_heading('1.1　像素分類與面積誤差',2)
para('將全體有效像素累加為混淆矩陣。對每一類別，以 TP、FP 及 FN 分別表示正確辨識、誤判為該類及漏判該類的像素數。交並比 IoU = TP / (TP + FP + FN)，Dice = 2TP / (2TP + FP + FN)。精確率為 TP / (TP + FP)，召回率為 TP / (TP + FN)。六類宏平均對具有效標註的類別給予相同權重。某類有標註但模型從未預測該類時，其精確率在宏平均中以零計。')
para('植被二分類 IoU 將四種植被類別合併後計算。每像素對應 0.04 m²，每張影像的植被面積誤差等於預測與標註植被像素數之差乘以 0.04。先取每張影像誤差的絕對值，再對 195 張有效影像取平均，得到面積平均絕對誤差（MAE）。覆蓋率 MAE 則將每張的植被像素差除以該張有效像素數，以百分點表示。')
doc=pdf.PdfDocument(str(out/'pdf/plantco2_evaluation_20_cases.pdf'))
def chart(n):
 im=doc[n].render(scale=3).to_pil();im=im.crop((68,282,2460,1600))
 path=root/f'runs/reports/previews/thesis_chart_{n}.png';im.save(path);picture(path,w=16)
head('2　六類地表分類結果',True)
para('PSPNet 的六類宏平均 IoU 為 62.42%，U-Net 為 62.24%，兩者相差 0.18 個百分點（圖 1）。PSPNet 的宏平均 Dice 亦最高，為 74.94%。U-Net 的宏平均召回率則最高，為 78.57%。這些差距描述本驗證子集上的觀測值，本次評估未估計模型差異的信賴區間。')
chart(1);caption('圖 1　四模型的六類宏平均分類指標（%，數值越高越佳）')
caption('表 1　各地表類別的 IoU（%）')
rows=read('per_class_metrics.csv');names=['U-Net','DeepLabV3+','PSPNet','SegFormer']
table([['地表類別']+names]+[[s]+[f"{float(r['IoU'])*100:.2f}" for r in rows if int(r['class_id'])==i] for i,s in enumerate(['裸土','其他非植被','草本','灌木','樹木','耕作地'])])
head('3　植被面積估算與錯誤分析',True)
para('DeepLabV3+ 的植被二分類 IoU 為 94.71%，覆蓋率 MAE 為 3.50 個百分點，面積 MAE 為 197.24 m²，三項指標在本次評估中均為最佳（圖 2）。面積 MAE 表示每張影像在有效標註範圍內的平均絕對差值，仍會受到影像內相互抵銷的漏判與誤判影響。')
chart(2);caption('圖 2　像素與植被辨識表現，以及逐張計算的覆蓋率與面積誤差')
para('值得區分植被總面積與植被類別辨識。DeepLabV3+ 在有效區域內未預測任何灌木像素，灌木 IoU 為 0（表 1）。在 1,868,804 個灌木標註像素中，有 1,137,034 個被判為草本，562,745 個被判為樹木。這兩種錯誤都會降低灌木 IoU，但相應像素仍計入植被總面積。')
para('附錄圖 A1 顯示同一現象。該影像共有 3,176 個灌木標註像素，DeepLabV3+ 全數漏判。U-Net 正確辨識其中 2,161 個，另有 909 個非灌木像素被判為灌木，故該例灌木 IoU 為 52.90%。此例可用於判讀空間錯誤，各模型的整體表現則見圖 1 與圖 2。')
head('4　結果適用範圍',True)
para('四模型的比較採相同影像、標註與評分規則。依評估包之來源紀錄，200 張影像的檔名均列於 PSPNet 驗證清單，與其訓練清單無重疊。其餘三模型缺少完整訓練與選模清單，因此無法確認共同子集對所有模型皆為獨立測試資料。這些結果對應指定版本權重、六類標註與 FLAIR 驗證影像。')
para('若將成果用於碳匯估算，本實驗直接量測的是植被面積誤差。面積乘以年度碳匯係數所得的估算值仍受係數選取影響。本次資料沒有實測碳通量，也沒有目標 Google 地圖區域的獨立標註，因而無法量化上述兩個環節的誤差。')
d.add_heading('參考資料',2)
para('[1] Institut national de l’information géographique et forestière（IGN）. FLAIR #1 Dataset. https://github.com/IGNF/FLAIR/blob/main/FLAIR1/flair_1.md')
para('[2] plant2CO2 專題。四模型共同驗證資料與評估程式。研究資料包 plantco2_common_evaluation_20_cases.zip。圖表數值取自重新執行 evaluate_four_models_same_set.py 之輸出。')
d.add_heading('附錄案例抽樣與圖例',2)
para('評估程式依灌木、草本、樹木、耕作地輪替，以隨機種子 2026 從含該類標註的有效影像中抽取 20 張不重複案例。抽樣依據為參考標註，各模型誤差未參與選樣。各圖第一列為原圖、參考標註及圖例，下方四列為各模型結果。中欄紅色標示六類分類錯誤。右欄綠、橘、藍色分別表示灌木的正確辨識、誤判及漏判，灰色為忽略區。若灌木標註與預測皆為零，圖中以 nan 表示 IoU 無法定義。')
cases=read('selected_cases.csv')
for i in range(1,21):
 head(f'附錄 A　錯誤對照案例 {i:02d}',True)
 picture(data/'error_comparisons_20'/f'case_{i:02d}.png',h=21.6)
 r=next(r for r in cases if int(r['case'])==i)
 caption(f"圖 A{i}　四模型分割錯誤對照（{Path(r['image']).stem}）")
d.save(out/'plantco2_論文實驗結果.docx')
