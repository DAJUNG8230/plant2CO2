"""Literature reference estimates; never a verified site carbon inventory."""
import math

FLAIR_SOURCE = "https://proceedings.neurips.cc/paper_files/paper/2023/hash/353ca88f722cdd0c481b999428ae113a-Abstract-Datasets_and_Benchmarks.html"
CATALOG = {
    2: {"name": "草本", "rate_c": [0.59 * 0.1, 3.82 * 0.1],
        "source": "Flude et al. (2022), Table 2", "url": "https://doi.org/10.3390/su141912423",
        "pool": "草坪土壤有機碳累積（未扣維護排放）",
        "basis": "符合文獻條件的實際草坪土地面積",
        "condition": "確認為適用的溫帶都市草坪及管理條件"},
    3: {"name": "灌木", "rate_c": [0.2, 0.2],
        "source": "Ren et al. (2025)", "url": "https://doi.org/10.3390/f16030536",
        "pool": "都市灌木研究樣本年度固碳參考值",
        "basis": "完整面積分母尚未核對",
        "condition": "不可直接使用模型灌木投影面積；暫不計算"},
    4: {"name": "樹木", "rate_c": [0.205, 0.205],
        "source": "Nowak et al. (2013)", "url": "https://doi.org/10.1016/j.envpol.2013.03.019",
        "pool": "美國都市樹木年度淨生物量固碳",
        "basis": "樹冠投影面積",
        "condition": "確認為美國都市樹木且適用文獻方法；不可無條件外推"},
}
IPCC_URL = "https://www.ipcc-tfi.iges.or.jp/public/2019rf/pdf/4_Volume4/19R_V4_Ch05_Cropland.pdf"
CROP = {
    "annual": {"name": "栽培植被（一年生）", "rate_c": [0., 0.],
        "source": "IPCC (2019), Vol. 4 Ch. 5 §5.2.1.1", "url": IPCC_URL,
        "pool": "持續耕作地年度生物量碳庫淨變化",
        "basis": "確認屬持續耕作的一年生作物地塊",
        "condition": "IPCC 預設方法；不代表無光合作用或無土壤碳匯"},
    "apple": {"name": "栽培植被（溫帶蘋果園）", "rate_c": [0.43 * 0.1, 0.43 * 0.1],
        "source": "IPCC (2019), Vol. 4 Ch. 5 Table 5.3", "url": IPCC_URL,
        "pool": "地上生物量年度增長（未扣移除；非淨固碳）",
        "basis": "確認適用的實際果園土地面積",
        "condition": "確認為適用的溫帶蘋果園與生長階段"},
}

def positive(value, name):
    try:
        n = float(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{name} 必須為有限正數") from None
    if not math.isfinite(n) or n <= 0:
        raise ValueError(f"{name} 必須為有限正數")
    return n

def validate_gsd(value, source):
    n = positive(value, "GSD")
    if source not in ("flair_original", "verified_other"):
        raise ValueError("請確認影像尺度來源")
    if source == "flair_original" and n != 20:
        raise ValueError("原始 FLAIR GSD 必須為 20 cm/px")
    if not math.isfinite((n / 100) ** 2) or (n / 100) ** 2 == 0:
        raise ValueError("GSD 超出可計算範圍")
    return n

def reference_row(spec, class_id, area, status):
    rate = [v * 44 / 12 for v in spec["rate_c"]]
    result = None if area is None else [area * v for v in rate]
    if result is not None and not all(math.isfinite(v) for v in result):
        raise ValueError("文獻參考量超出可計算範圍")
    return {**spec, "class_id": class_id, "rate_kg_co2_m2_year": rate,
            "area_used_m2": area, "reference_kg_co2_year": result, "status": status}

def evaluate_references(class_stats, gsd_cm, context=None):
    context = context or {}
    pixel_area = (positive(gsd_cm, "GSD") / 100) ** 2
    ids = {int(row["id"]): row for row in class_stats}
    if set(ids) != set(range(6)) or len(class_stats) != 6:
        raise ValueError("需要完整六類標籤")
    areas = {}
    for i, row in ids.items():
        pixels = row["pixels"]
        if isinstance(pixels, bool) or not isinstance(pixels, int) or pixels < 0:
            raise ValueError("像素數必須為非負整數")
        areas[i] = pixels * pixel_area
    total = sum(areas.values())
    if not math.isfinite(total) or total <= 0:
        raise ValueError("無效影像面積")
    def confirmed_area(key, flag):
        if not context.get(flag):
            return None
        area = positive(context.get(key), "確認地塊面積")
        if area > total + 1e-8:
            raise ValueError("確認地塊面積不可超過影像總面積")
        return area
    rows = [
        {"class_id": i, "name": name, "status": "不納入植被固碳；不代表土壤碳為零",
         "rate_kg_co2_m2_year": None, "reference_kg_co2_year": None, "area_used_m2": None}
        for i, name in [(0, "裸地"), (1, "其他非植被")]
    ]
    grass = confirmed_area("grass_area", "grass_confirmed")
    rows.append(reference_row(CATALOG[2], 2, grass, "文獻參考區間" if grass is not None else "需確認草坪土地面積與適用條件"))
    rows.append(reference_row(CATALOG[3], 3, None, "待核對面積分母，禁止直接計算"))
    tree = areas[4] if context.get("tree_confirmed") else None
    rows.append(reference_row(CATALOG[4], 4, tree, "文獻參考量" if tree is not None else "需確認美國都市樹木及適用條件"))
    crop_type = context.get("crop_type", "")
    if crop_type not in ("", "annual", "apple"):
        raise ValueError("未知作物類型")
    for key, spec in CROP.items():
        area = confirmed_area("crop_area", "crop_confirmed") if crop_type == key else None
        rows.append(reference_row(spec, 5, area, "文獻參考量" if area is not None else "需確認作物類型、地塊面積與適用條件"))
    return {"class_areas_m2": areas, "rows": rows, "total_reference_kg_co2_year": None,
            "method": "class_specific_literature_reference",
            "warning": "不同碳庫、面積分母及淨／毛增長定義不可直接加總；不是實測碳匯或完整 CO2e 盤查。"}
