"""Literature references, never a measured or additive ecosystem carbon balance."""
from decimal import Decimal, InvalidOperation
from pathlib import Path
import json
import numpy as np

VERSION = 'Literature Carbon V2'
CONFIG_PATH = Path(__file__).with_name('carbon_coefficient_sources.json')
_CONFIG = json.loads(CONFIG_PATH.read_text(encoding='utf-8'))
NAMES = ['裸地', '其他非植被', '草本', '灌木', '樹木', '栽培植被']
ALIASES = [
 {'bare soil','barren','裸地'},
 {'other non veg','other non vegetation','其他非植被'},
 {'herbaceous','herbaceous vegetation','grassland','草本','草地'},
 {'shrub','shrubs','brushwood','灌木'},
 {'trees','tree','coniferous','deciduous','coniferous trees','deciduous trees','樹木','針葉樹','闊葉樹'},
 {'cultivated','cultivated vegetation','栽培植被'},
]

def decimal_value(value, label, positive=False):
    if isinstance(value, bool):
        raise ValueError(label+'不可為布林值')
    try:
        number = Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError):
        raise ValueError(label+'必須是有限數值') from None
    if not number.is_finite() or number < 0 or (positive and number == 0):
        raise ValueError(label+'必須是有限的'+('正數' if positive else '非負數'))
    if number > Decimal('1e12'):
        raise ValueError(label+'超過可處理範圍')
    return number

def reference_coefficients(ref):
    """Convert original C mass only; no rounded display constants or CO2e."""
    factor = Decimal(44)/Decimal(12)
    if ref['original_unit'] == 'Mg C/ha/year':
        factor *= Decimal('0.1')
    elif ref['original_unit'] != 'kg C/m2/year':
        raise ValueError('未核對的原始單位')
    return [Decimal(v)*factor for v in ref['original_values']]

def references():
    result=json.loads(json.dumps(_CONFIG,ensure_ascii=False))
    for ref in result['references'].values():
        ref['coefficient_kg_co2_m2_year'] = [float(x) for x in reference_coefficients(ref)]
    return result

def canonical_mask(mask, labels):
    a=np.asarray(mask)
    if a.ndim != 2 or a.dtype.kind not in 'ui':
        raise ValueError('必須使用單通道整數 class-ID mask，不能使用彩色 Mask 或 Overlay')
    if not isinstance(labels,dict) or not labels:
        raise ValueError('歷史模型類別映射待確認')
    mapping={}
    for raw,label in labels.items():
        if str(raw) == '255':continue
        if not str(raw).isdigit():raise ValueError('類別ID格式錯誤')
        text=' '.join(str(label).lower().replace('-',' ').replace('_',' ').split())
        found=[i for i,names in enumerate(ALIASES) if text in names]
        if len(found)!=1:raise ValueError('歷史模型類別映射待確認：'+str(label))
        mapping[int(raw)]=found[0]
    if any(int(x) not in mapping for x in np.unique(a) if x!=255):
        raise ValueError('Mask包含未映射的模型類別')
    result=np.full(a.shape,255,dtype=np.uint8)
    for raw,canonical in mapping.items():result[a==raw]=canonical
    return result

def validate_conditions(conditions):
    if conditions is None:return {}
    if not isinstance(conditions,dict):raise ValueError('場址條件必須是物件')
    allowed={'grass_conditions_confirmed','grass_area_m2','tree_conditions_confirmed',
             'tree_projection_basis_confirmed','crop_type','crop_conditions_confirmed','crop_area_m2'}
    if set(conditions)-allowed:raise ValueError('不支援的場址或係數欄位')
    for key,value in conditions.items():
        if key.endswith('_confirmed') and type(value) is not bool:
            raise ValueError('場址確認必須是布林值')
    if conditions.get('crop_type','unknown') not in {'unknown','annual','temperate_apple'}:
        raise ValueError('未支援的作物類型')
    for key in ['grass_area_m2','crop_area_m2']:
        if conditions.get(key) not in (None,''):decimal_value(conditions[key],key)
    return dict(conditions)

def calculate_literature(mask, gsd_cm, class_labels, conditions=None):
    a=canonical_mask(mask,class_labels)
    conditions=validate_conditions(conditions)
    valid=a!=255;counts=np.bincount(a[valid],minlength=6)
    total=int(valid.sum())
    gsd=None if gsd_cm in (None,'') else decimal_value(gsd_cm,'GSD',positive=True)
    pixel_area=None if gsd is None else (gsd/Decimal(100))**2
    total_area=None if pixel_area is None else Decimal(total)*pixel_area
    rows=[]
    refs=_CONFIG['references']
    for i in range(6):
        area=None if pixel_area is None else Decimal(int(counts[i]))*pixel_area
        key={2:'grass',3:'shrub',4:'trees',5:'annual' if conditions.get('crop_type')=='annual' else 'apple'}.get(i)
        ref=refs.get(key)
        row={'class_id':i,'class_name':NAMES[i],'pixels':int(counts[i]),
             'coverage_pct':100*int(counts[i])/total if total else None,
             'projection_area_m2':float(area) if area is not None else None,
             'calculation_area_m2':None,'annual_reference_kg_co2':None,
             'status':'excluded' if i<2 else 'pending_conditions',
             'message':'不納入植被固碳；土壤碳另計' if i==0 else '不納入植被固碳' if i==1 else '場址、面積與適用條件待確認',
             'reference_key':key,'reference':ref,'coefficient_kg_co2_m2_year':None}
        if ref:row['coefficient_kg_co2_m2_year']=[float(x) for x in reference_coefficients(ref)]
        basis=None
        if i==3:
            row.update(status='pending_literature',message='文獻係數待確認；候選值不啟用計算')
        elif i==2 and conditions.get('grass_conditions_confirmed') is True and conditions.get('grass_area_m2') not in (None,''):
            basis=decimal_value(conditions['grass_area_m2'],'實際草坪土地面積')
        elif i==4 and conditions.get('tree_conditions_confirmed') is True and conditions.get('tree_projection_basis_confirmed') is True:
            basis=area
        elif i==5 and conditions.get('crop_type') in {'annual','temperate_apple'} and conditions.get('crop_conditions_confirmed') is True and conditions.get('crop_area_m2') not in (None,''):
            basis=decimal_value(conditions['crop_area_m2'],'實際作物地塊面積')
        if i>=2 and gsd is None and i!=3:
            row.update(status='pending_scale',message='影像尺度待確認；不計算投影面積或年度參考量')
        elif i>=2 and int(counts[i])==0 and i!=3:
            row.update(status='no_class_pixels',message='此有效範圍未辨識到該類；不以零值代替未確認的文獻參考量')
        elif basis is not None and i>=2 and ref['allow_calculation']:
            if basis<=0:raise ValueError('有辨識類別時，計算面積須大於零')
            if total_area is None or basis>total_area:raise ValueError('計算面積不可超過本次有效影像/選區面積')
            values=[basis*x for x in reference_coefficients(ref)]
            row.update(calculation_area_m2=float(basis),annual_reference_kg_co2=[float(x) for x in values],
                       status='conditional_reference',message='文獻條件參考量；非實際場址碳匯量測或完整CO2e盤查')
        rows.append(row)
    return {'version':VERSION,'classes':rows,'valid_pixels':total,'ignored_pixels':int((~valid).sum()),
            'vegetation_pixels':int(counts[2:].sum()),'vegetation_pct':100*int(counts[2:].sum())/total if total else None,
            'vegetation_area_m2':float(Decimal(int(counts[2:].sum()))*pixel_area) if pixel_area is not None else None,
            'gsd_cm_per_pixel':float(gsd) if gsd is not None else None,
            'pixel_area_m2':float(pixel_area) if pixel_area is not None else None,
            'annual_total_kg_co2':None,'total_status':'not_additive',
            'message':'目前提供各類文獻固碳參考量，完整年度碳匯總量尚待場址資料確認。',
            'units':'kg CO2/year; not a complete CO2e inventory',
            'site_confirmation':'使用者條件確認，不等同現地查驗',
            'mapping_verified':True}
