"""Shared entry point for best models, historical stages and rectangular ROIs."""
from collections import OrderedDict
from pathlib import Path
import uuid
import numpy as np
from PIL import Image
from flask import Blueprint, jsonify, request
from carbon_literature import calculate_literature, canonical_mask, references, validate_conditions

METHOD='literature_by_class_v2'
contexts=OrderedDict()
literature_api=Blueprint('literature_api',__name__)

def evaluate(mask,labels,gsd,conditions=None):
    try:return calculate_literature(mask,gsd,labels,conditions)
    except ValueError as exc:
        if '映射' not in str(exc):raise
        return {'classes':[],'mapping_verified':False,'annual_total_kg_co2':None,
                'total_status':'mapping_unverified','message':'此歷史版本的六類語意映射待確認；不計算文獻參考量。'}

def attach(result,output,gsd,conditions=None):
    conditions=validate_conditions(conditions)
    path=Path(output)/result['class_id_mask_filename']
    with Image.open(path) as image:mask=np.asarray(image)
    analysis=evaluate(mask,result.get('id2label',{}),gsd,conditions)
    token=uuid.uuid4().hex
    contexts[token]=(path,result.get('id2label',{}))
    while len(contexts)>256:contexts.popitem(last=False)
    result.update(analysis_id=token,literature_analysis=analysis,carbon_method=METHOD,
                  class_id_mask_url='/outputs/'+path.name,literature_version='Literature Carbon V2 / organized UI')
    for key in ['carbon_coefficient','carbon_sink_kg_co2e','carbon_sink_kg_co2e_per_year','carbon_formula']:
        result.pop(key,None)
    return result

@literature_api.get('/api/literature/sources')
def sources():return jsonify(success=True,**references())

@literature_api.post('/api/literature/recalculate')
def recalculate():
    try:
        data=request.get_json(silent=True)
        if not isinstance(data,dict) or set(data)-{'analysis_id','gsd','site_conditions','roi'}:raise ValueError('文獻計算請求格式錯誤')
        context=contexts.get(data.get('analysis_id'))
        if context is None:return jsonify(success=False,message='分析已過期，請重新分析影像'),404
        path,labels=context
        with Image.open(path) as image:mask=np.asarray(image)
        roi=data.get('roi')
        if roi is not None:
            if not isinstance(roi,list) or len(roi)!=4 or any(type(x) is not int for x in roi):raise ValueError('選區須為四個整數')
            x,y,w,h=roi
            if x<0 or y<0 or w<=0 or h<=0 or x+w>mask.shape[1] or y+h>mask.shape[0]:raise ValueError('選區超出原始影像')
            mask=mask[y:y+h,x:x+w]
        result=evaluate(mask,labels,data.get('gsd'),data.get('site_conditions'))
        return jsonify(success=True,literature_analysis=result)
    except (ValueError,TypeError) as exc:return jsonify(success=False,message=str(exc)),400
