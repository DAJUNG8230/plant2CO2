/* Coefficients and calculations are supplied only by the shared backend. */
(() => {
  const $ = id => document.getElementById(id);
  const models = ['unet', 'deeplabv3plus', 'pspnet', 'segformer'];
  const results = new Map();
  let generation = 0, busy = false;
  const lockInputs = value => ['gsd','scaleSource','grassConfirmed','treesConfirmed','treeBasisConfirmed','cropConfirmed','cropType','grassArea','cropArea','roiX','roiY','roiW','roiH','refreshLiterature'].forEach(id=>$(id).disabled=value);
  const show = (value, digits=3) => value == null ? '待確認' : Number(value).toLocaleString('zh-TW',{maximumFractionDigits:digits});
  const interval = values => !values ? '待確認' : values.map(v=>show(v,6)).join(' ～ ');
  const cell = (row,text) => {const c=document.createElement('td');c.textContent=text;row.appendChild(c);return c;};
  const resetConditions = () => {
    ['grassConfirmed','treesConfirmed','treeBasisConfirmed','cropConfirmed'].forEach(id=>$(id).checked=false);
    ['grassArea','cropArea'].forEach(id=>$(id).value='');$('cropType').value='unknown';
  };
  const clearStats = () => {
    ['vegRate','vegArea','carbon','time','modelName','encoderName'].forEach(id=>$(id).textContent='—');
    $('dynamicClasses').replaceChildren();$('literatureRows').replaceChildren();$('fourModelResults').replaceChildren();
  };
  function conditions() {
    return {grass_conditions_confirmed:$('grassConfirmed').checked,grass_area_m2:$('grassArea').value||null,
      tree_conditions_confirmed:$('treesConfirmed').checked,tree_projection_basis_confirmed:$('treeBasisConfirmed').checked,
      crop_type:$('cropType').value,crop_conditions_confirmed:$('cropConfirmed').checked,crop_area_m2:$('cropArea').value||null};
  }
  function roi() {
    const values=['roiX','roiY','roiW','roiH'].map(id=>$(id).value);
    if(values.every(v=>v===''))return null;
    if(values.some(v=>v==='')||values.some(v=>!Number.isInteger(Number(v))))throw Error('請填完整整數選區 x、y、寬、高');
    return values.map(Number);
  }
  function rows(target,analysis) {
    target.replaceChildren();
    if(!analysis || !analysis.mapping_verified){const r=document.createElement('tr');cell(r,analysis?.message||'待分析／重新計算');target.appendChild(r);return;}
    analysis.classes.forEach(item=>{
      const r=document.createElement('tr');cell(r,item.class_name);cell(r,show(item.pixels,0));cell(r,item.coverage_pct==null?'待確認':show(item.coverage_pct)+'%');
      cell(r,show(item.projection_area_m2));
      cell(r,item.status==='excluded'?'不納入植被固碳':interval(item.coefficient_kg_co2_m2_year)+(item.status==='pending_literature'?'（候選，未啟用）':''));
      cell(r,show(item.calculation_area_m2));const c=cell(r,item.status==='excluded'?'不納入植被固碳':interval(item.annual_reference_kg_co2));
      const note=document.createElement('div');note.className='muted';note.textContent=item.message;c.appendChild(note);target.appendChild(r);
    });
  }
  function display(d) {
    const a=d.literature_analysis;
    $('vegRate').textContent=a?.mapping_verified?(show(a.vegetation_pct)+'%'):pct(d.vegetation_pct);
    $('vegArea').textContent=a?.vegetation_area_m2==null?'待確認':show(a.vegetation_area_m2)+' m²';
    $('carbon').textContent='請見分項';$('time').textContent=show(d.inference_time)+' s';
    $('modelName').textContent=d.model;$('encoderName').textContent=d.encoder||'—';
    $('miou').textContent=d.validation_miou==null?'未提供':pct(d.validation_miou*100);
    $('mode').value='正式模型';$('note').textContent='模型推論完成；文獻計算依場址與類別映射確認。';
    $('dynamicClasses').replaceChildren();
    (d.class_stats||[]).forEach(c=>{const row=document.createElement('div');row.className='bar';row.textContent=c.label+'：'+show(c.pixels,0)+' px · '+show(c.pct)+'%';$('dynamicClasses').appendChild(row);});
    urls.mask=d.mask_url;urls.overlay=d.overlay_url;updateCompareImage();
    rows($('literatureRows'),a);
    $('literatureMessage').textContent=(roi()?'目前統計範圍：選區。':'目前統計範圍：全圖。')+(a?.message||'計算待確認');
  }
  function renderComparisons() {
    $('fourModelResults').replaceChildren();
    for(const [name,d] of results) {
      const block=document.createElement('div');block.className='lit-model';
      const h=document.createElement('h4');h.textContent=d.model;block.appendChild(h);
      const table=document.createElement('table');table.className='lit-table';
      const head=$('literatureRows').parentNode.querySelector('thead').cloneNode(true);table.appendChild(head);
      const body=document.createElement('tbody');table.appendChild(body);rows(body,d.literature_analysis);block.appendChild(table);$('fourModelResults').appendChild(block);
    }
  }
  async function recalculate(d, site, area, gsd) {
    const response=await fetch('/api/literature/recalculate',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({analysis_id:d.analysis_id,gsd:gsd||null,site_conditions:site,roi:area})});
    const body=await response.json();if(!response.ok||!body.success)throw Error(body.message||'重新計算失敗');return body.literature_analysis;
  }
  async function refresh() {
    if(busy)return;
    const token=++generation,site=conditions();let area;
    try{area=roi();}catch(e){for(const d of results.values())d.literature_analysis=null;rows($('literatureRows'),null);renderComparisons();$('vegArea').textContent='待確認';$('literatureMessage').textContent=e.message;return;}
    for(const d of results.values())d.literature_analysis=null;
    rows($('literatureRows'),null);renderComparisons();$('vegArea').textContent='待確認';
    for(const d of results.values()) {
      try{const a=await recalculate(d,site,area,$('gsd').value);if(token!==generation)return;d.literature_analysis=a;}
      catch(e){if(token!==generation)return;d.literature_analysis={message:e.message,mapping_verified:false};}
    }
    const selected=results.get($('model').value);if(selected)display(selected);renderComparisons();
  }
  async function run(names) {
    if(!currentFile||busy)return;
    const token=++generation,image=currentFile,gsd=$('gsd').value,source=$('scaleSource').value,site=conditions();
    let area;try{area=roi();}catch(e){$('literatureMessage').textContent=e.message;return;}
    busy=true;lockInputs(true);analyze.disabled=true;$('compareFour').disabled=true;$('progress').classList.remove('hidden');
    $('mode').value='分析中';const errors=[];
    try{
      for(const name of names) {
        if(token!==generation)return;
        results.delete(name);if(name===$('model').value){clearStats();urls.mask=null;urls.overlay=null;resultImg.removeAttribute('src');}
        const data=new FormData();data.append('image',image);data.append('model',name);data.append('gsd',gsd);data.append('scale_source',source);data.append('site_conditions',JSON.stringify(site));
        try{
          const r=await fetch('/api/analyze',{method:'POST',body:data}),d=await r.json();if(token!==generation)return;
          if(!r.ok||!d.success)throw Error(d.message||'分析失敗');
          if(area)d.literature_analysis=await recalculate(d,site,area,gsd);
          if(token!==generation)return;
          results.set(name,d);if(name===$('model').value)display(d);renderComparisons();
        }catch(e){errors.push(name+'：'+e.message);}
        $('progressFill').style.width=((names.indexOf(name)+1)/names.length*100)+'%';
      }
      if(token===generation&&errors.length)$('literatureMessage').textContent=errors.join('；');
    }finally{busy=false;lockInputs(false);analyze.disabled=!currentFile;$('compareFour').disabled=!currentFile;$('progress').classList.add('hidden');if(token===generation)$('mode').value=errors.length?'部分或全部分析失敗':'分析完成';}
  }
  const previousLoad=load;
  load=function(f){++generation;results.clear();resetConditions();clearStats();$('gsd').value='';$('scaleSource').value='manual';['roiX','roiY','roiW','roiH'].forEach(id=>$(id).value='');urls.mask=null;urls.overlay=null;previousLoad(f);$('compareFour').disabled=busy;};
  const previousReset=$('reset').onclick;
  $('reset').onclick=()=>{++generation;results.clear();resetConditions();clearStats();previousReset();$('compareFour').disabled=true;$('gsd').value='';$('scaleSource').value='manual';['roiX','roiY','roiW','roiH'].forEach(id=>$(id).value='');urls.mask=null;urls.overlay=null;};
  analyze.onclick=()=>run([$('model').value]);$('compareFour').onclick=()=>run(models);
  $('model').onchange=()=>{if(busy){++generation;clearStats();$('mode').value='模型已切換，請重新分析';return;}const d=results.get($('model').value);if(d){display(d);refresh();}else{clearStats();if(currentFile)run([$('model').value]);}};
  $('gsd').onchange=()=>{if($('scaleSource').value==='original_flair_confirmed'&&Number($('gsd').value)!==20)$('scaleSource').value='manual';resetConditions();refresh();};
  $('scaleSource').onchange=()=>{$('gsd').value=$('scaleSource').value==='original_flair_confirmed'?'20':'';resetConditions();refresh();};
  ['roiX','roiY','roiW','roiH'].forEach(id=>$(id).onchange=()=>{resetConditions();refresh();});
  ['grassConfirmed','treesConfirmed','treeBasisConfirmed','cropConfirmed','cropType','grassArea','cropArea'].forEach(id=>$(id).onchange=refresh);
  $('refreshLiterature').onclick=refresh;
  fetch('/api/literature/sources').then(r=>r.json()).then(data=>{
    $('sourceDetails').replaceChildren();
    for(const ref of Object.values(data.references)) {
      const p=document.createElement('section'),h=document.createElement('h4'),a=document.createElement('a');
      a.href=ref.url;a.target='_blank';a.rel='noopener';a.textContent=ref.authors.join(', ')+' ('+ref.year+') — '+ref.title;h.appendChild(a);p.appendChild(h);
      for(const text of ['原值：'+ref.original_values.join(' ～ ')+' '+ref.original_unit,'換算係數：'+interval(ref.coefficient_kg_co2_m2_year)+' kg CO2/m²/年','位置：'+ref.location,'面積基準：'+ref.area_basis,'碳庫：'+ref.carbon_pool,'條件：'+ref.conditions,'核對狀態：'+ref.verification]) {const line=document.createElement('p');line.className='muted';line.textContent=text;p.appendChild(line);}
      $('sourceDetails').appendChild(p);
    }
  }).catch(()=>{$('sourceDetails').textContent='文獻來源載入失敗；請重新整理。';});
})();
