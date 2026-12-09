/* DOM behavior checks, not a substitute for a real-browser visual test. */
const fs = require('fs');
const path = require('path');
const vm = require('vm');
const assert = require('node:assert/strict');
const {parseHTML} = require('linkedom');
const root = path.resolve(__dirname,'../..');
async function check(rows) {
  const {document} = parseHTML(fs.readFileSync(path.join(root,'web/templates/index.html'),'utf8'));
  // Linkedom omits the browser's select.value setter. Supply only this DOM adapter.
  function adaptSelect(select) {
    let value = select.querySelector('option')?.value || '';
    Object.defineProperty(select,'value',{get(){return value;},set(v){value=String(v);}});
  }
  for (const select of document.querySelectorAll('select')) adaptSelect(select);
  const createElement=document.createElement.bind(document);
  document.createElement=tag=>{const element=createElement(tag);if(tag==='select')adaptSelect(element);return element;};
  const requests=[];
  const context=vm.createContext({document,console,FormData,Blob,URL,
    region:{reset(){},async load(){}},location:{hash:''},
    fetch:async (url,options)=>{
      if (url==='/api/model-versions') return {ok:true,json:async()=>({versions:rows})};
      requests.push({url,model:options.body.get('model'),scenario:options.body.get('scenario_id')});
      return {ok:true,json:async()=>({success:true,class_stats:[],vegetation_pct:50,vegetation_area_m2:10,
        carbon_sink_kg_co2e_per_year:4,inference_time:1,num_classes:6,model:'explicit DOM fixture',mask_url:'/fixture.png',overlay_url:'/fixture.png'})};
    }});
  vm.runInContext(fs.readFileSync(path.join(root,'web/static/four-model.js'),'utf8'),context);
  await new Promise(setImmediate);
  return {document,context,requests};
}
(async()=>{
  let test=await check([]);
  assert.equal(test.document.querySelectorAll('#fourModelGrid article').length,0);
  assert.equal(test.document.getElementById('analyze').disabled,true);
  const rows=['unet','deeplabv3plus','pspnet','segformer'].map(model=>({model,id:'best',enabled:true,label:'explicit DOM fixture'}));
  rows.push({model:'unet',id:'hidden',enabled:false,label:'hidden'});
  test=await check(rows);
  assert.equal(test.document.querySelectorAll('#fourModelGrid article').length,4);
  assert.equal(test.document.querySelector('#unetVersion').children.length,1);
  test.document.getElementById('gsd').value=20;
  test.document.getElementById('coeff').value=.4;
  test.document.getElementById('coeffPreset').value='0.40';
  await vm.runInContext('currentFile=new Blob(["explicit DOM fixture"]);runModels(activeModels())',test.context);
  assert.equal(test.requests.length,4);
  assert(test.requests.every(request=>request.scenario==='grass_cover'));
  assert.equal(test.document.getElementById('mode').value,'4 / 4 個模型完成');
  console.log(JSON.stringify({status:'PASS',checks:['empty catalog disables analysis','four available model cards','disabled versions hidden','batch sends selected scenario','dynamic completion count'],scope:'DOM simulation with explicit API fixtures, not real inference or browser rendering'}));
})().catch(error=>{console.error(error);process.exitCode=1;});
