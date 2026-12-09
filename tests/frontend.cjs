const fs=require('fs'),vm=require('vm'),assert=require('assert'),path=require('path');
const {parseHTML}=require(process.env.LINKEDOM_PATH||'linkedom');
const root=path.resolve(__dirname,'..');
async function run(){
 const {document}=parseHTML(fs.readFileSync('/tmp/lit_current_ui_index.html','utf8'));
 function select(node){let v=node.querySelector('option')?.value||'';Object.defineProperty(node,'value',{get:()=>v,set:x=>v=String(x)});}
 document.querySelectorAll('select').forEach(select);const create=document.createElement.bind(document);document.createElement=tag=>{const n=create(tag);if(tag==='select')select(n);return n;};
 const sent=[];let seq=0;
 const a={mapping_verified:true,classes:Array.from({length:6},(_,i)=>({class_name:'fixture'+i,pixels:4,coverage_pct:100/6,projection_area_m2:.16,coefficient_kg_co2_m2_year:null,calculation_area_m2:null,annual_reference_kg_co2:null,message:'待確認'})),vegetation_area_m2:.64};
 const c={document,console,FormData,Blob,URL,location:{hash:''},region:{reset(){},async load(){}},fetch:async(url,options)=>{
  if(url==='/api/model-versions')return{ok:true,json:async()=>({versions:['deeplabv3plus','unet','pspnet','segformer'].map(model=>({model,id:'best',label:'fixture',enabled:true}))})};
  if(url==='/api/literature/sources')return{ok:true,json:async()=>({references:{}})};
  if(url==='/api/literature/recalculate')return{ok:true,json:async()=>({success:true,literature_analysis:a})};
  assert.equal(url,'/api/analyze');sent.push(Object.fromEntries(options.body));return{ok:true,json:async()=>({success:true,analysis_id:'fixture'+(++seq),class_stats:[],model:'fixture',inference_time:1,vegetation_pct:66.6,vegetation_area_m2:.64,mask_url:'/fixture.png',overlay_url:'/fixture.png',literature_analysis:a,num_classes:6})};
 }};c.window=c;const context=vm.createContext(c);
 for(const f of ['literature-ui.js','four-model.js'])vm.runInContext(fs.readFileSync(path.join(root,'web/static',f),'utf8'),context);
 for(let i=0;i<8;i++)await new Promise(setImmediate);
 assert.equal(document.getElementById('fourModelGrid').children.length,4);
 document.getElementById('gsd').value='20';
 await vm.runInContext('currentFile=new Blob(["explicit API fixture"]);runModels(activeModels())',context);
 assert.equal(sent.length,4);for(const r of sent){assert(!('carbon_coefficient' in r));assert(r.site_conditions);assert.equal(r.gsd,'20');}
 assert.equal(document.getElementById('literatureRows').children.length,6);
 document.getElementById('litTree').checked=true;
 await vm.runInContext('literatureUI.onChange()',context);
 assert.equal(document.getElementById('literatureRows').children.length,6);
 document.getElementById('reset').onclick();assert(!document.getElementById('litTree').checked);assert(document.getElementById('literatureRows').textContent.includes('待分析'));
 console.log(JSON.stringify({passed:true,scope:'current full website scripts with DOM/API fixtures; not browser rendering',checks:['four model cards preserved','no legacy coefficient submitted','shared site conditions','six class table','condition recalculation','new/reset image clears confirmations']}));
}
run().catch(e=>{console.error(e);process.exitCode=1;});
