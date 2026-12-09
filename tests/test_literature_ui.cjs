/* Real shipped scripts + LinkeDOM; explicit HTTP fixtures, NOT browser rendering. */
const fs=require('fs'),vm=require('vm'),assert=require('assert');
const {parseHTML}=require(process.env.LINKEDOM_PATH||'linkedom');
const path=require('path'),root=path.resolve(__dirname,'..');
const html=fs.readFileSync(path.join(root,'templates/index.html'),'utf8');
const {window}=parseHTML(html),document=window.document;
for(const select of document.querySelectorAll('select')){
 let value=select.querySelector('option')?.getAttribute('value')||'';
 Object.defineProperty(select,'value',{configurable:true,get:()=>value,set:v=>value=String(v)});
}
const requests=[];let seq=0,holdNext=false,release;
const analysis={mapping_verified:true,classes:Array.from({length:6},(_,i)=>({class_id:i,class_name:'class'+i,pixels:1,coverage_pct:100/6,projection_area_m2:.04,status:i<2?'excluded':'pending_conditions',coefficient_kg_co2_m2_year:i<2?null:[1],calculation_area_m2:null,annual_reference_kg_co2:null,message:'待確認'})),vegetation_pct:66.6,vegetation_area_m2:.16,message:'分項，不加總'};
const ctx={document,console,URL:{createObjectURL:()=> 'blob:test',revokeObjectURL:()=>{}},setTimeout:fn=>fn(),
 FormData:class{constructor(){this.fields={}}append(k,v){this.fields[k]=v}},
 fetch:async(url,opts={})=>{
  requests.push({url,opts});
  if(url==='/api/literature/sources')return{ok:true,json:async()=>({references:{}})};
  if(url==='/api/analyze'){
    if(holdNext){holdNext=false;await new Promise(resolve=>release=resolve);}
    return{ok:true,json:async()=>({success:true,analysis_id:'fixture'+(++seq),model:opts.body.fields.model,encoder:'fixture',vegetation_pct:66.6,inference_time:1,class_stats:[],mask_url:'/mask',overlay_url:'/overlay',literature_analysis:structuredClone(analysis)})};
  }
  if(url==='/api/literature/recalculate')return{ok:true,json:async()=>({success:true,literature_analysis:structuredClone(analysis)})};
  throw Error('Unexpected request '+url);
 },structuredClone};
vm.createContext(ctx);
for(const script of [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)])vm.runInContext(script[1],ctx);
vm.runInContext(fs.readFileSync(path.join(root,'static/literature.js'),'utf8'),ctx);
const $=id=>document.getElementById(id);
async function settle(){for(let i=0;i<12;i++)await new Promise(resolve=>setImmediate(resolve));}
(async()=>{
 vm.runInContext('load({name:"first.png"})',ctx);
 $('gsd').value='20';$('treesConfirmed').checked=true;$('treeBasisConfirmed').checked=true;
 await $('compareFour').onclick();await settle();
 const uploads=requests.filter(x=>x.url==='/api/analyze');assert.equal(uploads.length,4);
 assert.deepEqual(uploads.map(x=>x.opts.body.fields.model),['unet','deeplabv3plus','pspnet','segformer']);
 for(const r of uploads){assert.equal(r.opts.body.fields.gsd,'20');assert.equal(JSON.parse(r.opts.body.fields.site_conditions).tree_conditions_confirmed,true);assert(!('carbon_coefficient' in r.opts.body.fields));}
 assert.equal($('literatureRows').children.length,6);assert.equal($('fourModelResults').children.length,4);
 vm.runInContext('load({name:"second.png"})',ctx);await settle();
 assert.equal($('treesConfirmed').checked,false);assert.equal($('treeBasisConfirmed').checked,false);assert.equal($('gsd').value,'');assert.equal($('cropType').value,'unknown');assert.equal($('literatureRows').children.length,0);assert.equal($('fourModelResults').children.length,0);
 $('gsd').value='10';await $('analyze').onclick();await settle();
 const last=requests.filter(x=>x.url==='/api/analyze').at(-1);assert.equal(last.opts.body.fields.image.name,'second.png');assert.equal(JSON.parse(last.opts.body.fields.site_conditions).tree_conditions_confirmed,false);
 $('model').value='unet';await $('model').onchange();await settle();assert(requests.filter(x=>x.url==='/api/analyze').some(x=>x.opts.body.fields.model==='unet'&&x.opts.body.fields.image.name==='second.png'));
 $('grassArea').value='1';$('grassConfirmed').checked=true;$('roiX').value='0';$('roiY').value='0';$('roiW').value='2';$('roiH').value='2';await $('roiW').onchange();await settle();
 assert.equal($('grassConfirmed').checked,false);assert.equal($('grassArea').value,'');
 const calc=requests.filter(x=>x.url==='/api/literature/recalculate').at(-1);assert.deepEqual(JSON.parse(calc.opts.body).roi,[0,0,2,2]);
 $('reset').onclick();assert.equal($('fourModelResults').children.length,0);assert.equal($('compareFour').disabled,true);
 vm.runInContext('load({name:"race-first.png"})',ctx);holdNext=true;
 const pending=$('analyze').onclick();await settle();
 vm.runInContext('load({name:"race-second.png"})',ctx);release();await pending;await settle();
 assert.equal($('literatureRows').children.length,0);assert.equal($('fourModelResults').children.length,0);
 console.log(JSON.stringify({passed:true,kind:'shipped JS DOM/API-fixture contract; NOT browser screenshot or real-model validation',checks:['four model shared scale/site','no arbitrary coefficient','six rows','new image clears confirmations/results/scale','model switch','ROI clears land areas','reset','late response cannot populate another image']}));
})().catch(e=>{console.error(e);process.exitCode=1});
