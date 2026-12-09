/* Execute the generated dashboard's real script in a minimal DOM adapter.
   This is a script-contract test, not a claim of real-browser rendering. */
const fs=require('fs'),vm=require('vm'),assert=require('node:assert/strict');
const file=process.argv[2];if(!file)throw new Error('Pass generated HTML path');
const html=fs.readFileSync(file,'utf8');
const json=html.match(/<script id="reviewData" type="application\/json">([\s\S]*?)<\/script>/)[1];
const script=[...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].at(-1)[1];
const nodes=new Map();
const node=id=>{if(!nodes.has(id))nodes.set(id,{textContent:'',innerHTML:'',value:''});return nodes.get(id);};
node('reviewData').textContent=json;node('metric').value='miou';node('model').value='unet';
const context=vm.createContext({document:{getElementById:node},console});
vm.runInContext(script,context);
const data=JSON.parse(json);
assert.equal(data.models.length,4);
for(const model of data.models){node('model').value=model.id;node('model').onchange();assert.equal(node('selectedMiou').textContent,model.miou.toFixed(4)+'%');assert.equal((node('classRows').innerHTML.match(/<tr>/g)||[]).length,6);}
for(const metric of ['miou','coverage_mae','area_mae','scenario_mae']){node('metric').value=metric;node('metric').onchange();assert.equal((node('metricChart').innerHTML.match(/<rect /g)||[]).length,4);assert(!/NaN|Infinity/.test(node('metricChart').innerHTML));}
assert(node('uncertaintyText').textContent.includes('區間包含0'));
assert(!/<script[^>]+src=/.test(html));
console.log(JSON.stringify({status:'PASS',model_switches:4,metric_switches:4,rows_per_model:6,self_contained:true,real_browser_rendering_verified:false}));
