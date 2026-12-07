// Verify local viewer control wiring on real embedded evidence. This mock
// does not qualify browser rendering or canvas performance.
import assert from "node:assert/strict";
import fs from "node:fs";
import vm from "node:vm";

const html=fs.readFileSync(process.argv[2],"utf8");
const inline=html.match(/<script>([\s\S]+)<\/script>/)[1];
const empty=()=>{};
const context=new Proxy({},{
  get:(o,key)=>o[key]??empty,
  set:(o,key,value)=>(o[key]=value,true)
});
function element(type="div"){
  return {value:"",style:{},children:[],textContent:"",
    append(...xs){this.children.push(...xs);if(type==="select"&&!this.value&&xs[0])this.value=xs[0].value;},
    replaceChildren(){this.children=[];if(type==="select")this.value="";},
    getBoundingClientRect(){return {width:900};},getContext(){return context;}};
}
const ids=new Map([...html.matchAll(/<(\w+)[^>]*\bid="([^"]+)"/g)].map(m=>[m[2],element(m[1])]));
ids.get("length").value="all";
const sandbox={document:{getElementById:k=>ids.get(k),createElement:t=>element(t)},
  window:{addEventListener:empty},devicePixelRatio:1,innerWidth:930};
vm.runInNewContext(inline,sandbox);
assert(ids.get("run").children.length>=1,"The viewer opens with actual available runs.");
ids.get("request").value="0";ids.get("request").onchange();
ids.get("focus").onclick();ids.get("reset").onclick();
assert.match(ids.get("details").textContent,/SHA-256/);
ids.get("length").value="long";ids.get("length").onchange();
if(ids.get("run").children.length===0)
  assert.match(ids.get("stats").textContent,/No measured trace/);
ids.get("length").value="all";ids.get("length").onchange();
assert(ids.get("run").children.length>=1);
const data=JSON.parse(inline.match(/^const runs=(.*);$/m)[1]);
const first=data.findIndex((r,i)=>r.arrival_key&&data.some((x,j)=>i!==j&&x.arrival_key===r.arrival_key));
if(first>=0){
  const mate=data.findIndex((x,j)=>j!==first&&x.arrival_key===data[first].arrival_key);
  ids.get("run").value=String(first);ids.get("run").onchange();
  ids.get("request").value="1";ids.get("window").value=2;ids.get("scrubber").value=1;
  ids.get("run").value=String(mate);ids.get("run").onchange();
  assert.equal(ids.get("request").value,"1");
  assert.equal(Number(ids.get("window").value),2);
  assert.equal(Number(ids.get("scrubber").value),1);
}
for(const option of ids.get("model").children.slice(1)){
  ids.get("model").value=option.value;ids.get("model").onchange();
  assert(ids.get("run").children.length>=1);
}
console.log("Measured trace filter, request selection, scrubber window, and empty state: OK");
