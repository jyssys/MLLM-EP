"use strict";
// Offline DOM smoke test for the self-contained evidence file.
const assert=require("node:assert/strict");
const fs=require("node:fs");
const vm=require("node:vm");
const html=fs.readFileSync(process.argv[2],"utf8");
const scripts=[...html.matchAll(/<script([\s\S]*?)>([\s\S]*?)<\/script>/g)];
assert.equal(scripts.length,2);
assert.equal(scripts[0][1].includes('type="application/json"'),true);
assert.equal(scripts.some(x=>/\bsrc=/.test(x[1])),false);

class Element {
  constructor(tag) {this.tag=tag;this.children=[];this.textContent="";this.handlers={};this.style={};}
  get options() {return this.children;}
  append(...values) {
    this.children.push(...values);
    if (this.tag==="select"&&this.selected===undefined&&this.children.length) this.selected=0;
  }
  get value() {return this.tag==="select"?(this.children[this.selected]?.value??""):this.current;}
  set value(x) {
    if(this.tag==="select")this.selected=this.children.findIndex(c=>c.value===String(x));
    else this.current=String(x);
  }
  addEventListener(k,v) {this.handlers[k]=v;}
  replaceChildren() {this.children=[];this.selected=undefined;}
  text() {return this.textContent+" "+this.children.map(x=>x.text()).join(" ");}
}
const nodes=new Map(["filters","forecast","profile","actual","release-audit","sources","payload"].map(k=>[k,new Element("div")]));
nodes.get("payload").textContent=scripts[0][2];
const view=vm.createContext({document:{getElementById:k=>nodes.get(k),createElement:tag=>new Element(tag)}});
vm.runInContext(scripts[1][2],view);
const verified=vm.runInContext(`
  const checked={studies:0,policies:0,heldout:0};
  for(const s of evidence.studies){
    for(const [id,,get] of fields) filters[id].value=String(get(s));
    setStudies();
    filters.study.value=s.tag;
    setPolicies();
    if(!root("forecast").text().includes("PREDICTED"))throw Error("Missing forecast for "+s.tag);
    checked.studies++;
    for(const [k,p] of Object.entries(s.profiles)){
      filters.policy.value=k;
      render();
      if(!p.attempts&&!root("profile").text().includes("NOT_MEASURED"))throw Error("Missing evidence boundary");
      if(p.attempts&&!root("profile").text().includes("Profile reservation"))throw Error("Missing cost");
      checked.policies++;
    }
    if(s.heldout.length){
      if(!root("actual").text().includes("MEASURED_NATIVE_HELD_OUT"))throw Error("Missing locked results");
      filters.slo.value="decode";
      render();
      if(!root("actual").text().includes("reference metric"))throw Error("Decode mixed with main objective");
      filters.slo.value="reason";
      checked.heldout++;
    }else if(!root("actual").text().includes("NOT_MEASURED"))throw Error("Displayed unobserved Native evidence");
    if(s.release_audit&&!root("release-audit").text().includes("RETROSPECTIVE AS-OF DIAGNOSTIC"))
      throw Error("Missing historical evidence boundary");
  }
  checked;
`,view);
assert(verified.studies>0);
assert(verified.policies>0);
console.log("Offline DOM smoke passed:",verified);
