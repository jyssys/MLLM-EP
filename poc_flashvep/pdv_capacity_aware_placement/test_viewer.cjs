"use strict";
// Offline DOM smoke test; the deliverable itself has no browser dependencies.
const assert=require("node:assert/strict");
const fs=require("node:fs");
const vm=require("node:vm");
const html=fs.readFileSync(process.argv[2],"utf8");
const scripts=[...html.matchAll(/<script([\s\S]*?)>([\s\S]*?)<\/script>/g)];
assert.equal(scripts.length,2);

class Element {
  constructor(tag) {this.tag=tag;this.children=[];this.textContent="";this.value="";this.handlers={};}
  get options() {return this.children;}
  append(child) {this.children.push(child);if(this.tag==="select"&&this.children.length===1)this.selected=0;}
  get value() {return this.tag==="select" && this.selected!==undefined ?
                      (this.children[this.selected]?.value||"") : this.current;}
  set value(x) {if(this.tag==="select"){this.selected=this.children.findIndex(c=>c.value===x);}
                else this.current=x;}
  addEventListener(k,v) {this.handlers[k]=v;}
  replaceChildren() {this.children=[];this.selected=undefined;}
  scrollIntoView() {}
  text() {return this.textContent+this.children.map(x=>x.text()).join(" ");}
}
const known=new Map();
for(const k of ["filters","summary","evidence","trace-detail","candidate-detail","detail","pdv-data"])
  known.set(k,new Element("div"));
known.get("pdv-data").textContent=scripts[0][2];
const tbody=new Element("tbody");
const doc={createElement:tag=>new Element(tag),getElementById:k=>known.get(k),querySelector:()=>tbody};
const context=vm.createContext({document:doc});
vm.runInContext(scripts[1][2],context);
assert(known.get("summary").text().includes("No-replay recommendation"));
assert(known.get("evidence").text().includes("PREDICTION"));
assert(tbody.children.length>0);
const first=tbody.children[0].children[0].children[0];
first.handlers.click();
assert(known.get("candidate-detail").text().includes(first.textContent));
for(const wrap of known.get("filters").children) {
  const select=wrap.children[1];
  if(select.options.length>1) {
    select.value=select.options.at(-1).value;
    select.handlers.change();
    assert(tbody.children.length>0);
  }
}
const views=vm.runInContext(`
  for(const expected of data.cases) {
    for(const [id,,value] of filters) {
      controls[id].value=String(value(expected));
      refresh();
    }
    controls.name.value=expected.name;
    refresh();
    if(active!==expected) throw Error('Cannot select the frozen decision: '+expected.name);
    for(const measured of expected.reports) {
      controls.trial.value=measured.name;
      refresh(true);
      if(trial!==measured) throw Error('Cannot select the measured start: '+measured.name);
    }
    if(!expected.reports.length && trial) throw Error('Unmeasured decision displays a measured start');
  }
  data.cases.length;
`,context);
console.log('Self-contained viewer DOM smoke passed for '+views+' decision views.');
