// Usage: node test_timeline.cjs /path/to/chrome-headless-shell /path/to/timeline.html
const assert = require("node:assert/strict");
const {spawn} = require("node:child_process");
const {pathToFileURL} = require("node:url");
const [chrome, page] = process.argv.slice(2);
const child = spawn(chrome, ["--no-sandbox","--disable-gpu","--remote-debugging-port=0",
    pathToFileURL(page).href], {stdio:["ignore","ignore","pipe"]});
const timeout = setTimeout(() => { child.kill(); process.exitCode = 1; }, 12000);

async function endpoint(){
  return new Promise((resolve,reject)=>{
    child.once("error",reject);
    child.once("exit",()=>reject(new Error("Chrome exited")));
    child.stderr.on("data",buf=>{
      const m=String(buf).match(/DevTools listening on ws:\/\/127\.0\.0\.1:(\d+)\//);
      if(m)resolve("http://127.0.0.1:"+m[1]);
    });
  });
}

(async()=>{
  const base=await endpoint();
  const [target]=await (await fetch(base+"/json/list")).json();
  const ws=new WebSocket(target.webSocketDebuggerUrl);
  await new Promise((ok,fail)=>{
    ws.addEventListener("open",ok,{once:true});ws.addEventListener("error",fail,{once:true});
  });
  let seq=0;
  async function evaluate(expression){
    const id=++seq;
    return new Promise((resolve,reject)=>{
      function on(e){
        const x=JSON.parse(e.data);
        if(x.id!==id)return;
        ws.removeEventListener("message",on);
        if(x.result?.exceptionDetails || x.error)reject(x);
        else resolve(x.result.result.value);
      }
      ws.addEventListener("message",on);
      ws.send(JSON.stringify({id,method:"Runtime.evaluate",params:{expression,returnByValue:true,awaitPromise:true}}));
    });
  }
  assert.ok(await evaluate("(async()=>{while(!document.querySelector('#plot rect'))await new Promise(r=>setTimeout(r,20));return document.querySelectorAll('#plot rect').length;})()") > 0);
  assert.match(await evaluate("placement.value='P/DV';placement.dispatchEvent(new Event('input'));summary.textContent"), /^P\/DV · Final answer/);
  assert.match(await evaluate("request.value='1';request.dispatchEvent(new Event('input'));cursor.value='0.5';cursor.dispatchEvent(new Event('input'));summary.textContent"), /Cursor [1-9]/);
  assert.ok(await evaluate("document.querySelectorAll('#plot rect title').length")>0);
  ws.close();
  console.log("Matched request, placement, and cursor controls rendered and updated.");
})().catch(e=>{console.error(e);process.exitCode=1}).finally(()=>{clearTimeout(timeout);child.kill()});
