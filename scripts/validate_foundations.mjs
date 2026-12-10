import fs from 'node:fs';
import path from 'node:path';
import {createRequire} from 'node:module';
import {pathToFileURL} from 'node:url';
const root=process.cwd();
const req=createRequire(path.join(root,'site/package.json'));
const imp=async n=>await import(pathToFileURL(req.resolve(n)).href);
const {unified}=await imp('unified');
const {default:parse}=await imp('remark-parse');
const {default:math}=await imp('remark-math');
const {default:katex}=await imp('katex');
let processor=unified().use(parse).use(math);
try {processor=processor.use((await imp('remark-gfm')).default)} catch {}
let mermaid=null;
try {
 const deps=path.resolve(process.env.FOUNDATIONS_VALIDATION_DEPS || '.nn-validation/node_modules');
 const {JSDOM}=await import(pathToFileURL(path.join(deps,'jsdom/lib/api.js')).href);
 const dom=new JSDOM('<!DOCTYPE html><html><body></body></html>');
 globalThis.window=dom.window;globalThis.document=dom.window.document;
 mermaid=(await import(pathToFileURL(path.join(deps,'mermaid/dist/mermaid.esm.mjs')).href)).default;
 mermaid.initialize({startOnLoad:false,securityLevel:'strict'});
} catch(e) {console.log('Mermaid parser unavailable:',e.message)}
const errors=[],rows=[];
const visit=async(node,fn)=>{await fn(node);for(const c of node.children||[])await visit(c,fn)};
const folders=process.argv.slice(2);
for(const folder of folders.length?folders:['nn_foundations','agent_foundations','langchain_foundations','llm_foundations']) {
 const dir=path.join(root,'topics',folder),files=fs.readdirSync(dir).filter(f=>f.endsWith('.md'));
 if(files.length!==11)errors.push(folder+': expected 11 documents');
 for(const file of files.sort()) {
  const full=path.join(dir,file),s=fs.readFileSync(full,'utf8'),tree=processor.parse(s);
  const row={folder,file,lines:s.trimEnd().split(/\r?\n/).length,characters:s.replace(/\s/g,'').length,han:(s.match(/\p{Script=Han}/gu)||[]).length,math:0,mermaid:0,python:0,json:0};
  if(/TODO|待补充|此处省略|以下略|其余代码略|读者自行完成|读者自行练习/.test(s))errors.push(file+': placeholder');
  let h1=0,last=0;
  await visit(tree,async n=>{
   if(n.type==='heading'){if(n.depth===1)h1++;if(last && n.depth>last+1)errors.push(file+': heading jump');last=n.depth}
   if(n.type==='math'||n.type==='inlineMath') {
    row.math++;
    try{katex.renderToString(n.value,{throwOnError:true,strict:'error',displayMode:n.type==='math'})}catch(e){errors.push(file+': math '+n.value+': '+e.message)}
   }
   if(n.type==='code'&&n.lang==='mermaid') {
    row.mermaid++;
    if(!/^(flowchart (TD|LR)|graph TD|sequenceDiagram)/.test(n.value))errors.push(file+': unsupported Mermaid type');
    if(mermaid)try{await mermaid.parse(n.value)}catch(e){errors.push(file+': Mermaid '+e.message)}
   }
   if(n.type==='code'&&n.lang==='python')row.python++;
   if(n.type==='code'&&n.lang==='json'){row.json++;try{JSON.parse(n.value)}catch(e){errors.push(file+': invalid JSON '+e.message)}}
   if(n.type==='link'&&!/^(https?:|mailto:|#)/.test(n.url)) {
    const target=decodeURIComponent(n.url.split('#')[0]);
    if(target&&!fs.existsSync(path.resolve(dir,target)))errors.push(file+': broken link '+n.url)
   }
  });
  if(h1!==1)errors.push(file+': H1 count '+h1);
  if(file!=='README.md'&&row.mermaid<2)errors.push(file+': too few diagrams');
  if(file!=='README.md'&&row.python<1)errors.push(file+': no runnable lab');
  let fenced=false,display=false;
  for(const [i,line] of s.split('\n').entries()) {
   if(line.startsWith('```')){fenced=!fenced;continue}if(fenced)continue;
   if(line.trim()==='$$'){display=!display;continue}
   if(!display&&(line.match(/(?<!\\)\$/g)||[]).length%2)errors.push(file+': unbalanced inline dollars line '+(i+1));
  }
  if(fenced||display)errors.push(file+': unclosed fence/display math');
  rows.push(row);
 }
}
const report={mermaidParsed:!!mermaid,rows,errors};
if(process.env.FOUNDATIONS_AUDIT_OUT)fs.writeFileSync(process.env.FOUNDATIONS_AUDIT_OUT,JSON.stringify(report,null,2));
console.log(JSON.stringify(report,null,2));
process.exitCode=errors.length||!mermaid?1:0;
