import pathlib,re,subprocess,os,json,hashlib,sys
root=pathlib.Path.cwd();base=root/'.langchain-validation';labs=base/'labs';labs.mkdir(exist_ok=True);log=base/'llm-lab-results.json';rows=json.loads(log.read_text(encoding='utf-8')) if log.exists() else []
env=os.environ.copy();env.update(PYTHONIOENCODING='utf-8',LANGSMITH_TRACING='false',LC_LIVE='0')
for p in sorted((root/'topics/llm_foundations').glob('*.md')):
 for i,code in enumerate(re.findall(r'```python\n(.*?)```',p.read_text(encoding='utf-8'),re.S)):
  sha=hashlib.sha256(code.encode()).hexdigest();old=next((x for x in rows if x['file']==p.name and x['block']==i),None)
  if old and old.get('sha256')==sha and old['returncode']==0:continue
  f=labs/(p.stem+f'-{i}.py');f.write_text(code,encoding='utf-8')
  try:
   r=subprocess.run([str(base/'llm-venv/Scripts/python.exe'),str(f)],cwd=labs,env=env,capture_output=True,text=True,encoding='utf-8',timeout=90)
   row=dict(file=p.name,block=i,sha256=sha,returncode=r.returncode,output=(r.stdout+r.stderr)[-12000:])
  except subprocess.TimeoutExpired:row=dict(file=p.name,block=i,sha256=sha,returncode=-1,output='timeout')
  if old:rows.remove(old)
  rows.append(row);log.write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8');print(p.name,i,row['returncode'],row['output'][-800:] if row['returncode'] else '',flush=True)
