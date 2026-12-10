import numpy
import torch
import importlib.util
import json
import os
from pathlib import Path
import subprocess

root=Path.cwd()
base=root/'.langchain-validation'
path=base/'labs/05-finetuning-data-engineering-and-practice-0.py'
spec=importlib.util.spec_from_file_location('finetune_lab',path)
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
tokenizer,model=module.tiny()
weights=base/'tiny-qlora-base'
model.save_pretrained(weights);tokenizer.save_pretrained(weights)
train=[{'messages':[{'role':'user','content':a},{'role':'assistant','content':b}]}
       for a,b in [('hello','world'),('good','answer')]]
valid=[{'messages':[{'role':'user','content':'hello good'},{'role':'assistant','content':'world answer'}]}]
for name,rows in [('tiny-train.jsonl',train),('tiny-val.jsonl',valid)]:
    (base/name).write_text('\n'.join(json.dumps(row) for row in rows)+'\n',encoding='utf-8')
env=os.environ.copy();env['PYTHONIOENCODING']='utf-8'
result=subprocess.run([str(base/'llm-venv/Scripts/python.exe'),str(path),
    '--model',str(weights),'--data',str(base/'tiny-train.jsonl'),'--eval-data',str(base/'tiny-val.jsonl'),
    '--qlora','--steps','2','--output',str(base/'qlora-output')],env=env,
    capture_output=True,text=True,encoding='utf-8',timeout=120)
record={'check':'Actual NF4 double-quantization + PEFT + TRL branch with local tiny Llama',
        'returncode':result.returncode,'device':torch.cuda.get_device_name(0),
        'output':(result.stdout+result.stderr)[-16000:]}
(base/'qlora-results.json').write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
print('QLoRA returncode',result.returncode)
print(record['output'][-2000:])
raise SystemExit(result.returncode)
