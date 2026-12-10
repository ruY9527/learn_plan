import importlib.util
import json
import math
import os
from pathlib import Path
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import urllib.error
import urllib.request

root=Path.cwd()
base=root/'.langchain-validation'
rows=[]
server_path=base/'labs/03-tools-binding-and-mcp-integration-1.py'
python=base/'venv/Scripts/python.exe'
env=os.environ.copy()
env.update(PYTHONIOENCODING='utf-8', LANGSMITH_TRACING='false', LC_MCP_HTTP_URL='http://127.0.0.1:8765/mcp')
probe=socket.socket()
try:
    probe.bind(('127.0.0.1',8765))
finally:
    probe.close()
with (base/'mcp-http-server.log').open('w',encoding='utf-8') as log:
    process=subprocess.Popen([str(python),str(server_path),'--http'],env=env,stdout=log,stderr=log,
                             creationflags=subprocess.CREATE_NO_WINDOW)
    try:
        for _ in range(100):
            if process.poll() is not None:
                raise RuntimeError('MCP server exited')
            try:
                urllib.request.urlopen(env['LC_MCP_HTTP_URL'],timeout=.2).close()
                break
            except urllib.error.HTTPError:
                break
            except OSError:
                time.sleep(.1)
        else:
            raise RuntimeError('MCP server did not start')
        result=subprocess.run([str(python),str(server_path)],env=env,capture_output=True,
                              text=True,encoding='utf-8',timeout=60)
        assert result.returncode==0, result.stderr
        assert 'local MCP receipt' in result.stdout and 'remote MCP receipt' in result.stdout
        rows.append({'check':'MCP stdio + Streamable HTTP discovery and execution',
                     'passed':True,'output':result.stdout})
    finally:
        process.terminate()
        try:process.wait(timeout=5)
        except subprocess.TimeoutExpired:process.kill();process.wait()

spec=importlib.util.spec_from_file_location('serving_lab',base/'labs/08-quantization-and-local-serving-1.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args):
        return
    def do_POST(self):
        request=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        assert request['stream_options']['include_usage']
        events=[{'choices':[{'delta':{'role':'assistant'}}]},
                {'choices':[{'delta':{'content':'A'}}]},
                {'choices':[{'delta':{'content':'BC'}}]},
                {'choices':[],'usage':{'prompt_tokens':5,'completion_tokens':3,'total_tokens':8}}]
        self.send_response(200);self.send_header('Content-Type','text/event-stream');self.end_headers()
        for event in events:
            self.wfile.write(('data: '+json.dumps(event)+'\n\n').encode());self.wfile.flush()
        self.wfile.write(b'data: [DONE]\n\n');self.wfile.flush()
http=ThreadingHTTPServer(('127.0.0.1',0),Handler)
thread=threading.Thread(target=http.serve_forever,daemon=True);thread.start()
try:
    result=module.run(f'http://127.0.0.1:{http.server_port}/v1/chat/completions','fixture','hello')
    assert result['content_chunks']==2 and result['usage']['completion_tokens']==3
    assert result['ttft'] is not None and result['mean_content_chunk_interval'] is not None
    assert math.isclose(result['end_to_end_output_tps']*result['seconds'],3)
    rows.append({'check':'SSE HTTP client: content events, usage, TTFT, intervals',
                 'passed':True,'output':result})
finally:
    http.shutdown();http.server_close();thread.join()

assert math.isclose((math.exp(-3)+2*math.exp(-1)+3*math.exp(-4)+4)/
                    (1+math.exp(-1)+math.exp(-3)+math.exp(-4)),3.3708586646956613)
q=[.5,.3,.2];p=[.2,.5,.3]
accepted=[min(a,b) for a,b in zip(q,p)]
residual=[max(b-a,0) for a,b in zip(q,p)]
assert all(math.isclose(a+r,b) for a,r,b in zip(accepted,residual,p))
assert math.isclose(4*((2/3)*.5+(1/3)*.3),26/15)
dh=128;s=4
assert math.isclose(s**(-2*(dh//2-1)/(dh-2)),1/s)
rows.append({'check':'Added MoE, NTK, speculative distribution and attention numerator arithmetic','passed':True})
before=json.loads((base/'tracks-before.json').read_text(encoding='utf-8-sig'))
now=json.loads((root/'plan/tracks.json').read_text(encoding='utf-8'))
filtered={**now,'tracks':[t for t in now['tracks'] if t['id'] not in ['langchain-foundations','llm-foundations']]}
assert before==filtered
rows.append({'check':'Original site config and all original tracks preserved','passed':True})
(base/'supplemental-results.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(rows,ensure_ascii=False,indent=2))
