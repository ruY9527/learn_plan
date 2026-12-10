from pathlib import Path
import hashlib
import json
import re

root=Path.cwd()
base=root/'.langchain-validation'
audit=json.loads((base/'structure-audit.json').read_text(encoding='utf-8'))
assert audit['mermaidParsed'] and not audit['errors']
checks=[]
manifest=[]
for folder,plan,log_name in [
    ('langchain_foundations','2026-12-10-langchain-foundations-plan.md','lab-results.json'),
    ('llm_foundations','2026-12-10-llm-foundations-plan.md','llm-lab-results.json')]:
    expected=set(re.findall(r'`topics/'+folder+r'/([^`/]+\.md)`',
        (root/'plan'/plan).read_text(encoding='utf-8')))
    actual={p.name for p in (root/'topics'/folder).glob('*.md')}
    assert len(expected)==11 and actual==expected,(folder,expected,actual)
    logs=json.loads((base/log_name).read_text(encoding='utf-8'))
    count=0
    for name in sorted(actual):
        p=root/'topics'/folder/name
        text=p.read_text(encoding='utf-8')
        if name=='README.md':
            assert text.count('- [ ]')==11
            assert '5' in text or '五' in text
        else:
            assert len(re.findall(r'^\d+\. \*\*问：',text,re.M))==6,name
        if name.startswith('09-'):
            assert len(re.findall(r'^### \d+\.',text,re.M))==30,name
            assert len(re.findall(r'^### 母题',text,re.M))==(4 if folder.startswith('langchain') else 5)
        page=root/'site/dist/topics'/folder.replace('_','-')
        if name!='README.md':page=page/p.stem
        page=page/'index.html'
        assert page.exists(),page
        html=page.read_text(encoding='utf-8')
        assert 'katex-error' not in html
        for i,code in enumerate(re.findall(r'```python\n(.*?)```',text,re.S)):
            sha=hashlib.sha256(code.encode()).hexdigest()
            record=next(x for x in logs if x['file']==name and x['block']==i)
            assert record['returncode']==0 and record['sha256']==sha,(name,i)
            count+=1
        manifest.append({'path':p.relative_to(root).as_posix(),
            'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),
            'lines':len(text.rstrip().splitlines()),
            'characters':len(re.sub(r'\s','',text)),
            'han':len(re.findall(r'[\u3400-\u4dbf\u4e00-\u9fff]',text))})
    assert count==len(logs)
    checks.append({'topic':folder,'documents':len(actual),'python_blocks':count,
        'file_names_match_plan':True,'code_hashes_match_execution':True,
        'selftest_answers':60,'review_questions':30,
        'built_pages':11,'html_katex_errors':0})
assert json.loads((base/'qlora-results.json').read_text(encoding='utf-8'))['returncode']==0
assert all(r['passed'] for r in json.loads((base/'supplemental-results.json').read_text(encoding='utf-8')))
before=json.loads((base/'tracks-before.json').read_text(encoding='utf-8-sig'))
after=json.loads((root/'plan/tracks.json').read_text(encoding='utf-8'))
assert {**after,'tracks':[t for t in after['tracks'] if t['id'] not in
    ['langchain-foundations','llm-foundations']]}==before
assert 'PASS:' in (base/'check-repo.log').read_text(encoding='utf-8')
assert '137 page(s)' in (base/'build.log').read_text(encoding='utf-8')
report={'checks':checks,'manifest':manifest,'configuration_preserved':True,
        'built_pages_total':137,'supplemental_checks':4,'tiny_nf4_training_passed':True}
(base/'final-audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(checks,ensure_ascii=False,indent=2))
print('ALL FINAL AUDITS PASSED')
