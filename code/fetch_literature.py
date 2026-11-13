"""Resolve bibliography against publisher-deposited Crossref metadata; cache responses."""
import concurrent.futures, difflib, json, re, urllib.request, urllib.parse
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'paper'/'literature_metadata.json'
rows=[x.split('\t') for x in (ROOT/'code/literature_catalog.tsv').read_text(encoding='utf-8').splitlines()]
def norm(s): return re.sub('[^a-z0-9]', '', s.lower())
def fetch(row):
    title,group,note=row
    url='https://api.crossref.org/works?rows=3&query.title='+urllib.parse.quote(title)
    try:
        req=urllib.request.Request(url,headers={'User-Agent':'ResearchBibliography/1.0'})
        data=json.load(urllib.request.urlopen(req,timeout=35))['message']['items']
        m=max(data,key=lambda m:difflib.SequenceMatcher(None,norm(title),norm(m.get('title',[''])[0])).ratio())
        score=difflib.SequenceMatcher(None,norm(title),norm(m.get('title',[''])[0])).ratio()
        return dict(query=title,group=group,note=note,match_score=score,metadata=m,source=url)
    except Exception as e: return dict(query=title,group=group,note=note,error=str(e))
with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex: result=list(ex.map(fetch,rows))
OUT.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
for i,r in enumerate(result): print(i+1,round(r.get('match_score',0),2),r['query'],r.get('metadata',{}).get('DOI',r.get('error')))
