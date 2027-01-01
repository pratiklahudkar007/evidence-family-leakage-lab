from pathlib import Path
from io import StringIO
import csv,json
from fastapi import FastAPI,Query
from fastapi.responses import FileResponse,Response
from leakage import generate,text,split,suite,SCENARIOS,MODES,VIEWS
HERE=Path(__file__).resolve().parent
app=FastAPI(title='Evidence Family Leakage Lab')
@app.get('/')
def home():return FileResponse(HERE/'index.html')
@app.get('/style.css')
def css():return FileResponse(HERE/'style.css',media_type='text/css')
@app.get('/ui.js')
def js():return FileResponse(HERE/'ui.js',media_type='application/javascript')
@app.get('/api/benchmark')
def bench():return json.loads((HERE/'benchmark.json').read_text())
SC='^('+'|'.join(SCENARIOS)+')$'
@app.get('/api/evaluate')
def evaluate(scenario:str=Query('stable',pattern=SC),seed:int=Query(700,ge=0,le=100000)):
    return {'seed':seed,'scenario':scenario,'results':suite(seed,scenario)}
@app.get('/api/evidence.csv')
def evidence(scenario:str=Query('stable',pattern=SC),seed:int=Query(700,ge=0,le=100000),mode:str=Query('family',pattern='^(row|family)$'),view:str=Query('raw',pattern='^(raw|content)$')):
    train,test=split(generate(seed),mode,seed+901)
    buf=StringIO();w=csv.writer(buf);w.writerow(['key','family','label','cohort','model_text'])
    for cohort,docs in [('train',train),('test',test)]:
        for d in docs:w.writerow([d.key,d.family,d.label,cohort,text(d,view,scenario if cohort=='test' else 'stable')])
    return Response(buf.getvalue(),media_type='text/csv',headers={'Content-Disposition':'attachment; filename="synthetic-evaluation.csv"'})
