# No arithmetic solver or training target imports.
import argparse,csv,json
from pathlib import Path
from common import load_base,PeftModel,predict,read,dump,scores
p=argparse.ArgumentParser(); p.add_argument('--final',required=True); p.add_argument('--data',required=True); p.add_argument('--sample'); p.add_argument('--output',required=True); a=p.parse_args()
f=Path(a.final); cfg=json.loads((f/'config.json').read_text()); model,tok,_=load_base(); model=PeftModel.from_pretrained(model,str(f/'adapter')); rows=read(a.data); out=predict(model,tok,rows,cfg['trace']); preds={r['id']:r['prediction'] for r in out}; ids=[r['id'] for r in read(a.sample)] if a.sample else [r['id'] for r in rows]; assert len(ids)==len(preds) and set(ids)==set(preds)
with open(a.output,'w',newline='') as h:
    w=csv.DictWriter(h,fieldnames=['id','answer']); w.writeheader(); w.writerows({'id':i,'answer':preds[i]} for i in ids)
dump(Path(a.output).with_suffix('.json'),out)
if 'answer' in rows[0]: print(scores(out))
