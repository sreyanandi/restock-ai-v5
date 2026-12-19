"""Replay untouched image partitions through the actual CPU scanner, including quality checks and CAM."""
import argparse,json,time,sys,collections
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from PIL import Image
from app.produce_vision import inspect
from scripts.train_produce_v4 import policy
def main():
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args()
 paths={}
 for f in a.root.glob('*-records.json'):
  for r in json.loads(f.read_text()):paths[r['source'],r['key']]=str(a.root/'samples'/Path(r['path']).name)
 manifest=json.loads(Path('docs/produce_v4_split_manifest.json').read_text());out={}
 for part in ('test','external','unknown_test'):
  y=[];pred=[];correct=wrong=review=reject=0;times=[];falsefresh_unknown=0;quality=0;candidate_correct=0;candidate_wrong=0;candidate_unknown=0
  for r in (x for x in manifest if x['partition']==part):
   t=time.perf_counter()
   with Image.open(paths[r['source'],r['key']]) as im:res=inspect(im,'auto')
   times.append(time.perf_counter()-t)
   label=['fresh-looking','visibly spoiled','uncertain'].index(res['result']);name=res['identified_produce']
   if res['view_count']==0:quality+=1
   if res.get('candidate_produce'):
    if part=='unknown_test':candidate_unknown+=1
    elif res['candidate_produce']==r['species']:candidate_correct+=1
    else:candidate_wrong+=1
   if part=='unknown_test':
    reject+=name=='unknown';falsefresh_unknown+=label==0
   else:
    y.append(r['label']);pred.append(label if name==r['species'] else 2)
    if label==2:review+=1
    elif label==r['label'] and name==r['species']:correct+=1
    else:wrong+=1
  out[part]={'images':len(times),'quality_abstentions':quality,'provisional_correct':candidate_correct,'provisional_wrong':candidate_wrong,'provisional_unknown':candidate_unknown,'median_cpu_ms':round(1000*sorted(times)[len(times)//2],2),'p95_cpu_ms':round(1000*sorted(times)[int(.95*len(times))],2)}
  if part=='unknown_test':out[part].update(rejected=reject,accepted=len(times)-reject,unknown_marked_fresh=falsefresh_unknown)
  else:out[part].update(auto_correct=correct,auto_wrong=wrong,auto_review=review,known_selection_policy=policy(y,pred))
  print(part,out[part],flush=True)
 Path('docs/produce_final_runtime_evaluation.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':main()
