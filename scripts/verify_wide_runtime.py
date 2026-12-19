"""Replay stratified real held-out photos through the actual scanner.
Requires externally acquired original source photos + preparation manifests."""
import argparse,collections,json,random,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from PIL import Image
from app.produce_vision import inspect,load_wide
def main():
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--old',type=Path,required=True);a=p.parse_args()
 _,m=load_wide();rr=json.loads((a.root/'wide-records.json').read_text());oldmap={}
 for name in ['base','large','ood-produce']:
  for r in json.loads((a.old/(name+'-records.json')).read_text()):oldmap[r['source'],r['key']]=r
 for r in json.loads(Path('docs/produce_v4_split_manifest.json').read_text()):
  if r['source']=='ood-produce':continue
  q=dict(oldmap[r['source'],r['key']],partition=r['partition'])
  if q['partition'].startswith('unknown'):q['species']='unknown'
  rr.append(q)
 groups=collections.defaultdict(list)
 for r in rr:
  if r['partition'] in ['test','unknown_test'] and r['species'] in m['species']+['unknown']:groups[r['species']].append(r)
 rng=random.Random(538);report={}
 for sp,rows in sorted(groups.items()):
  sample=rng.sample(rows,min(len(rows),30 if sp=='unknown' else 5))
  # add separate condition-labelled examples for retrospective sanity checks
  if sp in m['condition_types']+m['legacy_condition_types']:
   for label in [0,1]:
    pool=[r for r in rows if r['label']==label and r not in sample];sample+=rng.sample(pool,min(5,len(pool)))
  stats=collections.Counter()
  for r in sample:
   with Image.open(r['path']) as im:out=inspect(im)
   guess=out['identified_produce'];stats['images']+=1
   stats['identity_correct' if guess==sp else 'identity_review' if guess=='unknown' else 'identity_wrong']+=1
   if sp=='unknown' and guess!='unknown':stats['unknown_accepted']+=1
   if out.get('candidate_produce'):stats['provisional']+=1
   if r['label'] in (0,1) and sp!='unknown':
    stats['condition_labelled']+=1
    if out['result']=='uncertain':stats['condition_review']+=1
    elif guess==sp and (out['result']=='visibly spoiled')==bool(r['label']):stats['condition_correct']+=1
    else:stats['condition_wrong']+=1
    if r['label']==1 and out['result']=='fresh-looking':stats['spoiled_marked_fresh']+=1
   if sp not in m['condition_types']+m['legacy_condition_types'] and guess==sp:assert out['condition_scores'] is None
  report[sp]=dict(stats)
 total=collections.Counter()
 for v in report.values():total.update(v)
 data=dict(method='deterministic stratified sample of actual held-out photos, five per identity plus five per condition label where available, 30 unknown objects',totals=dict(total),by_type=report)
 Path('docs/wide_runtime_evaluation.json').write_text(json.dumps(data,indent=2));print(json.dumps(data['totals']))
if __name__=='__main__':main()
