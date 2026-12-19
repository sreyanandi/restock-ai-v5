"""Replay the complete grouped holdout using the deployed ONNX artifacts.
Requires extracted datasets; no training or model selection.
"""
import argparse,json,sys,time,resource
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from PIL import Image
import numpy as np
from app.transfer_vision import infer,inspect,load
from app.transfer_common import decision

def main():
 p=argparse.ArgumentParser()
 p.add_argument('--raw-dir',required=True,type=Path);p.add_argument('--external-dir',required=True,type=Path)
 p.add_argument('--manifest',type=Path,default=Path('docs/transfer_split_manifest.json'))
 p.add_argument('--output',type=Path);a=p.parse_args()
 manifest=json.loads(a.manifest.read_text());_,_,meta=load()
 raw=np.zeros((2,2),int);policy=np.zeros((2,3),int);actual=np.zeros((2,3),int);times=[]
 for i,r in enumerate(x for x in manifest if x['partition']=='test'):
  f=a.raw_dir/(f"{r['fruit']}_{r['label']}_{int(r['source_id']):04d}.jpg") if r['source']=='agml' else a.external_dir/(r['source_id']+'.jpg')
  with Image.open(f) as im:
   start=time.perf_counter();s,_,_,sp,*_=infer(im,r['fruit']);times.append(time.perf_counter()-start)
   raw[r['label'],int(s.mean()>=.5)]+=1
   d=decision(s,sp,r['fruit'],meta['fresh_limit'],meta['spoil_limit'])[0]
   if d==0 and not meta['fresh_enabled']:d=2
   policy[r['label'],d]+=1
   actual[r['label'],['fresh-looking','visibly spoiled','uncertain'].index(inspect(im,r['fruit'])['result'])]+=1
  if (i+1)%200==0:print('Checked',i+1,flush=True)
 assert raw.tolist()==meta['test_raw']['confusion_matrix'],raw
 assert policy.tolist()==meta['test_policy']['matrix'],policy
 report={'test_photos':int(raw.sum()),'onnx_raw_confusion_matrix':raw.tolist(),'onnx_threshold_policy_matrix':policy.tolist(),'full_scanner_with_quality_gate_matrix':actual.tolist(),'median_inference_ms':round(float(np.median(times))*1000,2),'p95_inference_ms':round(float(np.percentile(times,95))*1000,2),'peak_rss_kib_linux':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
 print(json.dumps(report,indent=2),flush=True)
 if a.output:a.output.write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()
