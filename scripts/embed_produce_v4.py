"""Compute frozen MobileNetV3 feature embeddings using the exact CPU inference graph."""
import argparse,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,onnxruntime as ort
from PIL import Image
from app.transfer_common import input_views
def main():
 p=argparse.ArgumentParser();p.add_argument('--records',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 records=json.loads(a.records.read_text());options=ort.SessionOptions();options.intra_op_num_threads=4;options.inter_op_num_threads=1
 session=ort.InferenceSession('models/vision_transfer.onnx',sess_options=options,providers=['CPUExecutionProvider'])
 X=[];hashes=[];started=time.time()
 for start in range(0,len(records),24):
  x=[]
  for r in records[start:start+24]:
   with Image.open(r['path']) as im:
    x.append(input_views(im)[0]);tiny=np.asarray(im.convert('L').resize((9,8)));h=np.packbits((tiny[:,1:]>tiny[:,:-1]).flatten());hashes.append(int.from_bytes(h.tobytes(),'big'))
  x=np.concatenate(x);y=session.run(['features'],{'image':x})[0].mean((2,3)).reshape(-1,2,576);X.append(y)
  if start%480==0:print(f'{start}/{len(records)} {time.time()-started:.1f}s',flush=True)
 np.savez_compressed(a.output,X=np.concatenate(X),dhash=np.array(hashes,dtype=np.uint64))
 print('DONE',len(records),time.time()-started,flush=True)
if __name__=='__main__':main()
