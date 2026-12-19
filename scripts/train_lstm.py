"""Recurrent comparison on the same chronological retail benchmark."""
import sys,pathlib,json
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]))
from app.ml import ROOT
import numpy as np,pandas as pd,torch
from torch import nn
torch.set_num_threads(2);torch.manual_seed(42)
df=pd.read_csv(ROOT/'data'/'retail_benchmark.csv.gz',parse_dates=['dt'])
tr=[];te=[]
for _,g in df.groupby(['store_id','product_id']):
 g=g.sort_values('dt'); a=g.sale_amount.to_numpy();stock=g.stock_hour6_22_cnt.to_numpy()
 for i in range(28,len(g)):
  if stock[i]>0:continue
  v=a[i-28:i];s=max(v.mean(),.1);rec=(v[:,None]/s,a[i]/s,s,a[i]);(tr if i<len(g)-14 else te).append(rec)
def unpack(z):
 a,b,s,y=map(np.array,zip(*z));return torch.tensor(a,dtype=torch.float32),torch.tensor(b,dtype=torch.float32),s,y
x,y,_,_=unpack(tr);tx,_,scale,actual=unpack(te)
class LSTM(nn.Module):
 def __init__(self):
  super().__init__();self.rnn=nn.LSTM(1,24,batch_first=True);self.fc=nn.Sequential(nn.Linear(24,16),nn.ReLU(),nn.Linear(16,1))
 def forward(self,x):
  h,_=self.rnn(x);return self.fc(h[:,-1,:]).squeeze(-1)
m=LSTM();opt=torch.optim.Adam(m.parameters(),lr=.002);loss=nn.SmoothL1Loss()
for e in range(6):
 m.train();ls=[]
 for b in torch.randperm(len(x)).split(256):
  opt.zero_grad();l=loss(m(x[b]),y[b]);l.backward();opt.step();ls.append(l.item())
 print(e+1,round(float(np.mean(ls)),4),flush=True)
m.eval()
with torch.no_grad():pred=np.maximum(m(tx).numpy()*scale,0)
metric={'MAE':round(float(np.mean(np.abs(actual-pred))),4),'RMSE':round(float(np.sqrt(np.mean((actual-pred)**2))),4),'WAPE':round(float(np.abs(actual-pred).sum()/max(actual.sum(),.0001)*100),2)}
torch.save(m.state_dict(),ROOT/'models'/'forecast_lstm.pt')
f=ROOT/'models'/'metrics.json';meta=json.loads(f.read_text());meta['forecast']['metrics']['LSTM']=metric;meta['forecast']['lstm_method']='28 daily normalized sales values, 6 fixed training epochs, same per-series 14-day holdout; no calendar inputs. Benchmark candidate.';f.write_text(json.dumps(meta,indent=2));print(metric,flush=True)
