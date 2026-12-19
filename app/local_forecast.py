"""Branch-specific rolling validation and fitted Ridge challenger.
Chronological 14-day validation is model selection, not an independent test.
"""
from datetime import date,timedelta
from functools import lru_cache
import numpy as np
from sklearn.linear_model import Ridge
from .ml import features

def _fit(a,days,end):
    xx=[];yy=[]
    for i in range(28,end):
        x,scale=features(a[:i],days[i]);xx.append(x);yy.append(a[i]/scale)
    return Ridge(alpha=3.0).fit(xx,yy)
@lru_cache(maxsize=512)
def local_candidate(values,end_date):
    if len(values)<70:return None
    a=np.asarray(values[-180:],dtype=float)
    end=date.fromisoformat(end_date);days=[end-timedelta(days=len(a)-1-i) for i in range(len(a))]
    n=len(a);start=n-14
    m=_fit(a,days,start)
    pred=[];baseline=[]
    for i in range(start,n):
        x,s=features(a[:i],days[i])
        pred.append(max(0,float(m.predict([x])[0])*s))
        baseline.append(float(a[i-7:i].mean()))
    actual=a[start:n]
    def mae(x):return float(np.mean(np.abs(actual-np.asarray(x))))
    scores={'ridge_mae':round(mae(pred),4),'moving_average_mae':round(mae(baseline),4),'validation_days':14,'history_days':n,'selection':'Last 14 completed days; preceding data only. Selection validation, not independent test.'}
    if mae(pred)<mae(baseline)*.98:scores['selected']='Branch-fitted Ridge';return _fit(a,days,n),scores
    scores['selected']='7-day moving average';return None,scores
