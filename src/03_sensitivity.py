import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import brfss_core as A
SOUTH={10,11,12,13,24,37,45,51,54,1,21,28,47,5,22,40,48}
orig=A.design_matrix
def dm_south(data, interact=None):
    X=orig(data,interact); X["south"]=data._STATE.isin(SOUTH).astype(float); return X
res=[]
for v in ["cvd_any","michd","stroke","costbar","persdoc","checkup"]:
    A.design_matrix=dm_south
    b,V,n=A.svy_logit(v); r=A.or_row(b,V,["expansion"],"+South"); r.update(outcome=v); res.append(r)
    A.design_matrix=orig
# exclude SD, NC
keep=~A.df._STATE.isin([46,37])
full=A.df.copy(); wfull=A.w.copy()
A.w=np.where(keep,A.w,0.0)   # zero weight = excluded, design retained
for v in ["cvd_any","michd","stroke","costbar","persdoc","checkup"]:
    b,V,n=A.svy_logit(v); r=A.or_row(b,V,["expansion"],"excl SD,NC"); r.update(outcome=v); res.append(r)
r=pd.DataFrame(res); r.to_csv("results_sensitivity.csv",index=False); print(r.to_string())
