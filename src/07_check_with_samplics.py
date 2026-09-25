# Independent check of survey-weighted prevalences using the samplics package.
# Run in the folder with brfss2023_subset.parquet and results_overall.csv:
#   pip install samplics pandas pyarrow
#   python check_with_samplics.py
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from samplics.estimation import TaylorEstimator
from samplics.utils.types import SinglePSUEst, PopParam
d = pd.read_parquet("brfss2023_subset.parquet")
NONEXP=[1,12,13,20,28,37,45,46,47,48,55,56]
d["grp"]=np.where(d._STATE.isin(NONEXP),"Non-expansion","Expansion")
def rec(s,one,zero): return np.where(s.isin(one),1.0,np.where(s.isin(zero),0.0,np.nan))
mi,chd,st=rec(d.CVDINFR4,[1],[2]),rec(d.CVDCRHD4,[1],[2]),rec(d.CVDSTRK3,[1],[2])
d["cvd_any"]=np.where((mi==1)|(chd==1)|(st==1),1.0,np.where((mi==0)&(chd==0)&(st==0),0.0,np.nan))
d["uninsured"]=rec(d._HLTHPL1,[2],[1]); d["costbar"]=rec(d.MEDCOST1,[1],[2])
d["persdoc"]=rec(d.PERSDOC3,[1,2],[3]); d["cholchk"]=rec(d._CHOLCH3,[1],[2,3])
d["inc"]=d._INCOMG1.map({1:"lt25",2:"lt25",6:"100+",7:"100+"})
py=pd.read_csv("results_overall.csv"); py=py[~py.age_adjusted].set_index("var")
rows=[]
for v in ["cvd_any","uninsured","costbar","persdoc","cholchk"]:
    e=TaylorEstimator(PopParam.mean)
    e.estimate(y=d[v],samp_weight=d._LLCPWT,stratum=d._STSTR,psu=d._PSU,domain=d.grp,remove_nan=True,single_psu=SinglePSUEst.skip)
    t=e.to_dataframe().set_index("_domain")
    for g,k in [("Non-expansion","non"),("Expansion","exp")]:
        rows.append(dict(measure=v,group=g,samplics=100*t.loc[g,"_estimate"],samplics_lo=100*t.loc[g,"_lci"],samplics_hi=100*t.loc[g,"_uci"],
                         mine=py.loc[v,k],mine_lo=py.loc[v,k+"_lo"],mine_hi=py.loc[v,k+"_hi"]))
r=pd.DataFrame(rows); r["diff_est"]=r.samplics-r.mine; r["diff_ci_hi"]=r.samplics_hi-r.mine_hi
pd.set_option("display.width",200); print(r.round(3).to_string(index=False))
