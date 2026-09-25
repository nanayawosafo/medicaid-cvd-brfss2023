import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, brfss_core as A
df=A.df; w=A.w
df["age3"]=pd.cut(df._AGE80,[17,44,64,99],labels=["18-44","45-64","65+"])
df["obese"]=np.where(df._BMI5CAT.isna(),np.nan,(df._BMI5CAT==4).astype(float))
df["cursmk"]=df.smoke.map({"Current":1.0,"Former":0.0,"Never":0.0})
rows=[]
def pct(var,level=None):
    out=[]
    for e in [1,0]:
        m=(df.expansion==e)
        s=df[var]
        ok=m & s.notna() & (s.astype(object)!="Missing")
        v=(s[ok]==level) if level is not None else s[ok]
        out.append(100*np.average(v.astype(float),weights=w[ok.to_numpy()]))
    return out
spec=[("Age 18-44","age3","18-44"),("Age 45-64","age3","45-64"),("Age 65+","age3","65+"),("Female","female",None),
("White, non-Hispanic","race","White"),("Black, non-Hispanic","race","Black"),("Hispanic","race","Hispanic"),("Other/multiracial","race","Other/Multiracial"),
("Income <$25k","income","<$25k"),("Income $25k-<50k","income","$25k-<50k"),("Income $50k-<100k","income","$50k-<100k"),("Income $100k+","income","$100k+"),
("Diabetes","diabetes",None),("Current smoker","cursmk",None),("Obese (BMI 30+)","obese",None),("Uninsured","uninsured",None),("Medicaid primary insurance","medicaid",None)]
for lab,v,l in spec:
    e,n=pct(v,l); rows.append(dict(characteristic=lab,expansion=round(e,1),nonexpansion=round(n,1)))
t=pd.DataFrame(rows); t.to_csv("table1.csv",index=False); print(t.to_string()); print((df.expansion==1).sum(),(df.expansion==0).sum())
