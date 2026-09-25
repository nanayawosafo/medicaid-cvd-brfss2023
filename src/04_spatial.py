import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, geopandas as gpd
from libpysal.weights import Queen
from esda.moran import Moran, Moran_Local
from brfss_core import df, adj_scores, lin_cov, NONEXP

rows=[]
y=df.cvd_any.to_numpy(float); u=df.uninsured.to_numpy(float)
age_ok=df.agegrp.notna().to_numpy()
for s in sorted(df._STATE.unique()):
    d=(df._STATE==s).to_numpy()&age_ok
    p,z=adj_scores(y,d); se=np.sqrt(lin_cov(z)[0,0])
    pu,_=adj_scores(u,d)
    rows.append(dict(fips=int(s),cvd=p*100,cvd_se=se*100,unins=pu*100,n=int(d.sum()),expansion=int(s not in NONEXP)))
st=pd.DataFrame(rows)
import os, urllib.request
if not os.path.exists("us-states.json"):
    urllib.request.urlretrieve("https://raw.githubusercontent.com/PublicaMundi/MappingAPI/master/data/geojson/us-states.json", "us-states.json")
g=gpd.read_file("us-states.json"); g["fips"]=g.id.astype(int)
g=g.merge(st,on="fips",how="left")
g.to_file("states_results.geojson",driver="GeoJSON")
cont=g[g.cvd.notna() & ~g.fips.isin([2,15])].reset_index(drop=True)   # contiguous, with data
W=Queen.from_dataframe(cont,use_index=False); W.transform="r"
print("islands:",[cont.name[i] for i in W.islands])
mi=Moran(cont.cvd.values,W,permutations=9999)
print(f"Moran I={mi.I:.3f}  p_perm={mi.p_sim:.4f}  n={len(cont)}")
lisa=Moran_Local(cont.cvd.values,W,permutations=9999,seed=1)
lab={1:"High-High",2:"Low-High",3:"Low-Low",4:"High-Low"}
cont["lisa"]=[lab[q] if p<0.05 else "Not significant" for q,p in zip(lisa.q,lisa.p_sim)]
cont["lisa_p"]=lisa.p_sim
print(cont[cont.lisa!="Not significant"][["name","cvd","expansion","lisa","lisa_p"]].sort_values("lisa").to_string())
cont[["fips","name","lisa","lisa_p"]].to_csv("lisa.csv",index=False)
print(st.merge(g[["fips","name"]]).sort_values("cvd",ascending=False)[["name","expansion","cvd","cvd_se","unins","n"]].round(2).to_string())
