import warnings; warnings.filterwarnings("ignore")
import pandas as pd, numpy as np, geopandas as gpd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
GR="#8A9BAE"; OR="#D9772B"; NV="#1F3A5F"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.spines.top":False,"axes.spines.right":False})
ov=pd.read_csv("results_overall.csv"); ov=ov[ov.age_adjusted]
sub=pd.read_csv("results_subgroups.csv")

# Fig A: access bars
items=[("uninsured","No health insurance"),("costbar","Skipped doctor due to cost"),("persdoc","No personal doctor"),
       ("checkup","No routine checkup in past year"),("cholchk","No cholesterol check in 5 yrs")]
fig,ax=plt.subplots(figsize=(6,3.1)); ypos=np.arange(len(items))[::-1]
for y,(v,lab) in zip(ypos,items):
    r=ov[ov['var']==v].iloc[0]
    flip = v in ("persdoc","checkup","cholchk")
    e,n=(100-r.exp,100-r.non) if flip else (r.exp,r.non)
    elo,ehi=(100-r.exp_hi,100-r.exp_lo) if flip else (r.exp_lo,r.exp_hi)
    nlo,nhi=(100-r.non_hi,100-r.non_lo) if flip else (r.non_lo,r.non_hi)
    ax.barh(y+0.19,e,0.36,color=GR,xerr=[[e-elo],[ehi-e]],error_kw=dict(lw=0.7,capsize=2))
    ax.barh(y-0.19,n,0.36,color=OR,xerr=[[n-nlo],[nhi-n]],error_kw=dict(lw=0.7,capsize=2))
    ax.text(ehi+0.4,y+0.19,f"{e:.1f}%",va="center",fontsize=8,color="#555")
    ax.text(nhi+0.4,y-0.19,f"{n:.1f}%",va="center",fontsize=8,color=OR,fontweight="bold")
ax.set_yticks(ypos); ax.set_yticklabels([l for _,l in items]); ax.set_xlim(0,27); ax.set_xticks([])
ax.spines["bottom"].set_visible(False)
ax.text(11,-0.75,"■ Expansion",color=GR,fontweight="bold",fontsize=8); ax.text(17.5,-0.75,"■ Non-expansion",color=OR,fontweight="bold",fontsize=8)
ax.set_title("More barriers to care in non-expansion states",loc="left",fontweight="bold",color=NV,fontsize=10)
plt.tight_layout(); plt.savefig("figA.png",dpi=200); plt.close()

# Fig B: dumbbell uninsured by income and race
order=[("income","<$25k","Income <$25k"),("income","$25k-<50k","$25k–<50k"),("income","$50k-<100k","$50k–<100k"),("income","$100k+","$100k+"),
       ("race","Hispanic","Hispanic"),("race","Other/Multiracial","Other/Multiracial"),("race","Black","Black"),("race","White","White")]
fig,ax=plt.subplots(figsize=(6,3.3)); ys=[8,7,6,5,3,2,1,0]
for y,(g,l,lab) in zip(ys,order):
    r=sub[(sub.group==g)&(sub.level==l)&(sub['var']=="uninsured")].iloc[0]
    ax.plot([r.exp,r.non],[y,y],color="#C9D1DA",lw=3,zorder=1)
    ax.scatter(r.exp,y,color=GR,s=40,zorder=2); ax.scatter(r.non,y,color=OR,s=40,zorder=2)
    ax.text(r.non+0.6,y,f"+{r.gap:.1f} pts",va="center",fontsize=8,color=OR,fontweight="bold")
ax.set_yticks(ys); ax.set_yticklabels([o[2] for o in order]); ax.set_xlim(0,30)
ax.set_xlabel("% uninsured (age-adjusted)"); ax.axhline(4,color="#DDD",lw=0.8)
ax.text(0.3,8.45,"BY INCOME",fontsize=7,color="#777"); ax.text(0.3,3.55,"BY RACE/ETHNICITY",fontsize=7,color="#777")
ax.set_title("The coverage gap is widest for the lowest-income adults",loc="left",fontweight="bold",color=NV,fontsize=10,pad=14)
ax.text(16,4.3,"● Expansion",color=GR,fontsize=8,fontweight="bold"); ax.text(21.5,4.3,"● Non-expansion",color=OR,fontsize=8,fontweight="bold")
plt.tight_layout(); plt.savefig("figB.png",dpi=200); plt.close()

# Fig C: map
g=gpd.read_file("states_results.geojson"); g=g[~g.fips.isin([2,15,72])].to_crs(5070)
lisa=pd.read_csv("lisa.csv"); g=g.merge(lisa[["fips","lisa"]],on="fips",how="left")
fig,ax=plt.subplots(figsize=(6.4,3.8))
nod=g[g.cvd.isna()]; nod.plot(ax=ax,color="#E6E6E6",hatch="///",edgecolor="white",lw=0.5)
g[g.cvd.notna()].plot(ax=ax,column="cvd",cmap="Oranges",edgecolor="white",lw=0.5,legend=True,
    legend_kwds=dict(shrink=0.55,label="Heart disease or stroke, % (age-adj.)",orientation="horizontal",pad=0.01))
g[g.expansion==0].boundary.plot(ax=ax,color=NV,lw=1.6)
hh=g[g.lisa=="High-High"]; 
for _,r in hh.iterrows():
    c=r.geometry.representative_point(); ax.text(c.x,c.y,"●",ha="center",va="center",fontsize=7,color=NV)
ax.set_axis_off()
ax.set_title("Heart disease clusters in the South, regardless of expansion status",loc="left",fontweight="bold",color=NV,fontsize=9.5)
fig.text(0.02,0.015,"Dark outline = non-expansion state   ● = significant high-high cluster (LISA)   Hatched = no 2023 data (KY, PA). AK and HI not shown.",
        fontsize=6.5,color="#555")
plt.tight_layout(rect=(0,0.04,1,1)); plt.savefig("figC.png",dpi=200); plt.close()
print("done")
