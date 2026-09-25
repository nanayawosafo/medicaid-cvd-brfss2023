import json, pandas as pd
f=lambda x:f"{x:.1f}"; pv=lambda p:"<0.001" if p<0.001 else f"{p:.2f}" if p>=0.01 else f"{p:.3f}"
T={}
t1=pd.read_csv("table1.csv")
T["t1"]=[["Characteristic","Expansion (n = 332,290)","Non-expansion (n = 92,816)"]]+[[r.characteristic,f(r.expansion),f(r.nonexpansion)] for r in t1.itertuples()]
ov=pd.read_csv("results_overall.csv"); ov=ov[ov.age_adjusted].set_index("var")
lab={"uninsured":"Uninsured","costbar":"Skipped doctor due to cost","persdoc":"Has a personal doctor","checkup":"Routine checkup, past year","cholchk":"Cholesterol checked, past 5 years","medicaid":"Medicaid as primary insurance","cvd_any":"Heart attack, CHD, or stroke","michd":"Heart attack or CHD","mi":"Heart attack","chd":"Coronary heart disease","stroke":"Stroke"}
T["t2"]=[["Measure","Expansion % (95% CI)","Non-expansion % (95% CI)","Difference, pts (95% CI)","p"]]
for v in lab:
    r=ov.loc[v]; T["t2"].append([lab[v],f"{r.exp:.1f} ({r.exp_lo:.1f}-{r.exp_hi:.1f})",f"{r.non:.1f} ({r.non_lo:.1f}-{r.non_hi:.1f})",f"{r.gap:+.1f} ({r.gap_lo:+.1f} to {r.gap_hi:+.1f})",pv(r.p)])
m=pd.read_csv("results_models.csv")
se=pd.read_csv("results_sensitivity.csv"); sens={}
for v in se.outcome.unique():
    a=se[(se.outcome==v)&(se.term=="+South")].iloc[0]; b=se[(se.outcome==v)&(se.term!="+South")].iloc[0]
    sens[v]=((a.OR,a.lo,a.hi),(b.OR,b.lo,b.hi))
o=lambda a,b,c:f"{a:.2f} ({b:.2f}-{c:.2f})"
T["t3"]=[["Outcome","Main model","+ South region","Excluding SD and NC"]]
for v in ["cvd_any","michd","stroke","costbar","persdoc","checkup","cholchk"]:
    r=m[(m.outcome==v)&(m.model=="main")].iloc[0]
    s=sens.get(v); T["t3"].append([lab[v],o(r.OR,r.lo,r.hi),o(*s[0]) if s else "not run",o(*s[1]) if s else "not run"])
sub=pd.read_csv("results_subgroups.csv")
T["t4"]=[["Subgroup","Uninsured: exp vs non (gap)","Cost barrier: exp vs non (gap)","Heart disease or stroke: exp vs non (gap)"]]
for g,l,name in [("income","<$25k","Income under $25k"),("income","$25k-<50k","$25k to <$50k"),("income","$50k-<100k","$50k to <$100k"),("income","$100k+","$100k or more"),
                 ("race","White","White, non-Hispanic"),("race","Black","Black, non-Hispanic"),("race","Hispanic","Hispanic"),("race","Other/Multiracial","Other/multiracial")]:
    row=[name]
    for v in ["uninsured","costbar","cvd_any"]:
        r=sub[(sub.group==g)&(sub.level==l)&(sub['var']==v)].iloc[0]; row.append(f"{r.exp:.1f} vs {r.non:.1f} ({r.gap:+.1f})")
    T["t4"].append(row)
pint=m[m.model!="main"].groupby(["outcome","model"]).p_interaction.first()
T["pint"]={f"{a}_{b}":pv(v) for (a,b),v in pint.items()}
import os
if os.path.exists("ml_performance.csv"):
    ml=pd.read_csv("ml_performance.csv")
    T["t5"]=[["Outcome","Model","AUC (SD)","PR-AUC","Brier"]]+[[r.outcome,r.model,f"{r.auc_mean:.3f} ({r.auc_sd:.3f})",f"{r.pr_auc:.3f}",f"{r.brier:.4f}"] for r in ml.itertuples()]
json.dump(T,open("tables.json","w"),indent=1); print(json.dumps(T["pint"],indent=1))
