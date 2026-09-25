import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.image as mpimg
from matplotlib.patches import FancyBboxPatch
NV="#1F3A5F"; OR="#D9772B"; GR="#8A9BAE"
fig=plt.figure(figsize=(16,10.2),dpi=150); fig.patch.set_facecolor("white")
fig.text(0.02,0.965,"Medicaid Expansion States Have Fewer Adults Locked Out of Care",fontsize=22,fontweight="bold",color=NV,va="top")
fig.text(0.02,0.925,"U.S. adults, BRFSS 2023 (n = 425,106; 48 states + DC). Survey-weighted, age-adjusted.   Gray = expansion states (37)   Orange = non-expansion states (12)",fontsize=10.5,color="#444",va="top")
bans=[("Uninsured","6.9%","12.4%","Nearly twice as many adults uninsured"),
      ("Skipped a doctor due to cost","10.3%","14.5%","4.2 more adults in 100 went without care"),
      ("Heart attack, CHD, or stroke*","8.4%","9.6%","*Gap disappears after accounting for region")]
for i,(t,e,n,s) in enumerate(bans):
    x=0.02+i*0.325; ax=fig.add_axes([x,0.755,0.31,0.15]); ax.set_axis_off()
    ax.add_patch(FancyBboxPatch((0,0),1,1,boxstyle="round,pad=0,rounding_size=0.04",fc="#EEF2F6",ec="none",transform=ax.transAxes))
    ax.text(0.05,0.82,t,fontsize=12,fontweight="bold",color=NV,transform=ax.transAxes)
    ax.text(0.05,0.38,e,fontsize=30,fontweight="bold",color=GR,transform=ax.transAxes)
    ax.text(0.37,0.38,"vs",fontsize=14,color="#777",transform=ax.transAxes)
    ax.text(0.47,0.38,n,fontsize=30,fontweight="bold",color=OR,transform=ax.transAxes)
    ax.text(0.05,0.1,s,fontsize=9.5,color="#444",style="italic",transform=ax.transAxes)
def place(img,rect):
    ax=fig.add_axes(rect); ax.imshow(mpimg.imread(img)); ax.set_axis_off()
place("figA.png",[0.01,0.39,0.47,0.35]); place("figB.png",[0.51,0.38,0.47,0.37])
place("figC.png",[0.02,0.0,0.52,0.37])
ax=fig.add_axes([0.57,0.03,0.41,0.31]); ax.set_axis_off()
ax.add_patch(FancyBboxPatch((0,0),1,1,boxstyle="round,pad=0,rounding_size=0.03",fc="#EEF2F6",ec="none",transform=ax.transAxes))
ax.text(0.04,0.9,"Coverage opens the door to care; heart health will take longer",fontsize=12.5,fontweight="bold",color=NV,transform=ax.transAxes)
txt=("• The biggest immediate gain from expansion would reach the lowest-income\n  adults: 1 in 4 earning under $25k is uninsured in non-expansion states.\n"
     "• Heart disease is concentrated in the South in both expansion and\n  non-expansion states; track it over years, not one survey.\n\n"
     "Caveats: cross-sectional association, not causation; self-reported\ndiagnoses; state policy applied to individuals; KY and PA not in 2023 data.\n\n"
     "Sources: CDC BRFSS 2023; KFF Status of State Medicaid Expansion Decisions.")
ax.text(0.04,0.8,txt,fontsize=10,color="#333",va="top",linespacing=1.45,transform=ax.transAxes)
plt.savefig("dashboard.png",dpi=150); print("ok")
