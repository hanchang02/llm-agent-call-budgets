"""Create the vector figure used in the report. Optional dependency: Matplotlib."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

from agent import ROOT
from reservations import FAULTS, POLICIES


def main():
    metrics=json.loads((ROOT/"results"/"metrics.json").read_text(encoding="utf-8"))
    labels=["No fault", "Pre-write timeout", "Lost receipt", "Rate limit", "Missing end time"]
    colors=LinearSegmentedColormap.from_list("counts",["#f3f4ef","#9fcec2","#0c625c"])
    fig, axes=plt.subplots(3,2,figsize=(6.5,5.25),sharey=True)
    for i, (key,name) in enumerate([("qwen","Qwen3 8B"),("qwen32","Qwen3 32B"),("llama","Llama 3.1 8B")]):
        by={(r["policy"],r["budget"],r["fault"]):r for r in metrics[key]["table"] if r["start"]=="controlled"}
        for j,budget in enumerate((1,2)):
            ax=axes[i,j]
            vals=[[by[p,budget,f]["strict_success"] for p in POLICIES] for f in FAULTS]
            ax.set_xlim(-0.5,2.5)
            ax.set_ylim(4.5,-0.5)
            for y,row in enumerate(vals):
                for x,v in enumerate(row):
                    ax.add_patch(Rectangle((x-.5,y-.5),1,1,facecolor=colors(v/24),
                                           edgecolor="white",linewidth=.45))
                    ax.text(x,y,str(v),ha="center",va="center",fontsize=8.6,color="white" if v>=19 else "#192c28")
            ax.set_title(f"{name}  /  {budget} call"+("s" if j else ""),fontsize=9.2,weight="bold")
            ax.set_yticks(range(len(labels)),labels,fontsize=8)
            ax.set_xticks(range(3),["Retry","Typed","Bounded"],fontsize=8)
            ax.tick_params(length=0,pad=3)
            for spine in ax.spines.values():spine.set_visible(False)
    fig.subplots_adjust(left=.23,right=.985,top=.93,bottom=.055,wspace=.12,hspace=.45)
    fig.savefig(ROOT/"results"/"faults.pdf",bbox_inches="tight",pad_inches=.04)
    fig.savefig(ROOT/"results"/"faults.png",dpi=210,bbox_inches="tight",pad_inches=.04)


if __name__=="__main__":
    main()
