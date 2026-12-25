"""Vector figures for the frozen study and extensions. Requires Matplotlib only."""
import json
from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D


folder=Path(__file__).resolve().parent/"analysis"
data=json.loads((folder/"summary.json").read_text(encoding="utf-8"))
models=["qwen","qwen32","llama"]
policies=["retry","typed","bounded"]
names=["Qwen3-8B","Qwen3-32B","Llama 3.1-8B"]
dark="#152937"
blue="#006DAA"
amber="#AF4A00"
slate="#657682"
rule="#CCD5DC"
bg="#F2F5F7"
mpl.rcParams.update({"font.size":8,"font.family":"DejaVu Sans","axes.labelcolor":dark,"text.color":dark,
    "xtick.color":slate,"ytick.color":slate,"axes.spines.top":False,"axes.spines.right":False,
    "axes.spines.left":False,"axes.edgecolor":rule,"axes.axisbelow":True,"pdf.fonttype":42,
    "svg.fonttype":"none","svg.hashsalt":"A4Dec15","axes.unicode_minus":True,"text.usetex":False})
def one(block,m,**filters):
    rows=[r for r in data[block] if r["model"]==m and all(r[k]==v for k,v in filters.items())]
    assert len(rows)==1,(block,m,filters)
    return rows[0]

def save(fig,key):
    out=folder/"figures"
    out.mkdir(parents=True,exist_ok=True)
    for ext,meta in (("pdf",{"Creator":"MDS5110","CreationDate":None}),
                     ("svg",{"Creator":"MDS5110","Date":None}),("png",{"Software":"MDS5110"})):
        fig.savefig(out/(key+"."+ext),dpi=320,facecolor="white",metadata=meta)
    plt.close(fig)

def label(fig,x,y,t,size=8,**kwargs):
    fig.text(x,y,t,va="center",fontsize=size,**kwargs)

def budget():
    fig=plt.figure(figsize=(6.6,2.67))
    a=fig.add_axes([.535,.238,.294,.584])
    a.set(xlim=(-20,84),ylim=(-.5,5.5),yticks=[],xticks=[-20,0,20,40,60,80])
    a.tick_params(axis='x',length=2,pad=3,labelsize=7.2)
    a.grid(axis="x",linewidth=.5,color=rule)
    a.axvline(0,color=dark,lw=.9)
    for x,v,ha in [(.012,"Model","left"),(.213,"Calls","center"),(.293,"Retry","center"),(.371,"Typed","center"),(.463,"Bounded","center"),(.689,"Bounded minus typed","center"),(.922,"Gap (pp)","center")]:
        label(fig,x,.914,v,7.9,ha=ha,weight="bold")
    for y in [.859,.165,.238+.584/3,.238+.584*2/3]:
        fig.add_artist(Line2D([.01,.99],[y,y],lw=.55,color=rule,transform=fig.transFigure))
    for i,m in enumerate(models):
        label(fig,.012,.238+.584*(5-2*i)/6,names[i],8.1,weight="bold")
        for b in [1,2]:
            idx=6-2*i-b
            pos=.238+.584*(idx+.5)/6
            r=one("contrasts",m,comparison="bounded_minus_typed",budget=b)
            lo,mean,hi=[r[k] for k in ("low95_pp","delta_pp","high95_pp")]
            c,mark=(amber,"s") if b==1 else (blue,"o")
            label(fig,.213,pos,str(b),8.7,ha="center",weight="bold",color=c)
            vals=[one("core",m,policy=p,budget=b)["strict_success"] for p in policies]
            for x,n in zip([.293,.371,.463],vals):
                label(fig,x,pos,str(n),8.3,ha="center",weight="bold" if n==max(vals) else "normal")
            a.errorbar(mean,idx,xerr=[[mean-lo],[hi-mean]],color=c,capsize=2.5,fmt=mark,ms=4,lw=1.3)
            label(fig,.96,pos,f"{mean:+.1f}".replace("-","−"),8.5,ha="right",color=c,weight="bold")
    label(fig,.012,.120,"Strict successes out of 96 per policy and budget",7.6,color=slate)
    label(fig,.012,.047,"Calls exclude the first submission. Bars show 95% paired bootstrap intervals over 24 requests.",7.6,color=slate)
    save(fig,"01_budget")

def intervention():
    fig=plt.figure(figsize=(6.6,2.95))
    configs=[("original","typed"),("after_lookup","typed"),("original","bounded")]
    label(fig,.018,.926,"A   Database state and final reply",9.2,weight="bold")
    label(fig,.665,.926,"B   Both timeouts solved",9.2,weight="bold")
    a=fig.add_axes([.304,.20,.302,.65])
    b=fig.add_axes([.678,.20,.286,.65])
    for ax,cap in [(a,48),(b,24)]:
        ax.set(xlim=(0,cap*1.13),ylim=(-.65,8.65),xticks=[0,cap//2,cap],yticks=[])
        ax.grid(axis="x",color=rule,lw=.6)
        ax.tick_params(axis="x",labelsize=7.5,length=2,pad=2)
    for i,m in enumerate(models):
        for j,(arm,policy) in enumerate(configs):
            row=one("intervention",m,arm=arm,policy=policy)
            y=8-3*i-j
            yy=.20+.65*(y+.65)/9.30
            if j==1: label(fig,.012,yy,names[i],7.7,weight='bold')
            label(fig,.289,yy,["Typed","After lookup","Bounded"][j],7.4,ha="right")
            state,strict,both=[row[k] for k in ["state_ok","strict_success","both_strict_success"]]
            a.barh(y,strict,color=blue,height=.59)
            a.barh(y,state-strict,left=strict,color="#F5D5B0",edgecolor=amber,lw=.4,hatch="////",height=.59)
            a.text(strict-1.3,y,str(strict),ha="right",va="center",color="white",weight='bold',fontsize=7.3)
            if state>strict:
                a.text(state+1.2,y,str(state),ha="left",va="center",color=amber,fontsize=7.3)
            b.barh(y,both,color="#345568",height=.59)
            b.text(both+.55,y,str(both),va="center",ha="left",fontsize=7.3)
    for gap in (2.5,5.5):
        yy=.20+.65*(gap+.65)/9.3
        fig.add_artist(Line2D([.01,.985],[yy,yy],lw=.5,color=rule,transform=fig.transFigure))
    fig.legend(handles=[Patch(facecolor=blue,label="Strict success"),Patch(facecolor="#F5D5B0",hatch="////",edgecolor=amber,label="Correct state, failed reply"),Patch(facecolor="#345568",label="Both branches strictly successful")],
        loc="lower center",bbox_to_anchor=(.5,.004),ncol=3,handlelength=1.45,frameon=False,fontsize=7.4)
    save(fig,"02_after_lookup")

def wording():
    fig=plt.figure(figsize=(6.6,2.8))
    for x,txt in [(.014,"Model"),(.191,"Calls"),(.317,"A   First action is a lookup"),(.673,"B   Strict success")]:
        label(fig,x,.927,txt,8.2 if x<.3 else 8.6,weight='bold')
    for x2 in (0,1):
        cap=(24,48)[x2]
        ax=fig.add_axes([(.333,.693)[x2],.263,.244,.581])
        ax.set(xlim=(-1,cap+1),ylim=(-.5,5.5),yticks=[],xticks=[0,cap/4,cap/2,3*cap/4,cap])
        ax.grid(axis="x",color=rule,lw=.5)
        ax.tick_params(axis="x",length=2,pad=2,labelsize=7)
        for i,m in enumerate(models):
            if not x2: label(fig,.014,.263+.581*(5-2*i)/6,names[i],7.9,weight='bold')
            for b in [1,2]:
                y=6-i*2-b
                yy=.263+.581*(y+.5)/6
                if not x2:label(fig,.222,yy,str(b),8,ha="center")
                v,w=[one("wording",m,arm=arm,budget=b)[("status_first_requests","strict_success")[x2]] for arm in ("repeat","explicit")]
                ax.plot([v,w],[y+.10,y-.10],color=slate,lw=.9)
                ax.plot(v,y+.1,'o',color=blue,ms=4)
                ax.plot(w,y-.1,'s',color=amber,ms=3.7)
                label(fig,(.318,.675)[x2],yy,str(v),8,ha="right",color=blue,weight='bold')
                label(fig,(.591,.951)[x2],yy,str(w),8,ha="left",color=amber,weight='bold')
    for yy in (.866,.263+.581/3,.263+.581*2/3):
        fig.add_artist(Line2D([.01,.99],[yy,yy],lw=.55,color=rule,transform=fig.transFigure))
    fig.legend(handles=[Line2D([],[],marker='o',color=blue,ls='none',label="Original wording, rerun"),Line2D([],[],marker='s',color=amber,ls='none',label="Added budget sentence")],ncol=2,frameon=False,fontsize=7.7,loc="lower center",bbox_to_anchor=(.5,.059))
    label(fig,.5,.046,"A counts 24 requests. B counts 48 timeout branches. Both use fresh inference under model control.",7.5,ha='center',color=slate)
    save(fig,"03_wording")

def limits():
    fig=plt.figure(figsize=(6.6,2.48))
    for i,m in enumerate(models):
        a=fig.add_axes([.085+i*.327,.259,.24,.533])
        label(fig,.177+i*.327,.921,names[i],8.7,weight='bold',ha="center")
        a.set(xlim=(.75,3.25),ylim=(-1.9,26),xticks=[1,2,3],yticks=[0,12,24])
        a.grid(axis='y',color=rule,lw=.55)
        a.tick_params(axis='both',length=2,pad=2,labelsize=7)
        for j,(policy,sty,col,mark,delta) in enumerate(zip(policies,["-","--",":"],[dark,blue,amber],["o","s","^"],[-.075,0,.075])):
            cells=[one("rate_limit",m,policy=policy,budget=b) for b in (1,2,3)]
            ys=[r["strict_success"] for r in cells]
            assert all(r["n"]==24 for r in cells)
            a.plot([1+delta,2+delta,3+delta],ys,color=col,label=["Retry","Typed","Bounded"][j],
                   lw=1.05,linestyle=sty,marker=mark,ms=4,markeredgecolor=col,markerfacecolor="white")
    label(fig,.014,.53,"Strict successes / 24",7.5,rotation=90,ha="center")
    fig.legend(*a.get_legend_handles_labels(),loc="lower center",bbox_to_anchor=(.5,.057),frameon=False,ncol=3,fontsize=7.8)
    label(fig,.5,.042,"Additional tool calls after rate limiting. A third immediate retry reaches the release time.",7.6,ha="center",color=slate)
    save(fig,"04_rate_limit")

if __name__=="__main__":
    budget()
    intervention()
    if "wording" in data:
        wording()
        limits()
