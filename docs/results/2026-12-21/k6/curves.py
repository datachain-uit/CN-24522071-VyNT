"""Extract scalar series and draw K6 training figures. No simulator calls."""
import argparse, os
from pathlib import Path
import numpy as np
import pandas as pd
os.environ.setdefault("MPLCONFIGDIR",str(Path("artifacts/k6_20261221/mpl").resolve()))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from verify import events

COLORS=["#006DA3","#C24B15","#008067","#8146A1","#A77400"]
NAVY="#172F46"
JOBS="avg num concurrent jobs"
DURATION="avg job duration"
PPO=["policy loss","entropy","approx kl div"]
WINDOW=25
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,
    "axes.spines.right":False,"axes.spines.left":False,"axes.edgecolor":"#A1B1C0",
    "axes.labelcolor":NAVY,"text.color":NAVY,"xtick.color":"#384F61","ytick.color":"#384F61",
    "axes.titleweight":"bold","legend.frameon":False,"lines.linewidth":1.6})

def extract(root):
    records=[]
    for i in range(5):
        tagmap=events(root/f"seed{i}")
        for j in range(500):
            records.append(dict(seed=i,iteration=j+1,step=j,wall_time=tagmap["entropy"][j].wall_time,
                                **{t:s[j].value for t,s in tagmap.items()}))
    return pd.DataFrame(records)

def setup(ax,ylabel,bottom=False):
    ax.set_xlim(1,500)
    ax.set_xticks([1,100,200,300,400,500])
    ax.grid(axis="y",color="#DBE4EA",linewidth=0.65)
    ax.set_axisbelow(True)
    ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.tick_params(axis="both",length=0,pad=6)
    ax.set_ylabel(ylabel,labelpad=10)
    if bottom: ax.set_xlabel("PPO iteration")
    ax.margins(y=.12)

def figure(title,subtitle,n=2):
    fig,axes=plt.subplots(n,1,figsize=(9,2.45*n+1.65),sharex=True)
    fig.subplots_adjust(left=.135,right=.964,top=1-1.30/(2.45*n+1.65),bottom=.72/(2.45*n+1.65),hspace=.29)
    fig.text(.07,.96,title,va="top",fontsize=15,fontweight="bold")
    fig.text(.07,.96-.34/(2.45*n+1.65),subtitle,va="top",fontsize=9,color="#465D70")
    return fig,axes

def save(fig,axes,out,name):
    axes[0].legend(loc="lower left",bbox_to_anchor=(0,1.01),ncol=5,borderaxespad=0,fontsize=9)
    fig.savefig(out/(name+".png"),dpi=300,facecolor="white")
    plt.close(fig)

def smooth(s):
    return s.rolling(WINDOW,min_periods=WINDOW).mean()

def plots(df,folder,seeds=(0,1,2,3,4)):
    out=folder/"figures"
    out.mkdir(exist_ok=True,parents=True)
    traces={i:df[df.seed==i].set_index("iteration") for i in seeds}
    panels=[(JOBS,"Concurrent jobs"),(DURATION,"Job duration (s)")]
    for i,d in traces.items():
        if i<3: continue  # Original per-seed plots are in the 20 December archive.
        fig,ax=figure(f"Decima training   /   Seed {i}","Training rollouts only. Duration uses the simulator’s buffer of up to 200 completed jobs per worker.")
        for k,(tag,label) in enumerate(panels):
            a=ax[k]
            setup(a,label,k==1)
            a.plot(d.index,d[tag],color=COLORS[i],alpha=.36,lw=.9,label="Raw scalar")
            a.plot(d.index,smooth(d[tag]),color=COLORS[i],label="Trailing 25-iteration mean")
        save(fig,ax,out,f"learning_curve_seed{i}")
    if len(seeds)<5: return
    fig,ax=figure("Training trajectories across seeds","Each line is a trailing 25-iteration mean. Job duration already includes within-worker averaging.")
    for k,(tag,label) in enumerate(panels):
        setup(ax[k],label,k==1)
        for i,d in traces.items():
            ax[k].plot(d.index,smooth(d[tag]),color=COLORS[i],label=f"Seed {i}")
    save(fig,ax,out,"learning_curve_all_seeds")
    fig,ax=figure("Variation across five training seeds","The band shows one sample standard deviation across raw seed values at each iteration.")
    grouped=df.groupby("iteration")[[JOBS,DURATION,*PPO]]
    means,sd=grouped.mean(),grouped.std(ddof=1)
    pd.concat([means.add_suffix("_mean"),sd.add_suffix("_sample_sd")],axis=1).to_csv(folder/"mean_std.csv")
    for k,(tag,label) in enumerate(panels):
        setup(ax[k],label,k==1)
        m,s=means[tag],sd[tag]
        ax[k].fill_between(m.index,m-s,m+s,color="#CBDDEA",alpha=.75,label="Mean ± 1 SD")
        ax[k].plot(m.index,m,color="#547795",lw=.9,label="Raw mean")
        ax[k].plot(m.index,smooth(m),color=NAVY,label="Trailing 25-iteration mean")
    save(fig,ax,out,"learning_curve_mean_std")
    fig,ax=figure("PPO diagnostics across seeds","Faint lines show raw scalars. Solid lines show trailing 25-iteration means. Loss and KL use trainer magnitudes.",3)
    for k,(tag,label) in enumerate(zip(PPO,["Policy loss","Entropy","Approx. KL"])):
        setup(ax[k],label,k==2)
        for i,d in traces.items():
            ax[k].plot(d.index,d[tag],color=COLORS[i],alpha=.21,lw=.7)
            ax[k].plot(d.index,smooth(d[tag]),color=COLORS[i],label=f"Seed {i}")
    save(fig,ax,out,"ppo_diagnostics")
    records=[]
    for i,d in traces.items():
        for lo,hi in [(1,50),(51,100),(101,200),(201,300),(301,400),(401,450),(451,500)]:
            sub=d.loc[lo:hi]
            records.append(dict(seed=i,start=lo,end=hi,**{key:sub[key].mean() for key in means.columns},
                                jobs_sd=sub[JOBS].std(),duration_sd=sub[DURATION].std(),
                                mean_completed=sub["completed jobs count"].mean(),
                                mean_arrivals=sub["job arrival count"].mean()))
    windows=pd.DataFrame(records)
    windows.to_csv(folder/"windows.csv",index=False)
    grouped=windows.groupby(["start","end"])[list(means.columns)]
    pd.concat([grouped.mean().add_suffix("_mean"),grouped.std(ddof=1).add_suffix("_sample_sd")],
              axis=1).to_csv(folder/"window_summary.csv")

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--root",type=Path,default=Path("results/train/decima_small_20261220"))
    parser.add_argument("--output",type=Path,default=Path(__file__).resolve().parent)
    parser.add_argument("--from-csv",action="store_true")
    args=parser.parse_args()
    args.output.mkdir(exist_ok=True,parents=True)
    path=args.output/"training_metrics.csv"
    if args.from_csv:
        df=pd.read_csv(path,float_precision="round_trip")
    else:
        df=extract(args.root)
        df.to_csv(path,index=False)
    assert df.groupby("seed").size().to_dict()=={i:500 for i in range(5)}
    assert np.isfinite(df.to_numpy()).all()
    assert all(d.iteration.tolist()==list(range(1,501)) for _,d in df.groupby("seed"))
    plots(df,args.output)
