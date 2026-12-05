from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator
from matplotlib.lines import Line2D
root = Path(__file__).resolve().parent
data = root / "data"
figs = root / "figures"
figs.mkdir(exist_ok=True)
plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":9, "axes.titlesize":10, "axes.titleweight":"bold",
                     "axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#666666",
                     "axes.labelcolor":"#222222","xtick.color":"#444444","ytick.color":"#444444",
                     "pdf.fonttype":42, "axes.axisbelow":True})
red = "#a13337"
black = "#262626"
def style(ax, title, x, y):
    ax.set_title(title, loc="left", pad=6)
    ax.set_xlabel(x); ax.set_ylabel(y)
    ax.grid(axis="y", color="#dadada", linewidth=.55)
def save(fig, name):
    fig.savefig(figs/name, bbox_inches="tight", pad_inches=.04)
    plt.close(fig)
p = pd.read_csv(data/"fixed_profiles.csv").query("x_over_L==0.5")
wall = pd.read_csv(data/"presentation_wall_curve_check.csv")
iso = pd.read_csv(data/"isothermal_wall_loads.csv").query("run=='presentation' and method=='1.50_delta99'")
mid = iso.iloc[1]
fig, ax = plt.subplots(2,2,figsize=(7.3,4.5))
fig.subplots_adjust(wspace=.33,hspace=.69,top=.90)
for a, q, m, title, ylabel, scale in [
        (ax[0,0],"u_cfd_over_Ue","u_similarity_over_Ue","(a)  Speed at mid-length",r"$u/U_e$",1),
        (ax[0,1],"T_cfd_over_Te","T_similarity_over_Te","(b)  Temperature at mid-length","Static temperature (K)",mid.TM_wall_T_K)]:
    a.plot(p.n_m*1000,p[m]*scale,color=red,ls="--",lw=1.9)
    a.plot(p.n_m*1000,p[q]*scale,color=black,lw=1.5)
    style(a,title,"Distance from wall (mm)",ylabel)
    a.set_xlim(0,2.2)
for a, cfd, sim, title, ylabel,factor in [
        (ax[1,0],"volume_tau_Pa","TM_wall_tau_Pa","(c)  Wall shear stress","Shear (Pa)",1),
        (ax[1,1],"volume_q_W_m2","TM_wall_q_W_m2","(d)  Heat flux into the wall",r"Heat flux (kW/m$^2$)",.001)]:
    x=wall.x_over_L
    a.plot(x,mid[sim]*np.sqrt(.5/x)*factor,color=red,ls="--",lw=1.9)
    a.plot(x,wall[cfd]*factor,color=black,lw=1.5)
    style(a,title,r"Axial position, $x/L$",ylabel); a.set_xticks([.1,.3,.5,.7,.9])
fig.legend(handles=[Line2D([],[],color=black,label="SU2 fine grid"),Line2D([],[],color=red,ls="--",label="Baseline similarity")],loc="upper center",bbox_to_anchor=(.54,1.055),ncol=2,frameon=False)
save(fig,"fixed_wall.pdf")
nasa=pd.read_csv(data/"nasa_stations.csv")
curv=pd.read_csv(data/"adiabatic_curvature_diagnostic.csv").query("run=='fine_8in'")
fig,ax=plt.subplots(1,2,figsize=(7.3,2.9))
fig.subplots_adjust(wspace=.34,bottom=.20,top=.74)
for a,relative in zip(ax,[False,True]):
    for vals,lab,col,ls,mark in [
            (nasa.NASA_figure_K,"NASA measurements",black,"-","o"),
            (nasa.similarity_K,"Baseline similarity","#666666", "--",None),
            (nasa.CFD_fine_8in_K,"SU2 fine grid",red,"-","s"),
            (curv.CFD_sample_plus_curvature_K,"Local edge + curvature","#526d80",":","^")]:
        a.plot(nasa.x_in,vals.to_numpy()-(vals.iloc[0] if relative else 0),color=col,ls=ls,marker=mark,
               lw=1.6,ms=4.3,label=lab,markerfacecolor="white" if mark=="o" else col)
    style(a,"(b)  Rise from the first station" if relative else "(a)  Wall temperature","Axial position (in)",r"$T_w - T_{w,1}$ (K)" if relative else r"$T_w$ (K)")
    a.set_xticks([2,3,4,5,6])
ax[0].set_ylim(387.5,394.6); ax[0].set_yticks([388,390,392,394]); ax[1].set_yticks([0,1,2,3,4]); ax[1].set_ylim(-.2,4.2)
fig.legend(*ax[0].get_legend_handles_labels(),loc="upper center",bbox_to_anchor=(.5,1.09),ncol=2,frameon=False,columnspacing=1.8)
save(fig,"adiabatic_wall.pdf")
