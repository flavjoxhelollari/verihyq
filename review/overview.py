"""Draw the framework diagram with embedded vector type."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.lines import Line2D

plt.rcParams.update({"pdf.fonttype":42, "font.family":"DejaVu Sans",
                     "mathtext.fontset":"dejavusans"})
ink, blue, teal, muted = "#142E44", "#006B9A", "#006B62", "#405569"
fig = plt.figure(figsize=(7.3, 3.33))
ax = fig.add_axes([0,0,1,1], xlim=(0,730), ylim=(0,333))
ax.axis("off")


def label(x, y, s, color=ink, size=8.6, weight="normal", align="center"):
    ax.text(x, y, s, color=color, fontsize=size, weight=weight,
            ha=align, va="center", linespacing=1.33)


def panel(x, y, w, h, face, edge):
    ax.add_patch(FancyBboxPatch((x,y), w,h, boxstyle="round,pad=0,rounding_size=5",
                                facecolor=face, edgecolor=edge, lw=.8))


def arrow(x, y, u, v, color=ink):
    ax.add_patch(FancyArrowPatch((x,y), (u,v), arrowstyle="-|>", color=color,
                                mutation_scale=9, lw=.95, shrinkA=1, shrinkB=1))


def heading(x,y,s,col):
    label(x,y,s,col,9.5,"bold","left")


heading(5,319,"A    Hybrid classifier",ink)
labels = [("Input",r"$x_0$"),("Classical encoder",r"$a=f(x_0)$"),
          ("Quantum encoding",r"$\bigotimes_i R_y(a_i)$"),
          ("Circuit and measurement",r"$z_i=\langle Z_i\rangle$"),
          ("Readout",r"$\ell=Wz+b$")]
spans = [(5,77),(106,138),(268,140),(432,182),(638,87)]
for k,((name,eq),(x,w)) in enumerate(zip(labels,spans)):
    panel(x,246,w,55,"#F3F6F9","#A9BACA")
    label(x+w/2,284,name,ink,8.2,"bold")
    label(x+w/2,262,eq,ink,9.5)
    if k:
        arrow(sum(spans[k-1]),273,x,273)
heading(5,222,"B    Proof of label preservation",blue)
label(722,222,r"Reference class  $y=\mathrm{arg\,max}_k\,\ell_k(x_0)$",muted,8.4,"normal","right")
for x,w,title,a,b in [
    (5,158,"Input region",r"$x\in[0,1]^n$",r"$\|x-x_0\|_2\leq r$"),
    (187,156,"Angle enclosure",r"$f(x)\in\mathcal{A}$","for every valid input"),
    (367,176,"Rival score bounds",r"$\ell_y(x)-\ell_j(x)\geq m_j$",r"for every $j\ne y$"),
    (567,158,"Proof checker","Validate the bounds","and any subdivision")]:
    panel(x,124,w,79,"#ECF6FB","#80B1CA")
    label(x+w/2,184,title,blue,8.65,"bold")
    label(x+w/2,161,a,ink,8.7)
    label(x+w/2,140,b,ink,8.5)
    if x>5:
        arrow(x-24,164,x,164,blue)
panel(5,79,720,34,"#E7F5F1","#88BDB3")
label(365,96,r"An accepted proof with $m_j>0$ for every rival guarantees label $y$ throughout the input region.",teal,8.85,"bold")
arrow(646,124,646,113,teal)
heading(5,59,"C    Distributional guarantees",ink)
label(724,59,r"Total variation distance between output distributions",muted,8.25,"normal","right")
for x,title,sub in [(120,"Robustness","Same model, nearby inputs"),
                    (365,"Stability","Same input, perturbed model"),
                    (610,"Reliability","Deployment versus reference")]:
    label(x,35,title,ink,8.5,"bold")
    label(x,14,sub,muted,8.5)
for x in (241,489):
    ax.add_line(Line2D([x,x],[5,43],color="#C4D2DE",lw=.85))
fig.savefig("overview_of_verihyq.pdf",metadata={"CreationDate":None})
