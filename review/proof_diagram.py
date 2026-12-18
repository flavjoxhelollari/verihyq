"""Render the structure of a VeriHyQ derivation."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams.update({"pdf.fonttype":42,"font.family":"DejaVu Sans"})
fig = plt.figure(figsize=(7.3,2.42))
ax = fig.add_axes([0,0,1,1], xlim=(0,730), ylim=(0,242))
ax.axis("off")
ink = "#142E44"
blue = "#006B9A"
teal = "#006B62"
ochre = "#95400F"


def block(x,y,w,h,title,sub,color,fill):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0,rounding_size=4",
                                facecolor=fill,edgecolor=color,lw=.75))
    ax.text(x+w/2,y+h-16,title,ha="center",va="center",fontsize=9.1,color=color,weight="bold")
    ax.text(x+w/2,y+(h-24)/2,sub,ha="center",va="center",fontsize=8.55,
            color=ink,linespacing=1.45)


def arrow(x,y,u,v):
    ax.add_patch(FancyArrowPatch((x,y),(u,v),arrowstyle="-|>",color=ink,
                                mutation_scale=9,lw=.95,shrinkA=1,shrinkB=1))


block(4,159,229,79,"Stage rules",
      "Encoder and channel sensitivity\nMeasurement and readout bounds",teal,"#EBF7F3")
block(250,159,230,79,"Decision rules",
      "R-Encl  ·  R-Gap$^\\star$  ·  R-Split\nEnclosures and rival score gaps",blue,"#EFF7FC")
block(497,159,229,79,"Sampling and device rules",
      "R-Shot  ·  R-Device  ·  R-Drift\nSampling error and gate drift",ochre,"#FEF5EC")
block(4,86,722,52,"Composition of relational judgments",
      "R-Seq and R-SeqP compose stages. R-Conseq weakens the claim. Failure probabilities add up to a cap of one.",
      ink,"#F3F6F9")
for x in (118,365,612):
    arrow(x,159,x,138)
for x in (180,550):
    arrow(x,86,x,65)
block(4,4,350,61,"Soundness theorem","Every derivable judgment holds\nunder its stated premises.",teal,"#EBF7F3")
block(376,4,350,61,"Independent checker","For each trace, verify the rule applications,\nnumerical bounds and coverage of the region.",blue,"#EFF7FC")
fig.savefig("relational_proof_architecture.pdf",metadata={"CreationDate":None})
