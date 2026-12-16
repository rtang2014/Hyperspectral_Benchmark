"""New scientific workflow diagrams; original manuscript images are untouched."""
import os
os.environ['MPLCONFIGDIR']='/private/tmp/ome_submission_mpl'
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch
from pathlib import Path
OUT=Path(__file__).resolve().parent
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9.2,'svg.fonttype':'none','mathtext.fontset':'dejavusans','figure.facecolor':'white','savefig.facecolor':'white'})
EDGE='#3A4856';BLUE='#174D70';PALE='#EEF4F7';GRAY='#F4F4F4'
def setup(w,h):
 f,ax=plt.subplots(figsize=(w,h));f.subplots_adjust(0,0,1,1);ax.set_xlim(0,1);ax.set_ylim(0,1);ax.axis('off');return f,ax
def box(ax,x,y,w,h,text,fc=GRAY,fontsize=9.2,lw=.9):
 p=FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.006,rounding_size=0.008',facecolor=fc,edgecolor=EDGE,lw=lw);ax.add_patch(p)
 ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=fontsize,linespacing=1.28,color='#111111');return p
def arrow(ax,start,end,style='-',lw=1,color=EDGE):
 ax.add_patch(FancyArrowPatch(start,end,arrowstyle='-|>',mutation_scale=9,linewidth=lw,color=color,linestyle=style,shrinkA=1.5,shrinkB=1.5))
def save(f,name):
 f.savefig(OUT/(name+'.png'),dpi=360);f.savefig(OUT/(name+'.svg'));plt.close(f)

f,a=setup(6.4,6.0)
a.text(.02,.976,'Executed selector pilot',fontsize=13.5,weight='bold',ha='left',va='top')
a.text(.02,.932,'Offline calibration',fontsize=10,weight='bold',color=BLUE,ha='left',va='top')
y=.775;h=.118;w=.28;xs=[.02,.36,.70]
box(a,xs[0],y,w,h,'Beef and Canola\n64 × 128 × 256 each\n6 configurations each',PALE,9.1)
box(a,xs[1],y,w,h,'12 calibration builds\nand operation timings\nnonnegative model fitting',PALE,9.0)
box(a,xs[2],y,w,h,'Frozen operation models\nand construction model\nused in online scoring',PALE,9.0)
arrow(a,(.307,y+h/2),(.352,y+h/2));arrow(a,(.647,y+h/2),(.692,y+h/2))
a.text(.02,.731,'Online selection',fontsize=10,weight='bold',color=BLUE,ha='left',va='top')
y1=.545;h1=.129
box(a,.02,y1,w,h1,'Input geometry, workload\nfrequencies, horizon N,\nstorage and memory caps',GRAY,9.0)
box(a,.36,y1,w,h1,'Finite grid: 27 total\n6 calibration configurations\nexcluded; 21 ranked',GRAY,9.0)
box(a,.70,y1,w,h1,'Raw sampling + geometry\nestimate stored bytes\nand lifecycle memory',GRAY,9.0)
arrow(a,(.307,y1+h1/2),(.352,y1+h1/2));arrow(a,(.647,y1+h1/2),(.692,y1+h1/2))
y2=.345;h2=.129
box(a,.70,y2,w,h2,'Filter candidates by\nestimated storage\nand memory limits',GRAY,9.1)
box(a,.36,y2,w,h2,'Score using frozen models\n'+r'$\widehat C_{\mathrm{build}} + N\,\sum_j w_j\widehat T_j$'+'\nchoose the lowest cost',GRAY,9.0)
box(a,.02,y2,w,h2,'Recommended configuration\nor explicit\nno-feasible outcome',GRAY,9.0)
arrow(a,(.84,y1-.006),(.84,y2+h2+.008));arrow(a,(.692,y2+h2/2),(.648,y2+h2/2));arrow(a,(.352,y2+h2/2),(.308,y2+h2/2))
a.text(.02,.283,'Held-out evaluation',fontsize=10,weight='bold',color=BLUE,ha='left',va='top')
box(a,.02,.078,.96,.146,'Fresh session: 20 paired blocks × 6 operations × 27 configurations × 5 inputs\n16,200 checked outputs; 12,600 across the 21 held-out configurations\nCompare with the measured-feasible best among 21 and, for unseen inputs, all 27',PALE,9.0)
a.plot([.16,.16,.95],[.338,.31,.31],color=EDGE,lw=1,linestyle='--')
arrow(a,(.95,.31),(.95,.231),style='--')
a.text(.02,.033,'Geo and Indian Pine are input holdouts. Validation timings never enter model fitting or ranking.',fontsize=8.2,ha='left',va='center',color='#333333')
save(f,'figure1_executed_workflow')

f,a=setup(6.4,5.35)
a.text(.02,.975,'Deployment cost and payback boundary',fontsize=13,weight='bold',ha='left',va='top')
a.text(.02,.918,'Account for preparation before comparing the same workload',fontsize=9.6,ha='left',va='top',color='#333333')
box(a,.02,.728,.46,.135,'Calibration allocation\n'+r'$C_{\mathrm{cal}}/K = 34.984/K\ \mathrm{s}$'+'\nK deployments reuse one calibration',PALE,9.6)
box(a,.52,.728,.46,.135,'Online preparation\nSampling + ranking = 0.188603 s\nRecorded allocation per deployment',PALE,9.6)
a.text(.02,.671,'Selector deployment',fontsize=10.2,weight='bold',color=BLUE,ha='left',va='top')
box(a,.02,.524,.96,.103,r'$T_{\mathrm{selector}} = C_{\mathrm{cal}}/K + C_{\mathrm{online}} + C_{\mathrm{build,rec}} + N\,t_{\mathrm{rec}}$',GRAY,11.1)
a.plot([.25,.25,.45],[.722,.691,.691],color=EDGE,lw=1)
arrow(a,(.45,.691),(.45,.634));arrow(a,(.75,.722),(.75,.634))
a.text(.02,.473,'Feasible baseline with the same operation frequencies and horizon N',fontsize=10.0,weight='bold',color=BLUE,ha='left',va='top')
box(a,.02,.328,.96,.103,r'$T_{\mathrm{baseline}} = C_{\mathrm{build,base}} + N\,t_{\mathrm{base}}$',GRAY,11.1)
a.text(.02,.280,'Realized benefit',fontsize=10.2,weight='bold',color=BLUE,ha='left',va='top')
box(a,.02,.121,.96,.113,r'$\Delta T = T_{\mathrm{baseline}} - T_{\mathrm{selector}}$'+'\nPositive: time saved at N operations     Negative: deployment loses time',PALE,10.0)
a.text(.02,.067,r'$t=\sum_j w_j T_j$'+' is the measured recurring workload time. K = 1 charges full calibration.',fontsize=8.5,ha='left',va='center')
a.text(.02,.028,'Break-even is conditional on unchanged workload and timing; some comparisons have no payback.',fontsize=8.5,ha='left',va='center')
save(f,'figure9_deployment_boundary')
print('Created Figure 1 and Figure 9 as PNG and SVG')
