import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
fig,ax=plt.subplots(figsize=(9,4.95))
ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
def box(x,y,w,h,title,body):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.009,rounding_size=0.018',ec='#35647a',fc='#edf5f7',lw=1.3))
    ax.text(x+.015,y+h-.038,title,va='top',weight='bold',fontsize=11,color='#143e50')
    ax.text(x+.015,y+h-(.16 if "\n" in title else .112),body,va='top',fontsize=10,linespacing=1.35)
def arrow(a,b):
    ax.annotate('',xy=b,xytext=a,arrowprops=dict(arrowstyle='-|>',color='#35647a',lw=1.6))
box(.015,.64,.42,.32,'Image and available resources','Image dimensions and channel count\nStorage and memory limits')
box(.015,.04,.42,.50,'Imaging tasks evaluated','Spatial viewing and regional reads\nWavelength images and band scrolling\nSpectrum and region-of-interest extraction\nSpectral angle mapping\nWhole-cube PCA in the extension')
box(.52,.53,.46,.43,'Choose chunk dimensions and\nstored resolutions','Estimate preparation and task times.\nCount how often each task will occur.\nAmong settings within estimated limits,\nchoose the shortest predicted total time.')
box(.52,.04,.46,.28,'Recommended OME-Zarr configuration','Channels and pixels per chunk\nNumber of stored image resolutions')
arrow((.45,.80),(.51,.80));arrow((.45,.34),(.51,.61));arrow((.75,.516),(.75,.338))
fig.subplots_adjust(left=0,right=1,top=1,bottom=0)
fig.savefig('Figure1.png',dpi=240,facecolor='white')
