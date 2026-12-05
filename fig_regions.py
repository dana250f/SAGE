"""Fig. 1: stage-specific anatomical priors on the population template."""
import os, numpy as np, json, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from paths import TEMPLATE, REGIONS, FIGS, need
from matplotlib.patches import Patch
from PIL import Image
T=np.load(need(TEMPLATE,'run: python build_masks.py 1.0')); R=dict(np.load(need(REGIONS,'run: python make_regions.py')))
cols={'MTL':(0.86,0.15,0.15),'PCC':(0.95,0.7,0.0),'VENT':(0.1,0.55,0.95),'TPC':(0.2,0.7,0.3)}
names={'MTL':'Medial temporal lobe (hippocampus, amygdala, entorhinal, PHG)','PCC':'Posterior cingulate / precuneus','VENT':'Ventricles (incl. temporal horns)','TPC':'Temporo-parietal neocortex'}
stage={'Non-Demented':['MTL','VENT'],'Very Mild':['MTL','PCC'],'Mild+':['MTL','PCC','VENT','TPC']}
levels=[2,8,16,26]
fig,ax=plt.subplots(3,4,figsize=(7.2,6.0))
for i,(s,regs) in enumerate(stage.items()):
    for j,lv in enumerate(levels):
        t=T[lv][::-1]/T.max(); rgb=np.stack([t]*3,-1)*0.85
        for k in regs:
            m=R[k][lv][::-1].astype(bool); rgb[m]=0.4*rgb[m]+0.6*np.array(cols[k])
        ax[i,j].imshow(rgb); ax[i,j].set_xticks([]); ax[i,j].set_yticks([])
        if i==0: ax[i,j].set_title(f'level {lv}',fontsize=8)
    ax[i,0].set_ylabel(s,fontsize=9)
fig.legend(handles=[Patch(color=cols[k],label=names[k]) for k in cols],loc='lower center',ncol=2,fontsize=7,frameon=False)
plt.tight_layout(rect=(0,0.07,1,1)); os.makedirs(FIGS,exist_ok=True); plt.savefig(os.path.join(FIGS,'stage_masks.pdf')); plt.savefig(os.path.join(FIGS,'stage_masks.png'),dpi=150)
