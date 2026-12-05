"""Build per-level anatomical region masks (208x176, 32 levels) from propagated atlas labels."""
import os, numpy as np
from scipy import ndimage as ndi
from paths import ATLAS_LABELS, TEMPLATE, REGIONS, FIGS, need
L=np.load(need(ATLAS_LABELS,'run: python build_masks.py 1.0')); T=np.load(need(TEMPLATE,'run: python build_masks.py 1.0'))
G={
 'MTL':[47,48,31,32,116,117,170,171,49,50],            # hippocampus, amygdala, entorhinal, parahippocampal, temporal horn
 'PCC':[166,167,168,169],                               # posterior cingulate + precuneus
 'VENT':[51,52,4,49,50],                                # lateral, 3rd ventricles, temporal horns
 'TPC':[200,201,154,155,132,133,202,203,184,185,206,207,122,123,106,107,194,195,198,199,174,175], # temporo-parietal neocortex
}
dil={'MTL':4,'PCC':2,'VENT':3,'TPC':2}
out={}
for k,ids in G.items():
    m=np.isin(L,ids)
    st=ndi.generate_binary_structure(2,1)
    m=np.stack([ndi.binary_dilation(s,st,iterations=dil[k]) for s in m])
    out[k]=m
brain=T>0.08*T.max()
out['BRAIN']=np.stack([ndi.binary_fill_holes(b) for b in brain])
np.savez_compressed(REGIONS,**{k:v.astype(np.uint8) for k,v in out.items()})
for k,v in out.items(): print(k, 'area frac per level (min/mean/max):', np.round(v.reshape(32,-1).mean(1).min(),3), np.round(v.reshape(32,-1).mean(1).mean(),3), np.round(v.reshape(32,-1).mean(1).max(),3), 'levels present', int((v.reshape(32,-1).sum(1)>0).sum()))
# visual
from PIL import Image
rows=[]
for lv in [0,4,8,14,20,27]:
    t=T[lv]/T.max()*255; rgb=np.stack([t,t,t],-1)*0.7
    cols={'MTL':[255,40,40],'PCC':[255,200,0],'VENT':[40,200,255],'TPC':[60,220,60]}
    for k,c in cols.items():
        m=out[k][lv]; rgb[m]=0.45*rgb[m]+0.55*np.array(c)
    rows.append(rgb)
os.makedirs(FIGS,exist_ok=True)
Image.fromarray(np.concatenate(rows,1).astype(np.uint8)).resize((176*6*2//2,208)).save(os.path.join(FIGS,'regions_preview.png'))
