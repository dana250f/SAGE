"""Reconstruct subject groups and slice order in the Kaggle 4-class Alzheimer MRI dataset.
Each subject contributes 32 consecutive axial slices; adjacent slices of one subject are mutual
nearest neighbours, so mutual-2NN graph components recover subjects exactly."""
import numpy as np, os, json, sys
from PIL import Image
import scipy.sparse as sp, scipy.sparse.csgraph as cg
from paths import DATA, INDEX
# usage: python build_kaggle_index.py [data_root] [output_json]   (defaults: data/kaggle4, kaggle_index.json)
root=sys.argv[1] if len(sys.argv)>1 else DATA; out=sys.argv[2] if len(sys.argv)>2 else INDEX
CLASSES=['NonDemented','VeryMildDemented','MildDemented','ModerateDemented']
recs=[]
for cls in CLASSES:
    fs=sorted(os.listdir(os.path.join(root,cls)))
    imgs=np.stack([np.asarray(Image.open(os.path.join(root,cls,f)).convert('L'),dtype=np.float32) for f in fs])
    X=imgs[:, ::2, ::2].reshape(len(fs),-1); X=X-X.mean(1,keepdims=True); X/=np.linalg.norm(X,axis=1,keepdims=True)
    S=X@X.T; np.fill_diagonal(S,-1)
    nn=np.argsort(-S,1)[:,:2]
    r=np.repeat(np.arange(len(fs)),2); A=sp.coo_matrix((np.ones(len(r)),(r,nn.ravel())),shape=(len(fs),)*2).tocsr()
    M=A.multiply(A.T)
    n,lab=cg.connected_components(M,directed=False)
    for c in range(n):
        idx=np.where(lab==c)[0]
        sub=M[idx][:,idx].toarray()>0
        deg=sub.sum(1); ends=np.where(deg==1)[0]
        assert len(idx)==32 and len(ends)==2, (cls,c,len(idx),deg)
        order=[ends[0]]; prev=-1
        while len(order)<len(idx):
            cur=order[-1]; nb=[j for j in np.where(sub[cur])[0] if j!=prev]
            prev=cur; order.append(nb[0])
        for pos,k in enumerate(order):
            recs.append(dict(file=f'{cls}/{fs[idx[k]]}',cls=cls,subject=f'{cls[:3]}{c:03d}',pos=pos))
    print(cls,len(fs),'subjects',n,flush=True)
# orient chains: inferior vs superior end using brain area (top of head -> smaller area)
import collections
by=collections.defaultdict(list)
for r in recs: by[r['subject']].append(r)
for s,rs in by.items():
    rs.sort(key=lambda r:r['pos'])
    a=[(np.asarray(Image.open(os.path.join(root,r['file'])).convert('L'))>15).sum() for r in rs]
    flip = np.mean(a[:4]) < np.mean(a[-4:])   # level 0 = largest-area end
    for r in rs: r['level']= 31-r['pos'] if flip else r['pos']
json.dump(recs,open(out,'w'))
print('total',len(recs),'subjects',len(by))
