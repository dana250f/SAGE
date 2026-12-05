"""Grad-CAM figure (Base / Fixed-MTL / SAGE / Shuffled) on held-out fold-0 test subjects.

Needs fold-0 models saved with --save_model, e.g.:
  python sage4.py --exp base     --fold 0 --out results_v4_cam --save_model --lr 7.39732e-05 --bs 16
  python sage4.py --exp fixedmtl --fold 0 --out results_v4_cam --save_model --lr 0.000190392 --bs 16 --warmup 4 --gw 0.3197
  (same for --exp stage and --exp shuffle)
Then:  python gradcam_v4.py figs/gradcam_v4.png
One subject per class = highest true-class probability averaged over all four models (same rule for every method);
slice = level 8-24 with the largest stage-mask area.
"""
import sys, os, numpy as np, torch, torch.nn.functional as F
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedGroupKFold
from sage4 import Net, load_data, class_masks, STAGE_REGIONS, norm, DATA
from paths import HERE

D = os.path.join(HERE, 'results_v4_cam'); OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, 'figs', 'gradcam_v4.png')
X, y, g, lv, reg = load_data(DATA, 1)
tr, te = list(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(X, y, g))[0]
STAGE = class_masks(reg, STAGE_REGIONS)
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
M = {}
for k, lab in [('base', 'Base'), ('fixedmtl', 'Fixed-MTL'), ('stage', 'SAGE'), ('shuffle', 'Shuffled')]:
    m = Net('convnext_nano', pretrained=False); m.load_state_dict(torch.load(os.path.join(D, f'{k}_convnext_nano_subject_f0_s0.pt'), map_location='cpu'))
    M[lab] = m.to(dev).eval()


def run(idx, lab):
    out_p, out_c = [], []
    with torch.no_grad():
        for b in range(0, len(idx), 64):
            bi = idx[b:b + 64]; x = torch.from_numpy(X[bi]).to(dev).float() / 255.
            lg, A = M[lab](norm(x)); yb = torch.from_numpy(y[bi]).to(dev)
            out_p.append(F.softmax(lg, 1).gather(1, yb[:, None])[:, 0].cpu())
            out_c.append(F.interpolate(M[lab].gradcam(A, yb)[:, None], X.shape[-2:], mode='bilinear', align_corners=False)[:, 0].cpu())
    return torch.cat(out_p).numpy(), torch.cat(out_c).numpy()


R = {lab: run(te, lab) for lab in M}
picks = []
for c in range(3):
    subs = sorted(set(g[te][y[te] == c]))
    score = [np.mean([R[l][0][g[te] == s].mean() for l in M]) for s in subs]
    s = subs[int(np.argmax(score))]
    rows = np.where(g[te] == s)[0]
    lvls = lv[te][rows]; ok = rows[(lvls >= 8) & (lvls <= 24)]
    picks.append(ok[np.argmax([STAGE[c, lv[te][r]].sum() for r in ok])])

names = ['Non-Demented', 'Very Mild', 'Mild+']
fig, ax = plt.subplots(3, 5, figsize=(3.5, 2.35))
for r, k in enumerate(picks):
    i = te[k]; img = X[i, 1] / 255.; mask = STAGE[y[i], lv[i]]
    ax[r, 0].imshow(img, cmap='gray'); ax[r, 0].contour(mask, levels=[0.5], colors='lime', linewidths=0.5)
    ax[r, 0].set_ylabel(names[y[i]], fontsize=6)
    for c_, lab in enumerate(M):
        cam = R[lab][1][k]; cam = cam / (cam.max() + 1e-8); p = R[lab][0][k]
        a = ax[r, c_ + 1]; a.imshow(img, cmap='gray'); a.imshow(np.ma.masked_where(cam < 0.15, cam), cmap='jet', alpha=0.5, vmin=0, vmax=1)
        a.contour(mask, levels=[0.5], colors='white', linewidths=0.4)
        a.text(3, 14, f'p={p:.2f}', color='white', fontsize=4.5)
    print(names[y[i]], 'subject', g[i], 'level', lv[i], {l: round(float(R[l][0][k]), 3) for l in M})
for c_, t in enumerate(['MRI + mask'] + list(M)): ax[0, c_].set_title(t, fontsize=6, pad=2)
for a in ax.ravel(): a.set_xticks([]); a.set_yticks([])
plt.tight_layout(pad=0.1, h_pad=0.15, w_pad=0.1)
os.makedirs(os.path.dirname(OUT) or '.', exist_ok=True); plt.savefig(OUT, dpi=300); print('saved', OUT)
