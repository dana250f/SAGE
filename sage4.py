"""SAGE v4: stronger training + reliance losses, for a CUDA GPU (also runs on CPU, slowly).

What is new compared with sage.py (the paper version):
  * Stronger, modern backbone (default ConvNeXt-Nano, ImageNet-12k pretrained), full 208x176 resolution.
  * 2.5D input: the slice and its two neighbours (same subject) as the 3 input channels.
  * Longer training (40 epochs, 16 slices per subject per epoch), label smoothing, flip test-time augmentation.
  * Several seeds per fold (--seed); analyze4.py averages the seeds (ensemble) per fold.
  * Reliance losses that tie the DECISION to the target regions, not only the Grad-CAM map:
      - RRR (input-gradient) loss: share of the input-gradient energy that falls OUTSIDE the target region.
      - Deletion loss: blurring the target region must lower the true-class probability more than blurring
        a control region of the same size and shape (the target mask mirrored front-to-back).
        Both images carry the same mask shape, so the mask itself cannot reveal the class.
  * Every run measures reliance on held-out subjects: the drop of the true-class probability when the
    stage-appropriate regions are blurred, minus the drop for the mirrored control ("reliance gap").

Methods (--exp): base (no guidance), fixedmtl (hippocampus for every class), stage (SAGE), shuffle (wrong stage masks).
Split: subject-level 5-fold, the same folds as the paper (StratifiedGroupKFold, random_state=0).

  python sage4.py --exp stage --fold 0 --seed 0
"""
import argparse, json, os, time, math, random
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, timm
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.metrics import balanced_accuracy_score, f1_score, confusion_matrix, accuracy_score
from paths import DATA, INDEX, REGIONS, WEIGHTS, HERE, need

CLS3 = {'NonDemented': 0, 'VeryMildDemented': 1, 'MildDemented': 2, 'ModerateDemented': 2}
STAGE_REGIONS = {0: ['MTL', 'VENT'], 1: ['MTL', 'PCC'], 2: ['MTL', 'PCC', 'VENT', 'TPC']}
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
BACKBONES = {  # name -> timm model id (downloaded automatically from the timm/HuggingFace hub on first use)
    'convnext_nano': 'convnext_nano.in12k_ft_in1k',
    'efficientnet_b0': 'efficientnet_b0.ra_in1k',
    'resnet50': 'resnet50.a1_in1k',
    'resnet18': 'resnet18.a1_in1k',      # the paper's backbone (uses weights/resnet18_a1.pth if present)
}


def region_sets(exp):
    if exp == 'fixedmtl': return {c: ['MTL'] for c in range(3)}
    if exp == 'stage':    return STAGE_REGIONS
    if exp == 'shuffle':  return {0: STAGE_REGIONS[2], 1: STAGE_REGIONS[0], 2: STAGE_REGIONS[1]}
    return None   # base


def class_masks(reg, sets):
    out = np.zeros((3, 32, 208, 176), np.float32)
    for c, names in sets.items():
        m = np.zeros((32, 208, 176), bool)
        for n in names: m |= reg[n].astype(bool)
        out[c] = m
    return out


def mirror(vol, brain):
    """control mask: same shape mirrored front-to-back (image rows), kept inside the brain."""
    return np.flip(vol, axis=-2).copy() * brain


def load_data(root, ctx):
    need(INDEX, 'kaggle_index.json is missing (it ships with the code)')
    need(REGIONS, 'regions.npz is missing (it ships with the code)')
    need(os.path.join(root, 'NonDemented'), 'run: python prepare_data.py')
    R = json.load(open(INDEX))
    X = np.stack([np.asarray(Image.open(os.path.join(root, r['file'])).convert('L')) for r in R])
    y = np.array([CLS3[r['cls']] for r in R]); g = np.array([r['subject'] for r in R]); lv = np.array([r['level'] for r in R])
    if ctx > 0:   # 2.5D: (level-ctx, level, level+ctx) of the same subject, clamped at the volume edge
        pos = {(s, l): i for i, (s, l) in enumerate(zip(g, lv))}
        lo = np.array([pos.get((s, max(l - ctx, 0)), i) for i, (s, l) in enumerate(zip(g, lv))])
        hi = np.array([pos.get((s, min(l + ctx, 31)), i) for i, (s, l) in enumerate(zip(g, lv))])
        X = np.stack([X[lo], X, X[hi]], 1)
    else:
        X = np.repeat(X[:, None], 3, 1)
    return X, y, g, lv, dict(np.load(REGIONS))


class Net(nn.Module):
    def __init__(self, backbone, pretrained=True, drop=0.5):
        super().__init__()
        mid = BACKBONES[backbone]
        local = backbone == 'resnet18' and os.path.exists(WEIGHTS)
        # output stride 16 (dilated) only for ResNets: dilated depthwise convolutions (ConvNeXt/EfficientNet) are very slow on GPU
        kw = dict(num_classes=0, global_pool='', **({'output_stride': 16} if backbone.startswith('resnet') else {}))
        if backbone != 'resnet18': kw['drop_path_rate'] = 0.2
        self.f = timm.create_model(mid, pretrained=pretrained and not local, **kw)
        if pretrained and local:
            r = self.f.load_state_dict(torch.load(WEIGHTS, map_location='cpu'), strict=False)
            if r.missing_keys: raise RuntimeError(f'weights do not match: {r.missing_keys[:5]}')
        if backbone == 'resnet18':   # same freezing as the paper
            for m in [self.f.conv1, self.f.bn1, self.f.layer1]:
                for p in m.parameters(): p.requires_grad = False
        self.drop = nn.Dropout(drop); self.fc = nn.Linear(self.f.num_features, 3)

    amp = False   # set to True on a GPU: bf16 mixed precision for the backbone (outputs stay float32)

    def forward(self, x):
        with torch.autocast(device_type=x.device.type, dtype=torch.bfloat16, enabled=self.amp):
            A = self.f(x.contiguous(memory_format=torch.channels_last) if x.is_cuda else x)
        A = A.float()
        return self.fc(self.drop(A.mean((2, 3)))), A

    def gradcam(self, A, cls):
        """Grad-CAM of a GAP+linear head = class-weighted feature sum (exact, differentiable)."""
        w = self.fc.weight[cls] / (A.shape[2] * A.shape[3])
        return F.relu((w[:, :, None, None] * A).sum(1))


def augment(x, m, gen):
    """x: B,3,H,W in [0,1]; m: B,K,H,W masks (moved with the same transform) or None."""
    B, dev = x.shape[0], x.device
    r = lambda *s: torch.rand(*s, generator=gen, device='cpu').to(dev)
    ang = (r(B) * 2 - 1) * math.radians(8); sc = 1 + (r(B) * 2 - 1) * 0.05
    tx = (r(B) * 2 - 1) * 0.05; ty = (r(B) * 2 - 1) * 0.05
    flip = (r(B) < 0.5).float() * 2 - 1
    cos, sin = torch.cos(ang) / sc, torch.sin(ang) / sc
    theta = torch.stack([torch.stack([cos * flip, -sin, tx], 1), torch.stack([sin * flip, cos, ty], 1)], 1)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, align_corners=False)
    if m is not None: m = F.grid_sample(m, grid, align_corners=False)
    gm = torch.exp((r(B, 1, 1, 1) * 2 - 1) * 0.2); c = 1 + (r(B, 1, 1, 1) * 2 - 1) * 0.15
    return (x.clamp(0, 1) ** gm) * c, m


def getx(X, bi, dev):
    """batch of images as float [0,1] on the device; X is a numpy array or a uint8 tensor already on the GPU."""
    if torch.is_tensor(X): return X[torch.as_tensor(bi, device=X.device)].float() / 255.
    return torch.from_numpy(X[bi]).to(dev).float() / 255.


def norm(x): return (x - MEAN.to(x.device)) / STD.to(x.device)
def blur(x): return F.avg_pool2d(x, 15, 1, 7, count_include_pad=False)
def delete(x, m): return x * (1 - m) + blur(x) * m          # x in [0,1], m: B,1,H,W


def gather_masks(vol, lab, lvl):
    """vol: (3,32,H,W) numpy; returns B,1,H,W float tensor for labels lab and levels lvl."""
    return torch.from_numpy(vol[lab, lvl]).unsqueeze(1)


def val_score(model, X, y, va, cw, dev):
    model.eval(); P = []; L = 0.
    with torch.no_grad():
        for b in range(0, len(va), 64):
            bi = va[b:b + 64]; x = getx(X, bi, dev)
            lg = model(norm(x))[0]; P.append(lg.argmax(1).cpu())
            L += F.cross_entropy(lg, torch.from_numpy(y[bi]).to(dev), weight=cw, reduction='sum').item()
    model.train()
    return balanced_accuracy_score(y[va], torch.cat(P).numpy()), L / len(va)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--exp', default='stage', choices=['base', 'fixedmtl', 'stage', 'shuffle'])
    ap.add_argument('--split', default='subject', choices=['subject', 'image'], help='image = leaky split (side experiment only)')
    ap.add_argument('--fold', type=int, default=0); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--backbone', default='convnext_nano', choices=list(BACKBONES))
    ap.add_argument('--ctx', type=int, default=1, help='2.5D neighbour offset (0 = single slice)')
    ap.add_argument('--epochs', type=int, default=40); ap.add_argument('--per_subject', type=int, default=16)
    ap.add_argument('--bs', type=int, default=16); ap.add_argument('--lr', type=float, default=2e-4)
    ap.add_argument('--lam', type=float, default=1.0, help='Grad-CAM guidance weight (paper loss)')
    ap.add_argument('--rrr', type=float, default=0.0, help='input-gradient reliance weight (0 = off; needs a double backward pass, ~10x slower)')
    ap.add_argument('--dele', type=float, default=1.0, help='deletion reliance weight (0 = off)')
    ap.add_argument('--margin', type=float, default=0.3)
    ap.add_argument('--gw', type=float, default=1.0, help='overall guidance weight: multiplies --lam, --rrr and --dele')
    ap.add_argument('--wd', type=float, default=0.1, help='weight decay')
    ap.add_argument('--warmup', type=int, default=3, help='epoch at which the guidance losses start (choose it with tune_warmup in run_v4.py)')
    ap.add_argument('--patience', type=int, default=8, help='stop after this many epochs without a better validation score')
    ap.add_argument('--root', default=DATA); ap.add_argument('--out', default=os.path.join(HERE, 'results_v4'))
    ap.add_argument('--tag', default=''); ap.add_argument('--save_model', action='store_true')
    ap.add_argument('--amp', type=int, default=1, help='1 = bf16 mixed precision on the GPU (faster), 0 = off')
    ap.add_argument('--no_pretrained', action='store_true', help='testing only')
    ap.add_argument('--max_steps', type=int, default=0, help='testing only: stop each epoch after this many steps')
    a = ap.parse_args()
    a.lam *= a.gw; a.rrr *= a.gw; a.dele *= a.gw
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(a.seed); np.random.seed(a.seed); random.seed(a.seed); gen = torch.Generator().manual_seed(a.seed)
    if dev.type == 'cpu': torch.set_num_threads(os.cpu_count() or 4)
    else: torch.backends.cudnn.benchmark = True
    os.makedirs(a.out, exist_ok=True)
    name = f"{a.exp}{a.tag}_{a.backbone}_{a.split}_f{a.fold}_s{a.seed}"
    print(f'{name}: device={dev}' + (f' ({torch.cuda.get_device_name(0)})' if dev.type == 'cuda' else ' (no GPU found: this will be slow)'), flush=True)

    tl0 = time.time(); X, y, g, lv, reg = load_data(a.root, a.ctx); print(f'  images loaded in {time.time() - tl0:.0f} s', flush=True)
    if a.split == 'subject':   # leakage-free (main results)
        cv = StratifiedGroupKFold(5, shuffle=True, random_state=0); tr, te = list(cv.split(X, y, g))[a.fold]
        assert not set(g[tr]) & set(g[te]), 'subject leakage'
        # validation set for early stopping: ~1/6 of the TRAINING subjects (the test fold is never looked at)
        vcv = StratifiedGroupKFold(6, shuffle=True, random_state=100 + a.seed)
        a_tr, a_va = next(vcv.split(tr, y[tr], g[tr])); tr, va = tr[a_tr], tr[a_va]
        assert not set(g[tr]) & set(g[va]) and not set(g[va]) & set(g[te])
    else:                      # LEAKY image-level split, only to show how much leakage inflates accuracy
        cv = StratifiedKFold(5, shuffle=True, random_state=0); tr, te = list(cv.split(X, y))[a.fold]
        a_tr, a_va = next(StratifiedKFold(6, shuffle=True, random_state=100 + a.seed).split(tr, y[tr])); tr, va = tr[a_tr], tr[a_va]
    brain = reg['BRAIN'].astype(np.float32)
    sets = region_sets(a.exp)
    guided = sets is not None
    if guided:
        TGT = class_masks(reg, sets); CTRL = mirror(TGT, brain)
    STAGE = class_masks(reg, STAGE_REGIONS); STAGE_CTRL = mirror(STAGE, brain)
    UNION = np.clip(sum(reg[k].astype(np.float32) for k in ['MTL', 'PCC', 'VENT', 'TPC']), 0, 1)

    print('  loading the pretrained backbone (the first run downloads it once, ~60 MB)...', flush=True); tb = time.time()
    model = Net(a.backbone, pretrained=not a.no_pretrained).to(dev)
    if dev.type == 'cuda':
        model = model.to(memory_format=torch.channels_last)
        model.amp = a.amp and torch.cuda.is_bf16_supported()
        X = torch.from_numpy(X).to(dev)      # all images on the GPU (~0.7 GB): no CPU copying per batch
    print(f'  backbone ready in {time.time() - tb:.0f} s (mixed precision: {model.amp})', flush=True)
    cw = torch.tensor(len(tr) / (3 * np.bincount(y[tr], minlength=3)), dtype=torch.float32, device=dev)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=a.wd)
    tr_subj = {}
    for i in tr: tr_subj.setdefault(g[i], []).append(i)
    steps_ep = math.ceil(len(tr_subj) * a.per_subject / a.bs)
    if a.max_steps: steps_ep = min(steps_ep, a.max_steps)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * steps_ep, pct_start=0.1)
    min_ep = a.warmup + 2 if guided else 1   # only keep checkpoints with the guidance fully on
    log = []; t0 = time.time(); best = (-1, 1e9, -1); best_state = None
    for ep in range(a.epochs):
        model.train()
        idx = np.concatenate([np.random.choice(v, min(a.per_subject, len(v)), replace=False) for v in tr_subj.values()])
        np.random.shuffle(idx)
        w = 0.0 if ep < a.warmup else min(1.0, (ep - a.warmup + 1) / 3)   # guidance off until --warmup, then ramps up over 3 epochs
        acc = dict(ce=0., cam=0., rrr=0., dele=0.); nb = 0; te0 = time.time()
        for b in range(steps_ep):
            bi = idx[b * a.bs:(b + 1) * a.bs]
            if len(bi) == 0: break
            yb = torch.from_numpy(y[bi]).to(dev)
            x = getx(X, bi, dev)
            m = None
            if guided:
                m = torch.cat([gather_masks(TGT, y[bi], lv[bi]), gather_masks(CTRL, y[bi], lv[bi])], 1).to(dev)
            x, m = augment(x, m, gen)
            xin = norm(x)
            use_rrr = guided and w > 0 and a.rrr > 0
            if use_rrr: xin.requires_grad_(True)
            logits, A = model(xin)
            loss = F.cross_entropy(logits, yb, weight=cw, label_smoothing=0.1); acc['ce'] += loss.detach()
            if guided and w > 0:
                mt, mc = m[:, :1], m[:, 1:]
                if a.lam > 0:   # paper loss: Grad-CAM energy outside the target region
                    cam = model.gradcam(A, yb)
                    md = F.adaptive_avg_pool2d(mt, cam.shape[-2:])[:, 0]
                    pen = 1 - (cam * md).flatten(1).sum(1) / (cam.flatten(1).sum(1) + 1e-6)
                    l = pen.mean(); loss = loss + w * a.lam * l; acc['cam'] += l.detach()
                if use_rrr:     # input-gradient energy outside the target region
                    lp = F.log_softmax(logits, 1).gather(1, yb[:, None]).sum()
                    gr = torch.autograd.grad(lp, xin, create_graph=True)[0].pow(2).sum(1)
                    l = ((gr * (1 - mt[:, 0])).flatten(1).sum(1) / (gr.flatten(1).sum(1) + 1e-12)).mean()
                    loss = loss + w * a.rrr * l; acc['rrr'] += l.detach()
                if a.dele > 0:  # deleting the target must hurt more than deleting the mirrored control
                    lo, lc = model(norm(torch.cat([delete(x, mt), delete(x, mc)])))[0].chunk(2)   # one forward for both
                    p_own = F.log_softmax(lo, 1).gather(1, yb[:, None])[:, 0]
                    p_ctl = F.log_softmax(lc, 1).gather(1, yb[:, None])[:, 0]
                    l = F.relu(a.margin + p_own - p_ctl).mean(); loss = loss + w * a.dele * l; acc['dele'] += l.detach()
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step(); nb += 1
            if nb % 25 == 0 or nb == steps_ep:   # progress inside the epoch
                el = time.time() - te0
                print(f'    epoch {ep + 1}/{a.epochs}  step {nb}/{steps_ep}  {el / nb:.2f} s/step  (epoch ends in ~{el / nb * (steps_ep - nb):.0f} s)', flush=True)
        log.append(dict(epoch=ep, w=w if guided else 0.0, t=round(time.time() - t0, 1), **{k: round(float(v) / max(nb, 1), 4) for k, v in acc.items()}))
        # ---- validation (training subjects held out from training) for early stopping ----
        vb, vl = val_score(model, X, y, va, cw, dev)
        log[-1].update(val_bacc=round(vb, 4), val_loss=round(vl, 4))
        if ep >= min_ep and (vb > best[0] or (vb == best[0] and vl < best[1])):
            best = (vb, vl, ep); best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        print(name, log[-1], flush=True)
        if ep >= min_ep and ep - best[2] >= a.patience:
            print(f'  early stop at epoch {ep}: best validation BAcc {best[0]:.3f} at epoch {best[2]}', flush=True); break
        if ep == 0:
            print(f'  ~{(time.time() - t0) * a.epochs / 60 * (1.6 if guided else 1):.0f} min for this run (estimate)', flush=True)

    if best_state is not None: model.load_state_dict(best_state)
    # ---------------- evaluation on held-out subjects ----------------
    model.eval()
    P, Pdel_u, Ptrue_own, Ptrue_ctl, cams = [], [], [], [], []
    with torch.no_grad():
        for b in range(0, len(te), 64):
            bi = te[b:b + 64]; yb = torch.from_numpy(y[bi]).to(dev)
            x = getx(X, bi, dev)
            l1, A = model(norm(x)); l2 = model(norm(torch.flip(x, [-1])))[0]
            p = (F.softmax(l1, 1) + F.softmax(l2, 1)) / 2; P.append(p.cpu())
            cam = model.gradcam(A, yb)
            ms = F.adaptive_avg_pool2d(gather_masks(STAGE, y[bi], lv[bi]).to(dev), cam.shape[-2:])[:, 0]
            cams.append(((cam * ms).flatten(1).sum(1) / (cam.flatten(1).sum(1) + 1e-6)).cpu())
            mu = torch.from_numpy(UNION[lv[bi]]).unsqueeze(1).to(dev)
            Pdel_u.append(F.softmax(model(norm(delete(x, mu)))[0], 1).cpu())
            ms_in = gather_masks(STAGE, y[bi], lv[bi]).to(dev); mc_in = gather_masks(STAGE_CTRL, y[bi], lv[bi]).to(dev)
            Ptrue_own.append(F.softmax(model(norm(delete(x, ms_in)))[0], 1).gather(1, yb[:, None])[:, 0].cpu())
            Ptrue_ctl.append(F.softmax(model(norm(delete(x, mc_in)))[0], 1).gather(1, yb[:, None])[:, 0].cpu())
    P = torch.cat(P).numpy(); Pdel_u = torch.cat(Pdel_u).numpy(); cams = torch.cat(cams).numpy()
    p_true = P[np.arange(len(te)), y[te]]
    own = torch.cat(Ptrue_own).numpy(); ctl = torch.cat(Ptrue_ctl).numpy()
    pred = P.argmax(1)
    subs = sorted(set(g[te])); sp = np.array([P[g[te] == s].mean(0) for s in subs]); sy = np.array([y[te][g[te] == s][0] for s in subs])
    res = dict(name=name, args=vars(a), device=str(dev), subject_overlap=len(set(g[tr]) & set(g[te])), n_test=len(te), n_test_subjects=len(subs),
               subject=dict(acc=accuracy_score(sy, sp.argmax(1)), bacc=balanced_accuracy_score(sy, sp.argmax(1)),
                            f1=f1_score(sy, sp.argmax(1), average='macro'), cm=confusion_matrix(sy, sp.argmax(1), labels=[0, 1, 2]).tolist()),
               slice=dict(acc=accuracy_score(y[te], pred), bacc=balanced_accuracy_score(y[te], pred), f1=f1_score(y[te], pred, average='macro'),
                          f1_per_class=f1_score(y[te], pred, average=None, labels=[0, 1, 2]).tolist()),
               cam_in_stage=float(cams.mean()),
               reliance=dict(bacc_union_deleted=balanced_accuracy_score(y[te], Pdel_u.argmax(1)),
                             drop_stage=float((p_true - own).mean()), drop_control=float((p_true - ctl).mean()),
                             gap=float((ctl - own).mean())),
               best_epoch=best[2], val_bacc=best[0], n_train_subjects=len(set(g[tr])), n_val_subjects=len(set(g[va])),
               log=log, train_time=time.time() - t0)
    json.dump(res, open(os.path.join(a.out, name + '.json'), 'w'), indent=1)
    np.savez_compressed(os.path.join(a.out, name + '_preds.npz'), te=te, P=P, y=y[te], g=g[te], lv=lv[te])
    if a.save_model: torch.save(model.state_dict(), os.path.join(a.out, name + '.pt'))
    print('RESULT', name, json.dumps(dict(subject_bacc=round(res['subject']['bacc'], 3), slice_bacc=round(res['slice']['bacc'], 3),
                                          cam_in_stage=round(res['cam_in_stage'], 3), reliance_gap=round(res['reliance']['gap'], 3))), flush=True)


if __name__ == '__main__':
    main()
