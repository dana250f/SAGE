"""Results table for the v4 study.  python analyze4.py [--backbone convnext_nano]

For every method: subject-level balanced accuracy (the main number), mean +- SD over the 5 test folds,
averaged over seeds, and also the seed ENSEMBLE (probabilities of the seeds averaged per slice), plus
CAM-in-Stage and the reliance gap. Paired bootstrap over subjects compares SAGE with every other method.
Writes results_v4/summary_v4.json."""
import argparse, glob, json, os, re
import numpy as np
from sklearn.metrics import balanced_accuracy_score as BA
from paths import HERE

ap = argparse.ArgumentParser(); ap.add_argument('--backbone', default='convnext_nano'); a = ap.parse_args()
OUT = os.path.join(HERE, 'results_v4'); bb = a.backbone
NAMES = {'base': 'Base', 'fixedmtl': 'Fixed-MTL', 'stage': 'SAGE', 'shuffle': 'Shuffled'}


def subj(P, y, g):
    subs = sorted(set(g)); return subs, np.array([y[g == s][0] for s in subs]), np.array([P[g == s].mean(0).argmax() for s in subs])


summary, pooled = {}, {}
print(f'backbone: {bb}\n')
print(f"{'method':10s} {'seeds':>5s} {'Subj BAcc':>15s} {'Ensemble':>9s} {'Slice BAcc':>11s} {'CAM-in-Stage':>13s} {'Reliance gap':>13s} {'BAcc, regions blurred':>22s}")
for e, nm in NAMES.items():
    J = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(OUT, f'{e}_{bb}_subject_f*_s*.json')))]
    if not J: continue
    seeds = sorted({j['args']['seed'] for j in J})
    folds = sorted({j['args']['fold'] for j in J})
    per_fold = [np.mean([j['subject']['bacc'] for j in J if j['args']['fold'] == f]) for f in folds]
    # seed ensemble per fold, pooled over all subjects
    ys, ps, gs = [], [], []
    for f in folds:
        Z = [np.load(p) for p in glob.glob(os.path.join(OUT, f'{e}_{bb}_subject_f{f}_s*_preds.npz'))]
        P = np.mean([z['P'] for z in Z], 0); subs, sy, sp = subj(P, Z[0]['y'], Z[0]['g'])
        ys += list(sy); ps += list(sp); gs += subs
    ens = BA(ys, ps); pooled[e] = dict(zip(gs, zip(ys, ps)))
    r = dict(subject_bacc=float(np.mean(per_fold)), subject_bacc_sd=float(np.std(per_fold, ddof=1)) if len(per_fold) > 1 else 0.,
             ensemble_subject_bacc=float(ens), slice_bacc=float(np.mean([j['slice']['bacc'] for j in J])),
             cam_in_stage=float(np.mean([j['cam_in_stage'] for j in J])), reliance_gap=float(np.mean([j['reliance']['gap'] for j in J])),
             bacc_regions_deleted=float(np.mean([j['reliance']['bacc_union_deleted'] for j in J])),
             n_runs=len(J), seeds=seeds, folds=folds)
    summary[nm] = r
    print(f"{nm:10s} {len(seeds):5d} {100*r['subject_bacc']:8.1f} +- {100*r['subject_bacc_sd']:4.1f} {100*ens:9.1f} {100*r['slice_bacc']:11.1f} "
          f"{100*r['cam_in_stage']:12.1f}% {r['reliance_gap']:+13.3f} {100*r['bacc_regions_deleted']:21.1f}")

if 'stage' in pooled:
    print('\nSAGE minus other method, ensemble subject BAcc, paired bootstrap over subjects (95% CI):')
    rng = np.random.default_rng(0)
    for e in [k for k in pooled if k != 'stage']:
        ks = sorted(set(pooled['stage']) & set(pooled[e]))
        y = np.array([pooled['stage'][k][0] for k in ks]); s = np.array([pooled['stage'][k][1] for k in ks]); o = np.array([pooled[e][k][1] for k in ks])
        d = [BA(y[i], s[i]) - BA(y[i], o[i]) for i in (rng.integers(0, len(ks), len(ks)) for _ in range(2000))]
        lo, hi = np.percentile(d, [2.5, 97.5]); diff = BA(y, s) - BA(y, o)
        summary['SAGE_vs_' + NAMES[e]] = dict(diff=float(diff), ci=[float(lo), float(hi)])
        print(f"  vs {NAMES[e]:10s}: {100*diff:+5.1f} points  [{100*lo:+.1f}, {100*hi:+.1f}]" + ('  <- significant' if lo > 0 or hi < 0 else ''))
leak = {}
for e in ['base', 'stage']:
    J = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(OUT, f'{e}_{bb}_image_f*_s0.json')))]
    if J: leak[NAMES[e]] = dict(slice_bacc=float(np.mean([j['slice']['bacc'] for j in J])), n_folds=len(J))
if leak:
    print('\nLEAKY image-level split (side experiment; same subjects in train and test):')
    for nm, r in leak.items():
        ls = summary.get(nm, {}).get('slice_bacc')
        print(f"  {nm:6s}: slice BAcc {100*r['slice_bacc']:.1f}% (leaky)" + (f"  vs {100*ls:.1f}% leakage-free" if ls else '') + f"  [{r['n_folds']} folds]")
    summary['leaky_image_split'] = leak
json.dump(summary, open(os.path.join(OUT, 'summary_v4.json'), 'w'), indent=1)
print('\nReliance gap = how much more the true-class probability drops when the stage regions are blurred than when a')
print('mirrored control region of the same size is blurred. Positive = the decision really uses the stage regions.')
print('Saved results_v4/summary_v4.json  <- send this file back.')
