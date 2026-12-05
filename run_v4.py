"""Run the v4 study step by step (works on Windows, Linux and macOS).

  python run_v4.py check     # 1-minute test that everything works (tiny run, numbers are meaningless)
  python run_v4.py tune      # Bayesian hyperparameter search (Optuna): 10 trials Base + 25 trials SAGE,
                             # judged on VALIDATION subjects only (taken from the training part of each fold)
  python run_v4.py main      # Base, Fixed-MTL, SAGE, Shuffled x 5 folds x 3 seeds (leakage-free), then the table
  python run_v4.py all       # = tune + main in one go
  python run_v4.py leak      # optional side experiment: Base and SAGE on the LEAKY image split (run after tune)
  python analyze4.py         # results table (main + leak if present)

Runs that already have a results file are skipped, so you can stop (Ctrl+C) and start again at any time.
Options: --backbone convnext_nano|efficientnet_b0|resnet50|resnet18   --seeds 0 1 2
"""
import argparse, json, os, subprocess, sys, glob
import numpy as np
from paths import HERE

OUT = os.path.join(HERE, 'results_v4')
EXPS = ['base', 'fixedmtl', 'stage', 'shuffle']
TUNE = os.path.join(HERE, 'results_v4_tuning_fast3')
WFILE = os.path.join(OUT, 'chosen_hparams.json')


def run(args, name, out=OUT):
    if os.path.exists(os.path.join(out, name + '.json')):
        print('skip (done):', name); return
    cmd = [sys.executable, os.path.join(HERE, 'sage4.py')] + args + os.environ.get('SAGE_EXTRA', '').split()
    print('\n>>>', ' '.join(cmd), flush=True)
    r = subprocess.run(cmd)
    if r.returncode != 0: sys.exit(f'run failed: {name}')


def val_bacc(args, name):
    run(args + ['--out', TUNE], name, TUNE)
    return json.load(open(os.path.join(TUNE, name + '.json')))['val_bacc']


def tune_optuna(bb, n_base, n_sage, folds):
    """Bayesian hyperparameter search (Optuna TPE). Each trial trains on the training subjects of a few folds and is
    scored ONLY on validation subjects taken from those training subjects; the test subjects are never used.
    Base: learning rate, batch size. SAGE: learning rate, batch size, guidance start epoch, guidance weight.
    Fixed-MTL and Shuffled use SAGE's values (same budget for every guided method). Safe to stop and restart."""
    import optuna
    db = 'sqlite:///' + os.path.join(TUNE, 'optuna.db').replace(os.sep, '/')
    def objective(exp):
        def f(trial):
            lr = trial.suggest_float('lr', 2e-5, 2e-4, log=True); bs = trial.suggest_categorical('bs', [16, 24])
            extra, tag = [], f'_t{trial.number}'
            if exp == 'stage':
                wu = trial.suggest_int('warmup', 1, 5); gw = trial.suggest_float('gw', 0.25, 2.0, log=True)
                extra = ['--warmup', str(wu), '--gw', f'{gw:.4f}']
            scores = []
            for i, fo in enumerate(folds):
                scores.append(val_bacc(['--exp', exp, '--fold', str(fo), '--seed', '0', '--lr', f'{lr:.6g}', '--bs', str(bs), '--tag', tag,
                                        '--backbone', bb, '--epochs', '25', '--patience', '6'] + extra, f'{exp}{tag}_{bb}_subject_f{fo}_s0'))
                trial.report(float(np.mean(scores)), i)
                if trial.should_prune(): raise optuna.TrialPruned()
            return float(np.mean(scores))
        return f
    best = {}
    for exp, n in [('stage', n_sage), ('base', n_base)]:   # our method first
        st = optuna.create_study(study_name=f'{exp}_{bb}', storage=db, load_if_exists=True, direction='maximize',
                                 sampler=optuna.samplers.TPESampler(seed=0), pruner=optuna.pruners.MedianPruner(n_startup_trials=5))
        left = n - len([t for t in st.trials if t.state.is_finished()])
        if left > 0: st.optimize(objective(exp), n_trials=left)
        best[exp] = dict(st.best_params, val_bacc=st.best_value)
        print(f'\n{exp}: best validation BAcc {st.best_value:.3f} with {st.best_params}\n')
    json.dump(dict(base=best['base'], guided=best['stage'], backbone=bb), open(WFILE, 'w'), indent=1)
    print('Saved', WFILE, '(chosen on validation subjects only; test folds not used)')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('step', choices=['check', 'tune', 'main', 'leak', 'all'])
    ap.add_argument('--trials_base', type=int, default=6); ap.add_argument('--trials_sage', type=int, default=8)
    ap.add_argument('--tune_folds', type=int, nargs='+', default=[0])
    ap.add_argument('--methods', nargs='+', default=['stage', 'base'], choices=EXPS,
                    help='methods for main, in this order (default: SAGE then Base; add fixedmtl shuffle later)')
    ap.add_argument('--backbone', default='convnext_nano'); ap.add_argument('--seeds', type=int, nargs='+', default=[0])
    a = ap.parse_args(); os.makedirs(OUT, exist_ok=True); os.makedirs(TUNE, exist_ok=True); bb = a.backbone
    if a.step == 'leak':   # side experiment: LEAKY image-level split, Base and SAGE, same hyperparameters, seed 0
        if not os.path.exists(WFILE): sys.exit('Run "python run_v4.py tune" first.')
        ch = json.load(open(WFILE))
        for f in range(5):
            for e in ['base', 'stage']:
                h = ch['base'] if e == 'base' else ch['guided']
                hp = ['--lr', f"{h['lr']:.6g}", '--bs', str(h['bs'])] + ([] if e == 'base' else ['--warmup', str(h['warmup']), '--gw', f"{h['gw']:.4f}"])
                run(['--exp', e, '--split', 'image', '--fold', str(f), '--seed', '0', '--backbone', bb, '--out', OUT] + hp, f'{e}_{bb}_image_f{f}_s0')
        print('\nLEAK RUNS DONE. Now run: python analyze4.py')
    if a.step == 'check':
        test = os.path.join(HERE, 'results_check')
        for e in ['base', 'stage']:
            subprocess.run([sys.executable, os.path.join(HERE, 'sage4.py'), '--exp', e, '--fold', '0', '--epochs', '2', '--warmup', '0',
                            '--max_steps', '3', '--patience', '99', '--backbone', bb, '--out', test], check=True)
        print('\nCHECK OK: everything runs. (These numbers mean nothing; they are from a 2-epoch test.)')
    if a.step in ('tune', 'all'):
        tune_optuna(bb, a.trials_base, a.trials_sage, a.tune_folds)
    if a.step in ('main', 'all'):
        if not os.path.exists(WFILE): sys.exit('Run "python run_v4.py tune" first (it chooses the hyperparameters).')
        ch = json.load(open(WFILE)); print('Using', ch)
        for e in a.methods:            # one method at a time: SAGE's results are saved first
            for s in a.seeds:
                for f in range(5):
                    h = ch['base'] if e == 'base' else ch['guided']
                    hp = ['--lr', f"{h['lr']:.6g}", '--bs', str(h['bs'])] + ([] if e == 'base' else ['--warmup', str(h['warmup']), '--gw', f"{h['gw']:.4f}"])
                    run(['--exp', e, '--fold', str(f), '--seed', str(s), '--backbone', bb, '--out', OUT] + hp,
                        f'{e}_{bb}_subject_f{f}_s{s}')
        print('\nALL DONE.')
        subprocess.run([sys.executable, os.path.join(HERE, 'analyze4.py'), '--backbone', bb])


if __name__ == '__main__':
    main()
