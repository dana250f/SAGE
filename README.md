# SAGE: Stage-Aware Grad-CAM Guidance for Alzheimer's MRI classification

SAGE puts Grad-CAM inside the training loss: for each disease stage (Non-Demented, Very Mild, Mild+), the model is
pushed to base its decision on the brain regions that the atlas links to that stage (Neuromorphometrics regions
registered onto the dataset's population template). It is compared with three controls that share the same backbone,
input, epochs, early stopping and folds:

| Method | Guidance |
|---|---|
| Base | none |
| Fixed-MTL | medial temporal lobe for every class |
| **SAGE** | stage-specific regions |
| Shuffled | wrong stage's regions (control) |

Evaluation is **leakage-free, subject-level 5-fold** cross-validation (no subject appears in both train and test).

## Results (`results_v4/summary_v4.json`, ConvNeXt-Nano, 5 folds, seed 0)

| Method | Subject BAcc (mean ± sd) | Slice BAcc | CAM-in-Stage | Reliance gap |
|---|---|---|---|---|
| Base | 0.549 ± 0.050 | 0.530 | 0.072 | 0.010 |
| Fixed-MTL | 0.554 ± 0.072 | 0.513 | 0.154 | 0.081 |
| SAGE | 0.475 ± 0.097 | 0.464 | 0.324 | 0.539 |
| Shuffled | 0.576 ± 0.060 | 0.523 | 0.142 | -0.177 |

SAGE strongly increases anatomical grounding (CAM-in-Stage, reliance gap) but does not improve accuracy.

## Data
Kaggle "Alzheimer's Dataset (4 class of Images)" by tourist55
(mirror: https://github.com/Jahnabi19/AD-Dataset). Put the four class folders (or their zips) in `data/kaggle4/`
(or set the `SAGE_DATA` environment variable). The images are **not** included in this repository.
`kaggle_index.json` (slice -> subject/level) and `regions.npz` (stage masks) are included.

## Setup
```
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu132   # or see pytorch.org
pip install -r requirements.txt
python check_gpu.py          # should print: GPU OK: <your GPU>
python prepare_data.py       # unpack / check the dataset
```

## Reproduce the table
```
python run_v4.py check                                  # 1-2 min smoke test (numbers meaningless)
python run_v4.py all                                    # Optuna tuning (8 SAGE + 6 Base trials) + SAGE and Base, 5 folds
python run_v4.py main --methods fixedmtl shuffle        # Fixed-MTL and Shuffled with SAGE's tuned hyperparameters
python analyze4.py                                      # rebuilds results_v4/summary_v4.json
```
Runs that already have a result file are skipped, so a stopped run continues where it left off.
Chosen hyperparameters (selected by Optuna on validation subjects only; test folds unused; `run_v4.py` saves them as
`results_v4/chosen_hparams.json`):

| | lr | batch | warmup epoch | guidance weight |
|---|---|---|---|---|
| Base | 7.40e-5 | 16 | - | - |
| SAGE / Fixed-MTL / Shuffled | 1.90e-4 | 16 | 4 | 0.320 |

## Figures
- `fig_regions.py`: stage masks on the template (Fig. 1). Needs `template.npy`, produced by `build_masks.py`.
- `gradcam_v4.py`: Grad-CAM comparison figure, from fold-0 models retrained with `--save_model` (see the script header). Illustrative only.

## Rebuilding the masks (optional)
```
python build_kaggle_index.py
python build_masks.py 1.0
python make_regions.py
```

## Files
| File | Purpose |
|---|---|
| `sage4.py` | model, losses, training and evaluation of one method/fold |
| `run_v4.py` | tuning (Optuna) and the full 5-fold study |
| `analyze4.py` | summary table and confidence intervals |
| `paths.py` | shared paths |
| `results_v4/summary_v4.json` | final summary of the four methods |
