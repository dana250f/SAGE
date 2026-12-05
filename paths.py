"""Shared paths. Everything is relative to this folder, so the project runs from wherever it is unpacked.
The dataset location can be overridden with the SAGE_DATA environment variable."""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get('SAGE_DATA', os.path.join(HERE, 'data', 'kaggle4'))
INDEX = os.path.join(HERE, 'kaggle_index.json')
REGIONS = os.path.join(HERE, 'regions.npz')
TEMPLATE = os.path.join(HERE, 'template.npy')
ATLAS_LABELS = os.path.join(HERE, 'atlas_labels.npy')
WEIGHTS = os.path.join(HERE, 'weights', 'resnet18_a1.pth')
RESULTS = os.path.join(HERE, 'results')
FIGS = os.path.join(HERE, 'figs')            # figures and LaTeX tables written by the analysis scripts


def need(path, hint):
    """Stop with a clear message if a required file is missing."""
    if not os.path.exists(path):
        raise SystemExit(f'Missing: {path}\n  -> {hint}')
    return path
