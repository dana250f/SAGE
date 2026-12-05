"""Unpack the Kaggle "Alzheimer's Dataset (4 class of Images)" zips in data/kaggle4/ and check the image counts.

  python prepare_data.py
"""
import os, sys, zipfile
from paths import DATA

EXPECTED = {'NonDemented': 3200, 'VeryMildDemented': 2240, 'MildDemented': 896, 'ModerateDemented': 64}

for cls in EXPECTED:
    z = os.path.join(DATA, cls + '.zip')
    if not os.path.exists(z):
        if os.path.isdir(os.path.join(DATA, cls)) and os.listdir(os.path.join(DATA, cls)):
            continue  # already unpacked by hand
        sys.exit(f'Missing {z}: download the Kaggle dataset and put the class folders or zips in {DATA}')
    with zipfile.ZipFile(z) as zf:
        members = [m for m in zf.namelist() if not m.startswith('__MACOSX') and not os.path.basename(m).startswith('._')]
        zf.extractall(DATA, members)

ok = True
for cls, n in EXPECTED.items():
    d = os.path.join(DATA, cls)
    got = len([f for f in os.listdir(d) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]) if os.path.isdir(d) else 0
    print(f'{cls:18s} {got:5d} images (expected {n})')
    ok &= got == n
print('Data ready.' if ok else 'Image counts do not match the expected dataset.')
sys.exit(0 if ok else 1)
