# DLC Assignment 1: Leakage-free IDS on CIC-IDS2017

The main deliverable is `Assignment1_CICIDS2017.ipynb`. It contains Parts A–D and is saved with all outputs.

## Layout
```
Assignment1_CICIDS2017.ipynb   executed notebook
src/assignment1.py             notebook source (percent format, # %% cells)
src/build_notebook.py          converts the source into the .ipynb
results/                       CSV exports (feature decisions, per-run metrics, test table)
data/MachineLearningCVE/       8 CIC-IDS2017 CSVs (not committed; see below)
```

## Reproduce
```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
# put the 8 MachineLearningCVE CSVs into data/MachineLearningCVE/ (the notebook prints their SHA-256)
.venv/bin/python src/build_notebook.py src/assignment1.py Assignment1_CICIDS2017.ipynb
.venv/bin/jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 Assignment1_CICIDS2017.ipynb
```
Run time on an Apple M4 Pro (CPU only, 8 threads): see the timing columns in the notebook.

## Data
CIC-IDS2017 (Sharafaldin et al., ICISSP 2018), https://www.unb.ca/cic/datasets/ids-2017.html.
The CSVs were downloaded from the unmodified Hugging Face mirror `c01dsnap/CIC-IDS2017`. The row count (2,830,743) matches the official release.
