"""
config.py — every path and setting in one place.

Folder layout this project expects (created by 00_download_bird.sh):

    data/bird/                 <- raw BIRD download (dev first, train later)
    outputs/figures/           <- every plot the scripts make
    outputs/data/              <- intermediate tables (labels, candidates, splits)
"""
from pathlib import Path

# Project root = the folder this file lives in
ROOT = Path(__file__).resolve().parent

# Where the raw BIRD data lives. The loader searches inside this folder
# for "<split>.json", so the exact sub-folder names from the zip don't matter.
DATA_DIR = ROOT / "data" / "bird"

# Where outputs go
OUT_DIR = ROOT / "outputs"
FIG_DIR = OUT_DIR / "figures"
TABLE_DIR = OUT_DIR / "data"

# Which BIRD split to use when a script is run without --split.
# Start with "dev" (small, 11 databases). Later:
#   train the ranker on "train", keep "dev" as the untouched test set.
DEFAULT_SPLIT = "dev"

# Number of database-grouped folds for cross-validation (used in 05_make_splits.py)
N_FOLDS = 5

# Random seed so every run prints the same examples
SEED = 42

for d in (FIG_DIR, TABLE_DIR):
    d.mkdir(parents=True, exist_ok=True)
