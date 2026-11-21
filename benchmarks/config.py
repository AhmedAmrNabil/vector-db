import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

DB_PATH = os.path.join(ROOT, "OpenSubtitles_en_20M_emb_64.dat")
QUERY_PATH = os.path.join(ROOT, "test_5_500_emb_64.dat")

# cache/   big things that take long to compute (ground truth, centroids, assignments, codes)
# results/ one json per experiment run, so a script can be re-run without recomputing
# figures/ every plot
CACHE = os.path.join(HERE, "cache")
RESULTS = os.path.join(HERE, "results")
FIGURES = os.path.join(HERE, "figures")
for d in (CACHE, RESULTS, FIGURES):
    os.makedirs(d, exist_ok=True)

DIM = 64
ROW_BYTES = DIM * 4
N = os.path.getsize(DB_PATH) // ROW_BYTES if os.path.exists(DB_PATH) else 20_000_000

# cost = bytes read + C * bytes compared / 256
C = 100
UNIT = 1 + C / 256  # reading and comparing one byte
RERANK = 4 + ROW_BYTES + C  # row id + full vector + one exact comparison

TARGETS = (0.75, 0.80, 0.85, 0.90, 0.95, 0.98, 0.99)
BRUTE_FORCE_COST = N * ROW_BYTES * UNIT  # what a missed target is charged
