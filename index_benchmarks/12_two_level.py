from utils import *
from search import run

print("two-level routing: 256 top centres, B = max(16, 3 * knob)")
for kind in ("two256", "pq4"):
    rows = run(16384, "rair", "aniso32x4", kind, fine=True, adaptive=True)
    print(f"  {kind}: {score(rows)[0]:.2f}")
