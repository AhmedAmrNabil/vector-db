import sys
import glob
import subprocess
import os

here = os.path.dirname(os.path.abspath(__file__))
for script in sorted(glob.glob(os.path.join(here, "[0-9][0-9]_*.py")))[
    1:
]:  # 00 is optional
    print(f"\n===== {os.path.basename(script)} =====", flush=True)
    if subprocess.call([sys.executable, script] + sys.argv[1:], cwd=here) != 0:
        sys.exit(f"{os.path.basename(script)} failed")
