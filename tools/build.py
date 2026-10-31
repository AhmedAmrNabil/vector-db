import sys, os, time, resource
sys.path.insert(0, os.path.join(sys.argv[1], 'src'))
from vec_db import VecDB
t = time.time()
db = VecDB(sys.argv[2], index_file_path=sys.argv[3], new_db=True)
sz = sum(os.path.getsize(os.path.join(sys.argv[3], f)) for f in os.listdir(sys.argv[3]))
print(f'BUILD {sys.argv[3]} env={ {k:v for k,v in os.environ.items() if k.startswith("VECDB")} } time={time.time()-t:.1f}s peakRSS={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024:.0f}MB size={sz/1e6:.1f}MB', flush=True)
