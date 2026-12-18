import hashlib
from pathlib import Path
import numpy as np
digest = hashlib.sha256()
n = 0
for size in ("2g", "5g", "10g", "20g", "50g", "80g", "100g"):
    for q in range(1, 23):
        paths = [Path("data/tpch",size,f"{kind}_{q}.npy") for kind in ("adj_mat", "task_duration")]
        for p in paths:
            digest.update(p.as_posix().encode() + b"\0" + hashlib.sha256(p.read_bytes()).digest())
        adj = np.load(paths[0], allow_pickle=False)
        duration = np.load(paths[1], allow_pickle=True).item()
        assert adj.ndim == 2 and 0 < len(adj) == adj.shape[1] == len(duration)
        n += 1
print(n, "readable templates (308 files), square adjacency matrices and matching stage counts.")
print("Aggregate SHA-256:", digest.hexdigest())
