"""Placeholder entrypoint: the builder replaces this with the exact solver."""

import glob
import os

for path in sorted(glob.glob("/input/*.in")):
    name = os.path.splitext(os.path.basename(path))[0]
    with open(path) as f:
        data = f.read().strip().split()
    t = int(data[0]) if data else 0
    with open(f"/output/{name}.out", "w") as f:
        f.write("\n".join(["0"] * t) + ("\n" if t else ""))
