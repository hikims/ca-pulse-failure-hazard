"""Read <out>_snap.bin written by stochastic/spde/spde (key 'snap') and save chosen replicates as .npz.
File layout per replicate: int32 rep, nframes, ncell, im0; double dx_out, dx; then per frame
double t, double shift, float32 C[ncell].
usage: extract_kymo.py snap.bin out_prefix rep [rep ...]   ->  out_prefix_rep<r>.npz (t, shift, C, im0, dx_out, dx)"""
import sys
import numpy as np


def read_snapshots(path):
    reps = {}
    with open(path, "rb") as f:
        while True:
            head = np.fromfile(f, dtype=np.int32, count=4)
            if head.size < 4:
                break
            rep, nframes, ncell, im0 = (int(v) for v in head)
            dx_out, dx = np.fromfile(f, dtype=np.float64, count=2)
            frame = np.dtype([("t", "<f8"), ("shift", "<f8"), ("C", "<f4", (ncell,))])
            data = np.fromfile(f, dtype=frame, count=nframes)
            reps[rep] = dict(t=data["t"], shift=data["shift"], C=data["C"], im0=im0, dx_out=dx_out, dx=dx)
    return reps


if __name__ == "__main__":
    path, prefix = sys.argv[1], sys.argv[2]
    wanted = [int(v) for v in sys.argv[3:]]
    reps = read_snapshots(path)
    print(f"{path}: {len(reps)} replicates stored")
    for r in wanted:
        d = reps[r]
        np.savez_compressed(f"{prefix}_rep{r}.npz", **d)
        print(f"rep {r}: {len(d['t'])} frames, last t = {d['t'][-1]:.0f}, ncell = {d['C'].shape[1]}")
