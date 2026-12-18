"""pooled SPDE / model failure counts per rho for the simulated normal-form variants:
arrival-weighted S with OU colour tc = 0, 0.5, 0.75, 1 (cnoise_out.txt) and linear S(0) white / with theory tc
(cnoise_out2.txt).  Pooled ratio = sum n_f / sum (n_f r_model / r_SPDE)."""
import numpy as np
from sq_mfpt import PAR, load

M = {}
for fn, tagname in (('cnoise_out.txt', 'arr'), ('cnoise_out2.txt', 'S0')):
    for ln in open(fn):
        f = ln.split()
        if len(f) == 7:
            M[(tagname, f[0], round(float(f[3]), 3))] = float(f[6])
for B, p in PAR.items():
    D = load(p)
    keys = sorted({(t, tc) for (t, lab, tc) in M if lab.startswith(f'b{B}_')})
    print(f"\nbeta={B}   " + "  ".join(f"{t}:{tc:g}" for t, tc in keys))
    for R in np.unique(D[:, 0]):
        idx = np.where(D[:, 0] == R)[0]
        vals = []
        for t, tc in keys:
            exp = sum(D[i, 2] * M[(t, f'b{B}_{i}', tc)] / D[i, 3] for i in idx)
            vals.append(D[idx, 2].sum() / exp)
        print(f"  rho={R:7.0f} ({len(idx):2d} pts) " + "  ".join(f"{v:6.2f}" for v in vals))
