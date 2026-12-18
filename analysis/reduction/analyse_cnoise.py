"""coloured vs white noise in the normal form (cnoise_out.txt) against the SPDE failure rates (beta 9, 10, 12).
For each data point: SPDE rate / white MC rate, and coloured MC rate / white MC rate for tc = 0.5, 0.75, 1."""
import numpy as np
from sq_mfpt import PAR, load
R = {}
for ln in open('cnoise_out.txt'):
    f = ln.split()
    if len(f) == 7:
        R[(f[0], float(f[3]))] = float(f[6])
TCS = (0.5, 0.75, 1.0)
for B, p in PAR.items():
    D = load(p)
    rows = []
    for i, (rho, mu, nf, r) in enumerate(D):
        wh = R.get((f"b{B}_{i}", 0.0))
        if wh is None:
            continue
        rows.append([rho, mu, nf, r / wh] + [R.get((f"b{B}_{i}", tc), np.nan) / wh for tc in TCS])
    A = np.array(rows)
    print(f"\nbeta={B}: {len(A)} points")
    print("   rho      mu     SPDE/white | coloured/white tc=0.5 0.75 1.0")
    for a in A[np.lexsort((A[:, 1], A[:, 0]))]:
        print(f"  {a[0]:6.0f} {a[1]:.5f}   {a[3]:5.2f}     |   " + "  ".join(f"{x:5.2f}" for x in a[4:]))
    w = np.sqrt(A[:, 2])
    lr = np.log(A[:, 3])
    print(f"  rms ln(SPDE/model): white {np.sqrt(np.mean(lr**2)):.3f}, " +
          ", ".join(f"tc={tc}: {np.sqrt(np.mean((lr - np.log(A[:, 4 + k]))**2)):.3f}" for k, tc in enumerate(TCS)))
    print(f"  mean ratio SPDE/model: white {np.exp(lr.mean()):.2f}, " +
          ", ".join(f"tc={tc}: {np.exp(np.mean(lr - np.log(A[:, 4 + k]))):.2f}" for k, tc in enumerate(TCS)))
