"""beta = 10: white normal form with the observable-free S(q) (s0_fold.py) times the colour factor
r(tc)/r(0) from the coloured-noise runs (cnoise_out.txt, arrival S; the factor depends weakly on S).
Pooled SPDE / model per rho for tc = 0, 0.5, 0.75, 1 (points with >= 3 late failures, as in cnoise)."""
import numpy as np
from sq_mfpt import PAR, load
from highorder_mfpt import ln_rate_ho, quad

d = np.array([[float(l.split()[0][2:]), float(l.split()[7])] for l in open('s0q_b10.log')])
QS, SS = d[:, 0], d[:, 1]
M = {}
for ln in open('cnoise_out.txt'):
    f = ln.split()
    if len(f) == 7:
        M[(f[0], round(float(f[3]), 3))] = float(f[6])
p = PAR[10]
D = load(p)
rho, mu, nf, r = D.T
white = np.array([np.exp(ln_rate_ho(m, R, 0.742, quad, lambda y: np.interp(y, QS, SS))) for m, R in zip(mu, rho)])
for tc in (0.0, 0.5, 0.75, 1.0):
    fac = np.array([M[(f'b10_{i}', tc)] / M[(f'b10_{i}', 0.0)] for i in range(len(D))])
    model = white * fac
    exp = nf * model / r
    per = " ".join(f"{int(R)}:{nf[rho == R].sum() / exp[rho == R].sum():.2f}" for R in np.unique(rho))
    lr = np.log(r / model)
    sl = np.polyfit(np.log(rho), lr, 1)[0]
    print(f"tc={tc:4.2f}: total {nf.sum() / exp.sum():.3f} | per rho {per} | rms(ln) {np.sqrt(np.mean(lr**2)):.3f}, slope vs ln rho {sl:+.3f}")
