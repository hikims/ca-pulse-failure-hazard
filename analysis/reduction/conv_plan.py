"""mu for the two convergence points (beta = 10, fixed rule of frozen_compare.py): predicted hazard 1.5e-3
at rho = 1e5 and rho = 1e4 (about 400 failures with nrep 192, T 1500).  alpha = own fold of each configuration + mu."""
import numpy as np
from scipy.optimize import brentq
from frozen_compare import tables, branch
from hazard import ln_hazard

B = 10
tb = tables(B); qb, dab = branch(B)
g0 = np.interp(0.0, tb[:, 0], tb[:, 3])
sf = lambda y: np.interp(y, tb[:, 0], tb[:, 4]); dr = lambda y: np.interp(y, qb, dab)
for rho in (1e5, 1e4):
    mu = brentq(lambda m: ln_hazard(m, rho, g0, dr, sf) - np.log(1.5e-3), 1e-5, 0.1)
    print(f"rho={rho:g} mu={mu:.6f}")
