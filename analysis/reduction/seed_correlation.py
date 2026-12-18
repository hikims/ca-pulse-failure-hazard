"""Check of shared run seeds (MATCOM manuscript, Section 5.4).
Within one scan every parameter point used the same run seed, so trajectory j starts from the same random state at
every point. If the noise realisations stayed aligned, failure times of trajectory j at two points of the same rho
would be correlated. For every pair of ensembles at the same rho in four seed-sharing scans (at least 5 failures each),
the script prints the Spearman rank correlation of the failure times over the trajectory index (survivors tied at
infinity); for independent ensembles of 192 trajectories the correlations scatter about 0 with a standard deviation
of about 1/sqrt(191) = 0.072.
usage: python3 seed_correlation.py"""
import glob
import itertools
import re

import numpy as np
from scipy.stats import spearmanr

allr = []
for folder in ("binscan2", "betascan_b9", "betascan_b12", "longT"):
    D = {}
    for f in sorted(glob.glob(f"../../stochastic/spde/results/{folder}/*_rep.csv")):
        t = np.genfromtxt(f, delimiter=",", names=True)["tfail"]
        t = np.where(t < 0, np.inf, t)
        if len(t) == 192 and np.isfinite(t).sum() >= 5:
            D[f] = t
    rho = lambda f: re.search(r"rho(\d+)", f).group(1)
    rs = [spearmanr(D[a], D[b]).correlation for a, b in itertools.combinations(D, 2) if rho(a) == rho(b)]
    allr += rs
    print(f"{folder}: {len(D)} ensembles, {len(rs)} same-rho pairs, mean {np.mean(rs):+.4f}, sd {np.std(rs):.3f}")
allr = np.array(allr)
print(f"all: {len(allr)} pairs, mean {allr.mean():+.4f} (standard error {allr.std() / np.sqrt(len(allr)):.4f}), "
      f"sd {allr.std():.3f}, largest {allr.max():.3f}")
