"""Normal-form coefficients along the pulse branch for the predictor audit (MATCOM revision, 2026-12-17).

Same computation as s0_branch.py (lambda_1 tracked outward from the fold, branch slope, g = -lambda_1 / alpha_b',
translation-normalised S_eff at omega = 0.002), with four things made adjustable so that the stored tables are not
touched:
  PROFDIR  folder of the Newton profiles prof_c{tag}.txt (default: the beta folder of deterministic/continuation)
  BRANCH   Newton branch csv (default: branch_dx=0.05_L=300.csv of that beta)
  QS       comma-separated target values of q = c - c_fold; the nearest saved profile is used for each
  CUT      number of cells next to the right (inflow) boundary left out of the noise sum (s0_branch.py: 3)
  OUT      output table (same columns as s0branch_bB.txt)
  V0       start vector of the Arnoldi iterations: "rand:SEED" (default rand:1, a seeded normal vector, so that
           tables are reproducible) or "ones" (converges to other modes on the fast side; not used).  On the fast side
           beyond q = 0.2 the slow eigenvalue lies among eigenvalues of modes concentrated at the outflow boundary of
           the computational domain (they move with L, lambda_1 does not), and which of the nearly equal eigenvalues
           is picked can depend on the start vector (s0_branch.py used ARPACK's random start)
  PAR      optional model parameters that differ from the reference, e.g. "epsH=1500" (passed to the Newton
           program and used in the channel rates)
  JOBS     number of Newton programs run at the same time to write the Jacobians (default 8; 1 for timing)
The wall and CPU times of the two phases (Jacobians; coefficients) are printed at the end (cost table).
The Jacobians are written by the Newton program into a scratch folder (SCR) and deleted afterwards.
usage: BETA=10 QS=-0.3,-0.25,... CUT=3 OUT=audit/x.txt python3 s0_audit.py"""
import glob
import os
import re
import resource
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sla

from reduction import P, load_jac, load_prof, rates

HERE = os.path.dirname(os.path.abspath(__file__))
B = int(P["beta"])
PROFDIR = os.environ.get("PROFDIR", os.path.join(HERE, f"../../deterministic/continuation/results/beta{B}/prof"))
BRANCH = os.environ.get("BRANCH", os.path.join(HERE, f"../../deterministic/continuation/results/beta{B}/branch_dx=0.05_L=300.csv"))
CUT = int(os.environ.get("CUT", "3"))
OUT = os.environ["OUT"]
SCR = os.environ.get("SCR", OUT + ".jac")
NEWTON = os.path.join(HERE, "../../deterministic/continuation/newton")
OVERRIDE = [kv for kv in os.environ.get("PAR", "").split() if kv]
for kv in OVERRIDE:
    key, val = kv.split("=")
    P[key] = float(val)

br = np.genfromtxt(BRANCH, delimiter=",", names=True)
o = np.argsort(br["c"])
cb, ab = br["c"][o], br["alpha"][o]
k = np.argmin(ab)
cf = np.polyfit(cb[k - 10:k + 11], ab[k - 10:k + 11], 2)
CF = -cf[1] / (2 * cf[0])
slope = np.gradient(ab, cb)

files = glob.glob(os.path.join(PROFDIR, "prof_c*.txt"))
saved = {re.search(r"prof_c([0-9.]+)\.txt", f).group(1): f for f in files}
saved_c = np.array([float(t) for t in saved])
saved_t = list(saved)
tags = []
for q in (float(x) for x in os.environ["QS"].split(",")):
    t = saved_t[int(np.argmin(np.abs(saved_c - (CF + q))))]
    if t not in tags:
        tags.append(t)
qs = np.array([float(t) - CF for t in tags])

os.makedirs(SCR, exist_ok=True)
V0 = os.environ.get("V0", "rand:1")


def start(m):
    if V0 == "ones":
        return np.ones(m)
    return np.random.default_rng(int(V0.split(":")[1])).standard_normal(m)



def make_jac(t):
    out = os.path.join(SCR, f"jac_c{t}.txt")
    if not os.path.exists(out):
        subprocess.run([NEWTON, f"prof={saved[t]}", "par=alpha", f"beta={B}", "S=1", *OVERRIDE, f"jac={out}"],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    return out


def child_cpu():
    r = resource.getrusage(resource.RUSAGE_CHILDREN)
    return r.ru_utime + r.ru_stime


t_wall0, t_child0 = time.perf_counter(), child_cpu()
with ThreadPoolExecutor(max_workers=int(os.environ.get("JOBS", "8"))) as pool:
    jacs = dict(zip(tags, pool.map(make_jac, tags)))
t_wall1, t_child1, t_self1 = time.perf_counter(), child_cpu(), time.process_time()

W = 0.002
res = {}
done_pos, done_neg = [], []
for i in np.argsort(np.abs(qs)):
    t, q = tags[i], qs[i]
    c, a, dx, U = load_prof(saved[t])
    A = load_jac(jacs[t]).tocsc()
    n = len(U)
    p = dict(P)
    p["alpha"] = a
    C, Pp, H = U[:, 0], U[:, 1], U[:, 2]
    aH, bH = rates(C, Pp, H, p)
    s2 = aH * (1 - H) + bH * H
    if CUT > 0:
        s2[n - CUT:] = 0
    sl = np.interp(c, cb, slope)
    side = done_pos if q > 0 else done_neg
    if side:
        pts = sorted(side, key=lambda x: abs(x[0] - q))[:2]
        if len(pts) == 2 and pts[0][0] != pts[1][0]:
            pred = pts[0][1] + (pts[1][1] - pts[0][1]) / (pts[1][0] - pts[0][0]) * (q - pts[0][0])
        else:
            pred = pts[0][1] * q / pts[0][0]
    else:
        pred = -0.74 * sl
    ev = sla.eigs(A, k=8, sigma=pred + 1e-3, v0=start(3 * n), return_eigenvectors=False)
    evr = [x for x in ev if abs(x.real) > 1e-4 and abs(x.imag) < 1e-6]
    if not evr:  # all eight returned values complex (inside a cluster of boundary modes): look at more of them
        ev = sla.eigs(A, k=24, sigma=pred + 1e-3, v0=start(3 * n), return_eigenvectors=False)
        evr = [x for x in ev if abs(x.real) > 1e-4 and abs(x.imag) < 1e-6]
    lam1 = min(evr, key=lambda x: abs(x.real - pred)).real
    others = sorted([x for x in ev if abs(x - lam1) > 1e-6 and abs(x.real) > 0.01], key=lambda x: abs(x - lam1))
    lam2 = others[0] if others else np.nan
    side.append((q, lam1))
    gam = -lam1
    Ug = np.gradient(U, dx, axis=0).reshape(-1)
    wr, vr = sla.eigs(A, k=3, sigma=1e-7, v0=start(3 * n))
    v0 = np.real(vr[:, int(np.argmin(abs(wr)))])
    v0 = v0 * ((-Ug) @ v0) / (v0 @ v0)
    im = int(np.argmax(C))
    L = 0.5 * C[im]
    j = im
    while j + 1 < n and C[j + 1] > L:
        j += 1
    fr = (C[j] - L) / (C[j] - C[j + 1])
    Cp = (C[j + 1] - C[j]) / dx
    e = np.zeros(3 * n)
    e[3 * j] = -(1 - fr) / Cp
    e[3 * (j + 1)] = -fr / Cp
    e[3 * im] += 0.5 / Cp
    e = e / (e @ v0)
    z = sla.splu((1j * W * sp.identity(3 * n, format="csc") - A).T.tocsc()).solve(e.astype(complex))[2::3]
    S = W**2 * np.sum(s2 * np.abs(z)**2) / dx * (W**2 + gam**2)
    res[t] = (q, lam1, sl, -lam1 / sl, S, lam2)
    print(f"c={t} q={q:+.4f} lambda1={lam1:+.5f} g={-lam1 / sl:.4f} S_eff={S:.4f}", flush=True)

with open(OUT, "w") as f:
    f.write(f"# beta={B} c_fold(branch)={CF:.5f} cut={CUT} profdir={os.path.relpath(PROFDIR, HERE)} "
            f"par={' '.join(OVERRIDE) or 'reference'} v0={V0}\n"
            "# tag q lambda1 alpha_b_slope g S_eff lam2_re lam2_im\n")
    for t in sorted(res, key=lambda x: res[x][0]):
        q, l1, sl, g, S, l2 = res[t]
        f.write(f"{t} {q:.5f} {l1:.6f} {sl:.6f} {g:.5f} {S:.5f} {np.real(l2):.5f} {np.imag(l2):.5f}\n")
shutil.rmtree(SCR)
print(f"timing: Jacobians ({len(tags)} profiles) wall {t_wall1 - t_wall0:.2f} s, CPU {t_child1 - t_child0:.2f} s; "
      f"coefficients wall {time.perf_counter() - t_wall1:.2f} s, CPU {time.process_time() - t_self1:.2f} s")
