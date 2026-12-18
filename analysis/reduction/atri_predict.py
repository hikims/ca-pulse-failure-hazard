"""Second model (Atri et al. 1993): predicted failure rates by the unchanged Algorithm (principal eigenvalue of the
1-D generator with the computed branch drift, S_eff(q) and g(0)), with mu = alpha - alpha_sim, alpha_sim = the
simulator's own fold at dt = 0.005 (atri_fold_fit.py). Only the absorbing point differs from the first model: the
computed slow branch of this model ends at q = -0.254 (smaller slow pulses have no half-peak position), so it is
placed at q_a = -0.24, and the reflecting boundary sits 0.3 above the fast pulse as before. Because q_a is close to
the slow pulse when mu is large (q_a -0.20 instead of -0.24 changes ln r by 0.04 at rho 3e3, mu 0.009, and by 0.28 at
rho 1e3, mu 0.018), the design keeps mu <= 0.012 and rho >= 2e3.

  python3 atri_predict.py design  -> chooses the simulation points (predicted rates 5e-5 .. 5e-3 per s) and writes
                                     ../../records/ATRI_PREDICTIONS.txt and ../../stochastic/spde/atri_jobs.txt (BEFORE any noisy run)
  python3 atri_predict.py check   -> sensitivity of the predictions to the grid and the boundaries
  python3 atri_predict.py theory  -> d ln r / d mu at the design points (full predictor and Kramers), the time step
                                     for a 10 % rate error from the fold shift (c1 = -0.0276), the rate factor from
                                     using the continued fold, and the fold part of the numerical budget (+-2e-5)
                                     -> audit/atri_theory.txt
"""
import sys

import numpy as np

from hazard import ln_hazard

ALPHA_SIM = 4.542082        # simulator fold at dt = 0.005 (audit/atri_fold_fit.txt, start-aware fit)
QA = -0.24
TOP = 0.3


def model():
    tb = np.loadtxt("s0branch_atri.txt", usecols=(1, 2, 3, 4, 5))
    tb = tb[np.argsort(tb[:, 0])]
    br = np.genfromtxt("../../deterministic/continuation/results/atri/branch_dx=0.05_L=300.csv", delimiter=",", names=True)
    o = np.argsort(br["c"])
    cb, ab = br["c"][o], br["alpha"][o]
    k = np.argmin(ab)
    cf = np.polyfit(cb[k - 10:k + 11], ab[k - 10:k + 11], 2)
    cstar = -cf[1] / (2 * cf[0])
    qb, dab = cb - cstar, ab - np.polyval(cf, cstar)
    g0 = float(np.interp(0.0, tb[:, 0], tb[:, 3]))
    drift = lambda y: np.interp(y, qb, dab)
    seff = lambda y: np.interp(y, tb[:, 0], tb[:, 4])
    return g0, drift, seff, cf[0], qb, dab


G0, DRIFT, SEFF, KAPPA, QB, DAB = model()


def q_fast(mu):
    pos = QB > 0
    return float(np.interp(mu, DAB[pos], QB[pos]))


def ln_rate(mu, rho, N=4000, qa=QA, top=TOP):
    # ln_hazard places the reflecting boundary at sqrt(mu/2) + top; shift it to 0.3 above this model's fast pulse
    t = top + q_fast(mu) - np.sqrt(mu / 2.0)
    return ln_hazard(mu, rho, G0, DRIFT, SEFF, top=t, N=N, ql=qa)


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "design"
    K = 8 * G0 / (3 * float(SEFF(np.array([0.0]))[0]) * np.sqrt(KAPPA))
    print(f"g(0) {G0:.4f}, S_eff(0) {float(SEFF(np.array([0.0]))[0]):.4f}, kappa {KAPPA:.4f}, K {K:.3f}")
    if what == "design":
        rhos = (2000, 4000, 10000, 30000, 100000)
        targets = np.exp(np.linspace(np.log(3e-3), np.log(6e-5), 4))
        lines, jobs = [], []
        for rho in rhos:
            mus, lr = [], []
            for m in np.linspace(2e-4, 0.012, 300):     # stop once the rate is far below the targets
                v = ln_rate(m, rho)
                mus.append(m)
                lr.append(v)
                if v < np.log(1e-6):
                    break
            mus, lr = np.array(mus), np.array(lr)
            for tg in targets:
                if np.log(tg) < lr.min() or np.log(tg) > lr.max():
                    continue
                mu = float(np.interp(np.log(tg), lr[::-1], mus[::-1]))
                mu = round(mu, 5)
                alpha = round(ALPHA_SIM + mu, 6)
                mu = alpha - ALPHA_SIM
                r = np.exp(ln_rate(mu, rho))
                X = K * rho * mu**1.5
                qs, qu = q_fast(mu), float(np.interp(mu, DAB[QB < 0][::-1], QB[QB < 0][::-1]))
                lines.append(f"{rho:7d} {alpha:.6f} {mu:.6f} {r:.4e} {X:6.2f} {qs:+.3f} {qu:+.3f}")
                jobs.append(f"{rho} {alpha:.6f}")
        head = ("# Second model (Atri et al. 1993), predictions fixed BEFORE the noisy simulations (2026-12-18).\n"
                f"# Algorithm unchanged; alpha_sim = {ALPHA_SIM} (dt 0.005), g(0) = {G0:.4f}, kappa = {KAPPA:.4f}, "
                f"K = {K:.3f}, absorbing q_a = {QA}, reflecting 0.3 above the fast pulse.\n"
                "# rho alpha mu predicted_rate(1/s) X=K rho mu^1.5 q_fast q_slow\n")
        txt = head + "\n".join(lines) + "\n"
        print(txt)
        open("../../records/ATRI_PREDICTIONS.txt", "w").write(txt)
        open("../../stochastic/spde/atri_jobs.txt", "w").write("\n".join(jobs) + "\n")
    elif what == "table":
        # derived file for the paper's table (same format as BLIND_B11_PREDICTIONS.txt); adds the closure with
        # constant S_eff = S_eff(0) for comparison; the fixed predictions themselves stay in ATRI_PREDICTIONS.txt
        S0 = float(SEFF(np.array([0.0]))[0])
        out = ["# derived from ATRI_PREDICTIONS.txt (atri_predict.py table); kind: near = rho >= 1e4",
               "# rho mu alpha hazard_Seff hazard_Sconst kind"]
        for line in open("../../records/ATRI_PREDICTIONS.txt"):
            if line.startswith("#"):
                continue
            rho, alpha, mu, rp = line.split()[:4]
            rc = np.exp(ln_hazard(float(mu), float(rho), G0, DRIFT, lambda y: S0 + 0 * y,
                                  top=TOP + q_fast(float(mu)) - np.sqrt(float(mu) / 2.0), ql=QA))
            kind = "near" if int(rho) >= 10000 else "far"
            out.append(f"{rho} {mu} {alpha} {rp} {rc:.4e} {kind}")
        open("../../records/ATRI_PRED_TABLE.txt", "w").write("\n".join(out) + "\n")
        print("\n".join(out))
    elif what == "theory":
        C1, ANEWTON, h = -0.0276, 4.542194, 2e-6
        S0 = float(SEFF(np.array([0.0]))[0])
        out = [f"c1 {C1}, alpha_sim {ALPHA_SIM}, continued (Newton) fold {ANEWTON}, offset {ALPHA_SIM - ANEWTON:+.2e}"]
        for line in open("../../records/ATRI_PREDICTIONS.txt"):
            if line.startswith("#"):
                continue
            rho, alpha = float(line.split()[0]), float(line.split()[1])
            mu = alpha - ALPHA_SIM
            s_mu = (ln_rate(mu + h, rho) - ln_rate(mu - h, rho)) / (2 * h)
            X = K * rho * mu**1.5
            s_k = 1 / (2 * mu) - 1.5 * K * rho * mu**0.5
            dt10 = 0.1 / abs(C1 * s_mu)
            fac = ln_rate(alpha - ANEWTON, rho) - ln_rate(mu, rho)
            fold = max(abs(ln_rate(mu + 2e-5, rho) - ln_rate(mu, rho)), abs(ln_rate(mu - 2e-5, rho) - ln_rate(mu, rho)))
            out.append(f"rho {rho:7.0f} mu {mu:.6f} X {X:5.2f}: s_mu {s_mu:8.1f} (Kramers {s_k:8.1f}); dt for 10 % "
                       f"{dt10:.2e}; ln factor with the continued fold {fac:+.3f}; fold part of the budget {fold:.4f}")
        print("\n".join(out))
        open("audit/atri_theory.txt", "w").write(__doc__ + "\n" + "\n".join(out) + "\n")
    else:
        out = []
        pts = [(1e5, 0.0012), (3e4, 0.0025), (1e4, 0.005), (3e3, 0.009), (1e3, 0.018)]
        for line in open("../../records/ATRI_PREDICTIONS.txt"):           # the 20 design points
            if not line.startswith("#"):
                pts.append((float(line.split()[0]), float(line.split()[1]) - ALPHA_SIM))
        for rho, mu in pts:
            base = ln_rate(mu, rho)
            d = [ln_rate(mu, rho, N=8000) - base, ln_rate(mu, rho, qa=-0.20) - base, ln_rate(mu, rho, qa=-0.25) - base,
                 ln_rate(mu, rho, top=0.2) - base, ln_rate(mu, rho, top=0.45) - base]
            out.append(f"rho {rho:.0e} mu {mu}: ln r {base:.4f}; changes N 8000 {d[0]:+.1e}, q_a -0.20 {d[1]:+.1e}, "
                       f"q_a -0.25 {d[2]:+.1e}, top 0.2 {d[3]:+.1e}, top 0.45 {d[4]:+.1e}")
        print("\n".join(out))
        open("audit/atri_predict_check.txt", "w").write(__doc__ + "\n" + "\n".join(out) + "\n")
