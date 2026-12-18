"""The escape-path observables of escape_paths.py, computed from the one-mode reduction itself (MATCOM revision,
2026-12-17), so that the SPDE and the reduction are compared through the same estimator.

Reduction (the adopted predictor, beta 10): dq = g (mu - drift(q)) dt + sqrt(S_eff(q) / rho) dW (Ito), i.e. the
generator b d/dq + D d^2/dq^2 with D = S_eff / (2 rho) of hazard.py; q = c - c_N with c_N the fold speed of the same
quadratic branch fit as the predictor (escape_paths.branch_levels).  The pulse position x(t) = int (c_N + q) dt is
recorded at t = 0.25, 0.5, ... (only while the path has not collapsed: no partial sample), and the speed is estimated
from it exactly as in escape_paths.py (slope over a centred window of W = 4, same crossing rule).
Collapse: the reduction has no peak.  The SPDE criterion (peak below half the slow-pulse peak) is mapped onto the
branch: the path collapses when q reaches q_coll, the point of the slow branch whose peak is half the slow-pulse peak
(c = 0.61-0.69, q = -0.56 to -0.64, beyond the end q = -0.50 of the S_eff table, where S_eff is held at its end
value; the drift is the Newton branch, which extends to q = -0.94).  As in the SPDE, where t_c is the first check
(every 0.25) with the peak below the threshold, the collapse time t_c is the first sample time at or after the exact
collapse (exact times are kept as well, for a check).
As a check the time of the first passage through the predictor's absorbing point q_a = -0.5 is recorded as well.
mu is the distance to the simulator's own fold, as in the SPDE runs; Euler-Maruyama with step 0.002.
usage: python3 escape_1d.py   -> audit/escape_1d.txt, audit/escape_1d.npz"""
import numpy as np

from escape_paths import DT_CHECK, FOLD, POINTS, W, branch_levels, branch_reference, crossing, speed
from predictor_audit import model

NTRAJ = 4000
DT = 0.002
TMAX = 1500.0
SEED = 11


QA = -0.5


def simulate(mu, rho, m, q_coll, c_n, q0, rng):
    g, drift, sfun, _ = m
    q = np.full(NTRAJ, q0)
    x = np.zeros(NTRAJ)
    alive = np.ones(NTRAJ, bool)
    t_coll = np.full(NTRAJ, -1.0)
    t_qa = np.full(NTRAJ, -1.0)
    per = int(round(DT_CHECK / DT))
    nchk = int(TMAX / DT_CHECK)
    X = np.full((nchk, NTRAJ), np.nan)
    for k in range(nchk):
        for j in range(per):
            i = np.where(alive)[0]
            qi = q[i]
            x[i] += (c_n + qi) * DT
            qi = qi + g * (mu - drift(qi)) * DT + np.sqrt(np.clip(sfun(qi), 0, None) / rho * DT) * rng.standard_normal(len(i))
            q[i] = qi
            now = k * DT_CHECK + (j + 1) * DT
            first = i[(qi <= QA) & (t_qa[i] < 0)]
            t_qa[first] = now
            dead = i[qi <= q_coll]
            alive[dead] = False
            t_coll[dead] = now
        X[k] = np.where(alive, x, np.nan)          # sample at t = (k + 1) * 0.25, only if still alive then
        if not alive.any():
            break
    return X.T, t_coll, t_qa


if __name__ == "__main__":
    br = branch_reference()
    cb, ab, Ab, wb = br.T
    kf = int(np.argmin(ab))
    slow = slice(0, kf + 1)
    m = model(10, table="s0branch_b10.txt")
    rng = np.random.default_rng(SEED)
    lines, out = [], {}
    for a_txt, rho_txt in POINTS:
        alpha, rho = float(a_txt), float(rho_txt)
        mu = alpha - FOLD
        c_n, c_s, c_u = branch_levels(mu)
        A_u = np.interp(c_u, cb, Ab)
        cs_sl, As_sl = cb[slow], Ab[slow]
        c_coll = np.interp(0.5 * A_u, As_sl, cs_sl)        # slow branch: A increases with c
        X, t_coll, t_qa = simulate(mu, rho, m, c_coll - c_n, c_n, c_s - c_n, rng)
        stat_c, t_below, t_below_qa, paths = [], [], [], []
        status = {"ok": 0, "unresolved": 0, "none": 0}
        grid = np.arange(-100.0, -W / 2 + 0.01, DT_CHECK)
        for xs, tc_exact, ta in zip(X, t_coll, t_qa):
            tc = np.ceil(tc_exact / DT_CHECK - 1e-9) * DT_CHECK if tc_exact > 0 else tc_exact
            n = np.isfinite(xs).sum()
            c = speed(xs[:n])
            t = (np.arange(n) + 1) * DT_CHECK
            end = tc if tc > 0 else t[-1]
            calm = (t >= 50) & (t <= end - 40) & np.isfinite(c)
            stat_c.append(c[calm])
            if tc >= 100:
                valid = (t >= tc - 100) & (t <= tc - W / 2) & np.isfinite(c)
                tx, st = crossing(t, c, valid, c_u)
                status[st] += 1
                if st != "ok":
                    continue
                t_below.append(tc - tx)
                t_below_qa.append(ta - tx)
                paths.append(np.interp(grid + tc, t, np.where(valid, c, np.nan)))
        stat_c = np.concatenate(stat_c)
        paths = np.array(paths)
        q3 = lambda v: np.nanpercentile(v, [10, 50, 90])
        out[f"{a_txt}_{rho_txt}_paths"] = paths.astype(np.float32)
        out[f"{a_txt}_{rho_txt}"] = np.vstack([grid, np.nanmedian(paths, axis=0), *np.nanpercentile(paths, [25, 75], axis=0)])
        lines += [
            f"rho {rho:.0e}, mu {mu:.6f}: reduction, {NTRAJ} paths, {(t_coll > 0).sum()} collapsed by {TMAX:.0f}; "
            f"c_s {c_s:.4f}, c_u {c_u:.4f}, collapse at c {c_coll:.4f}",
            f"  speed (t 50 .. t_c - 40): median {np.nanmedian(stat_c):.4f}, 10-90 % {q3(stat_c)[0]:.4f}-"
            f"{q3(stat_c)[2]:.4f}; sd {np.nanstd(stat_c):.4f}",
            f"  crossings of c_u: {status['ok']} observed, {status['unresolved']} unresolved, {status['none']} none",
            f"  time below c_u before collapse 10/50/90 %: {q3(t_below)[0]:.2f} {q3(t_below)[1]:.2f} "
            f"{q3(t_below)[2]:.2f} (n {len(t_below)}); to q_a = -0.5 instead: {q3(t_below_qa)[0]:.2f} "
            f"{q3(t_below_qa)[1]:.2f} {q3(t_below_qa)[2]:.2f}",
        ]
        print("\n".join(lines[-4:]), flush=True)
    open("audit/escape_1d.txt", "w").write("\n".join(lines) + "\n")
    np.savez("audit/escape_1d.npz", **out)
