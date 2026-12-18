"""Escape-path diagnostic (MATCOM revision, 2026-12-17): do failing pulses leave along the pulse branch, i.e. through
the slow pulse, as the one-mode reduction assumes?

Data: stochastic/spde/run_escape.sh (beta 10; rho 1e5, mu 0.001455; rho 1e4, mu 0.008367; rho 1e3, mu 0.04874), trace=2:
every 0.25 time units the leading-edge and trailing-edge positions (C at half the peak) and the peak max C.
Observables per check: speed c(t) = slope of the leading-edge position over a centred window of W time units,
peak A(t), half-peak width w(t).  Reference: the Newton branch at beta 10 (saved profiles, every 0.01 in c), with A
and w computed from each profile in the same way as in the simulator.
The time step shifts every simulated speed by a constant: noise-free runs (stochastic/spde/results/escape_det, rho = 1e12,
hscheme 2, same alpha) move 0.0070-0.0078 slower than the Newton pulse at dt = 0.005 and half as much at dt = 0.0025.
Speeds are therefore shifted by this measured offset (noise-free speed minus Newton c_s at the same mu) before they
are compared with the branch.
Time of check k: k * 0.25 in the convention of the recorded failure times (tfail = step index * dt - Tdead; the
state is the one after that step, i.e. 0.005 later, which is neglected).
c_s, c_u: roots of alpha_b(c) - alpha_fold = mu on the dense Newton branch (frozen_compare.branch, fold c_N from the
same quadratic fit as the predictor), mu = alpha - simulator fold.
Reported per point:
  * the stationary spread of c before failure (all trajectories, t in [50, tfail - 40]) against c_s and c_u;
  * for each failure: the collapse time t_c (first check, within 40 time units before the recorded failure, at which
    the peak falls below half the slow-pulse peak; speeds are used only up to t_c - W/2, because the edge positions
    jump once the pulse collapses); the time t_x at which the speed estimate last crosses c_u downwards before
    t_c - W/2 (linear interpolation between checks), counted only if a check below c_u follows (otherwise the crossing
    is "unresolved" and reported separately); the lowest speed before t_c;
  * the transverse residual ln A(t) - ln A_b(c(t)) away from failure and in the 20 time units before collapse
    (t in [t_c - 20, t_c - W/2]).
usage: python3 escape_paths.py [results folder]  -> audit/escape_paths.txt and audit/escape_paths.npz"""
import glob
import os
import re
import sys

import numpy as np

from frozen_compare import branch

R = sys.argv[1] if len(sys.argv) > 1 else "../../stochastic/spde/results/escape"
FOLD = 14.086803         # simulator fold (dt 0.005, hscheme 2 fine fit); mu = alpha - FOLD
DT_CHECK = 0.25
W = 4.0          # time window of the speed estimate
POINTS = [("14.088258", "100000"), ("14.095170", "10000"), ("14.135542", "1000")]


def branch_reference():
    rows = []
    for f in glob.glob("../../deterministic/continuation/results/beta10/prof/prof_c*.txt"):
        h = open(f).readline()
        c = float(re.search(r"c=([0-9.]+)", h).group(1))
        a = float(re.search(r"alpha=([0-9.]+)", h).group(1))
        C = np.loadtxt(f, usecols=(0,))
        im = int(np.argmax(C))
        half = 0.5 * C[im]
        j = im
        while j + 1 < len(C) and C[j + 1] > half:
            j += 1
        fr = (C[j] - half) / (C[j] - C[j + 1])
        k = im
        while k - 1 >= 0 and C[k - 1] > half:
            k -= 1
        fb = (C[k] - half) / (C[k] - C[k - 1])
        rows.append((c, a, C[im], 0.05 * ((j + fr) - (k - fb))))
    return np.array(sorted(rows))


def branch_levels(mu):
    """Fold speed c_N of the predictor's branch fit and the speeds c_s (stable) and c_u (slow) at distance mu."""
    br = np.genfromtxt("../../deterministic/continuation/results/beta10/branch_dx=0.05_L=300.csv", delimiter=",", names=True)
    c_all = np.sort(br["c"])
    qb, dab = branch(10)
    c_n = c_all[0] - qb[0]
    neg, pos = qb < 0, qb >= 0
    q_u = np.interp(mu, dab[neg][::-1], qb[neg][::-1])
    q_s = np.interp(mu, dab[pos], qb[pos])
    return c_n, c_n + q_s, c_n + q_u


def crossing(t, c, valid, level):
    """Last downward crossing of level by c among the valid checks: (time, status) with status 'ok', 'unresolved'
    (c is above the level at the last valid check) or 'none' (never above it in the valid range)."""
    above = np.where(valid & (c > level))[0]
    if not len(above):
        return np.nan, "none"
    i = above[-1]
    if i + 1 >= len(c) or not valid[i + 1]:
        return np.nan, "unresolved"
    return t[i] + (t[i + 1] - t[i]) * (c[i] - level) / (c[i] - c[i + 1]), "ok"


def read_traces(stem):
    rep = np.genfromtxt(stem + "_rep.csv", delimiter=",", names=True)
    tf = rep["tfail"][np.argsort(rep["rep"])]
    out = []
    with open(stem + "_x.bin", "rb") as fh:
        for _ in range(len(tf)):
            m = int(np.frombuffer(fh.read(4), dtype=np.int32)[0])
            v = np.frombuffer(fh.read(8 * m), dtype=np.float64).reshape(-1, 3)
            out.append(v)
    return tf, out


def speed(xf):
    h = int(round(W / 2 / DT_CHECK))
    t = np.arange(-h, h + 1) * DT_CHECK
    kern = t / (t @ t)
    c = np.full(len(xf), np.nan)
    if len(xf) > 2 * h:
        c[h:len(xf) - h] = np.convolve(xf, kern[::-1], mode="valid")
    return c


if __name__ == "__main__":
    br = branch_reference()
    cb, ab, Ab, wb = br.T
    res = {}
    lines = []
    for a_txt, rho_txt in POINTS:
        stem = os.path.join(R, f"a{a_txt}_rho{rho_txt}")
        if not os.path.exists(stem + "_x.bin"):
            lines.append(f"missing {stem}")
            continue
        alpha, rho = float(a_txt), float(rho_txt)
        c_n, c_s, c_u = branch_levels(alpha - FOLD)
        A_s = np.interp(c_s, cb, Ab)
        A_u = np.interp(c_u, cb, Ab)
        det = os.path.join(R + "_det", f"a{a_txt}_dt0.005")
        off = 0.0
        if os.path.exists(det + "_x.bin"):
            _, dtr = read_traces(det)
            cd = speed(dtr[0][:, 0])
            off = np.nanmean(cd[np.arange(len(cd)) * DT_CHECK > 250]) - c_s
        tf, tr = read_traces(stem)
        stat_c, stat_res, pre_res, t_cross, t_collapse, c_min, paths = [], [], [], [], [], [], []
        status = {"ok": 0, "unresolved": 0, "none": 0}
        grid = np.arange(-100.0, -W / 2 + 0.01, DT_CHECK)   # aligned at the collapse time t_c
        for t_fail, v in zip(tf, tr):
            t = np.arange(len(v)) * DT_CHECK
            c = speed(v[:, 0]) - off
            A = v[:, 2]
            ok = np.isfinite(c) & (c > cb.min()) & (c < cb.max())
            res_tr = np.full(len(c), np.nan)
            res_tr[ok] = np.log(A[ok]) - np.log(np.interp(c[ok], cb, Ab))
            end = t_fail if t_fail >= 0 else t[-1]
            calm = (t >= 50) & (t <= end - 40) & ok
            stat_c.append(c[calm])
            stat_res.append(res_tr[calm])
            if t_fail >= 100:
                low = np.where((t >= t_fail - 40) & (A < 0.5 * A_u))[0]
                if not len(low):
                    continue
                tc = t[low[0]]
                valid = (t >= tc - 100) & (t <= tc - W / 2) & np.isfinite(c)
                pre = valid & (t >= tc - 20) & ok
                pre_res.append(res_tr[pre])
                tx, st = crossing(t, c, valid, c_u)
                status[st] += 1
                if st != "ok":
                    continue
                t_cross.append(tx - t_fail)
                t_collapse.append(tc - t_fail)
                c_min.append(np.nanmin(c[valid & (t >= tx - 5)]))
                cv = np.where(valid, c, np.nan)
                paths.append(np.vstack([np.interp(grid + tc, t, cv), np.interp(grid + tc, t, A)]))
        stat_c = np.concatenate(stat_c)
        stat_res = np.concatenate(stat_res)
        pre_res = np.concatenate(pre_res) if pre_res else np.array([np.nan])
        paths = np.array(paths)
        res[f"{a_txt}_{rho_txt}"] = dict(grid=grid, c_med=np.nanmedian(paths[:, 0], axis=0),
                                          A_med=np.nanmedian(paths[:, 1], axis=0),
                                          c_q=np.nanpercentile(paths[:, 0], [25, 75], axis=0),
                                          A_q=np.nanpercentile(paths[:, 1], [25, 75], axis=0),
                                          c_s=c_s, c_u=c_u, A_s=A_s, A_u=A_u, mu=alpha - FOLD, rho=rho, off=off,
                                          paths=paths[:, 0])
        q = lambda x: np.nanpercentile(x, [10, 50, 90])
        lines += [
            f"rho {rho:.0e}, mu {alpha - FOLD:.6f}: {int((tf >= 0).sum())} failures of {len(tf)}; "
            f"stable pulse c_s {c_s:.4f} (peak {A_s:.3f}), slow pulse c_u {c_u:.4f} (peak {A_u:.3f}); "
            f"time-step speed offset {off:+.5f} removed",
            f"  speed before failure (t 50 .. tfail-40): median {np.nanmedian(stat_c):.4f}, 10-90 % "
            f"{q(stat_c)[0]:.4f}-{q(stat_c)[2]:.4f}; sd {np.nanstd(stat_c):.4f}",
            f"  transverse residual ln A - ln A_b(c): calm 10/50/90 % {q(stat_res)[0]:+.3f} {q(stat_res)[1]:+.3f} "
            f"{q(stat_res)[2]:+.3f}; 20 time units before collapse {q(pre_res)[0]:+.3f} {q(pre_res)[1]:+.3f} "
            f"{q(pre_res)[2]:+.3f}",
            f"  crossings of c_u: {status['ok']} observed, {status['unresolved']} unresolved (speed estimate still "
            f"above c_u at t_c - W/2), {status['none']} below c_u for the whole valid range",
            f"  collapse t_c - tfail 10/50/90 %: {q(t_collapse)[0]:.2f} {q(t_collapse)[1]:.2f} {q(t_collapse)[2]:.2f}"
            f"; last crossing of c_u, t_x - tfail: {q(t_cross)[0]:.2f} {q(t_cross)[1]:.2f} {q(t_cross)[2]:.2f} "
            f"(n {len(t_cross)})",
            f"  time below c_u before collapse t_c - t_x 10/50/90 %: "
            + " ".join(f"{v:.2f}" for v in q(np.array(t_collapse) - np.array(t_cross))),
            f"  lowest speed before collapse 10/50/90 %: {q(c_min)[0]:.4f} {q(c_min)[1]:.4f} {q(c_min)[2]:.4f}",
        ]
    os.makedirs("audit", exist_ok=True)
    open("audit/escape_paths.txt", "w").write("\n".join(lines) + "\n")
    np.savez("audit/escape_paths.npz", branch=br, **{k: np.vstack([v["grid"], v["c_med"], v["c_q"], v["A_med"]])
                                                     for k, v in res.items()},
             **{k + "_paths": v["paths"].astype(np.float32) for k, v in res.items()},
             meta=np.array([[v["mu"], v["rho"], v["c_s"], v["c_u"], v["A_s"], v["A_u"], v["off"]] for v in res.values()]))
    print("\n".join(lines))
