"""Main-text figures of the MATCOM manuscript from stored results only (no new simulations; the kymograph
reads the snapshot run of analysis/kymograph).

    python make_figures.py            # all figures
    python make_figures.py branch     # one figure: branch, kymograph, survival, exponent, parity, ratio_rho,
                                      # noise_scheme

Every figure is one panel at its printed size (figstyle.py) and is written as PDF and EPS to paper/figures.
The analysis functions are imported from analysis/reduction (they use paths relative to that folder), so the
script changes into that folder first.  Numbers quoted in captions are printed to the terminal.
"""
import glob
import os
import sys

import numpy as np
from scipy.stats import chi2

PAPER = os.path.dirname(os.path.abspath(__file__))
T01 = os.path.join(PAPER, "..", "analysis", "reduction")
sys.path.insert(0, PAPER)
sys.path.insert(0, T01)
os.chdir(T01)

from figstyle import OUT as OUT_DIR, plt, save  # noqa: E402
from bias_check import load_all  # noqa: E402
from frozen_compare import branch, tables  # noqa: E402
from recompute_existing import SETS, lnh, load, prof_ci  # noqa: E402

RESULTS = "../../stochastic/spde/results/"
FOLD_B10 = 14.08680        # deterministic fold of the simulator itself at beta = 10 (dt = 0.005), Section 5.1 of the paper
T0 = 50.0                  # start of the late-failure window

# Colours: categorical slots 1-3 and the blue sequential ramp of the reference palette (dataviz skill);
# text and reference lines in neutral greys.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, GREY, LIGHT = "#191919", "#666666", "#bdbdbd"
# rho classes for the parity plot: the far-from-fold runs (rho <= 4e3) share the lightest step
RHO_CLASSES = [(4000, r"$10^3$--$4\times 10^3$", "#84b9f3"), (10000, r"$10^4$", "#257de0"),
               (30000, r"$3\times 10^4$", "#1757ac"), (100000, r"$10^5$", "#0e3d7e")]


def rho_colour(rho):
    for upper, _, colour in RHO_CLASSES:
        if rho <= upper:
            return colour
    raise ValueError(rho)
BETA_MARKERS = {9: "o", 10: "s", 11: "D", 12: "^"}

WIDTH = 4.0                # inches; included at the same width in main.tex


def rho_tex(rho):
    """10^4 style label for rho = 1e4, 3 x 10^4 for 3e4."""
    e = int(np.floor(np.log10(rho)))
    m = int(round(rho / 10**e))
    return rf"$10^{{{e}}}$" if m == 1 else rf"${m}\times 10^{{{e}}}$"


def rate_model(B):
    """Fixed-rule ingredients for beta = B: g at the fold, branch drift and S_eff(q) (frozen_compare.py)."""
    tb = tables(B)
    qb, dab = branch(B)
    g = np.interp(0.0, tb[:, 0], tb[:, 3])

    def drift(y):
        return np.interp(y, qb, dab)

    def s_eff(y):
        return np.interp(y, tb[:, 0], tb[:, 4])

    return g, drift, s_eff


# ---------------------------------------------------------------------------------------------------------------
def branch_profile(c_target):
    """C(xi) of the saved beta = 10 pulse closest to speed c_target (newton save_every=5); returns xi - xi_peak, C."""
    files = glob.glob("../../deterministic/continuation/results/beta10/prof/prof_c*.txt")
    speeds = np.array([float(f.split("prof_c")[1][:-4]) for f in files])
    f = files[int(np.argmin(np.abs(speeds - c_target)))]
    C = np.loadtxt(f)[:, 0]
    xi = 0.05 * (np.arange(len(C)) - np.argmax(C))
    return xi, C


def fig_branch():
    """Bifurcation diagram at beta = 10: the fast and the slow pulse branch with the band between them
    shaded from dark at the fold to light, so that the closing of the gap at the fold stands out; pulse profiles drawn
    along both branches at three values of alpha (and one at the fold) on a common length scale; the rest state; the
    region without pulses; and a schematic noise-induced failure."""
    from matplotlib.colors import to_rgb
    sys.path.insert(0, os.path.join(PAPER, "..", "deterministic", "rest_states"))
    from model import REF, rest_states
    br = np.genfromtxt("../../deterministic/continuation/results/beta10/branch_dx=0.05_L=300.csv", delimiter=",", names=True)
    order = np.argsort(br["c"])
    c, a, amp = br["c"][order], br["alpha"][order], br["amp"][order]
    k = np.argmin(a)
    a_rest = np.linspace(13.0, 20.6, 39)
    c_rest = [rest_states(dict(REF, beta=10.0, alpha=x))[0][0] for x in a_rest]

    XMIN, XMAX, YMIN, YMAX = 13.0, 20.6, 0.008, 60.0
    fig, ax = plt.subplots(figsize=(5.0, 3.4))
    ax.set_yscale("log")
    ax.set_xlim(XMIN, XMAX)
    ax.set_ylim(YMIN, YMAX)
    ax.axvspan(XMIN, a[k], color="#f1f1f1", lw=0, zorder=0)
    ax.text(0.5 * (XMIN + a[k]), 40.0, "no pulse", color=GREY, ha="center", va="center")

    # band between the branches, coloured from the fold (dark) to the right (light); opaque vertical slices
    fa, fy = a[k:], amp[k:]                     # fast branch, alpha increasing
    sa, sy = a[:k + 1][::-1], amp[:k + 1][::-1]  # slow branch, alpha increasing
    a_end = min(fa.max(), sa.max())
    edges = np.linspace(a[k], a_end, 161)
    dark, light = np.array(to_rgb("#7fb2ec")), np.array(to_rgb("#fbfdff"))
    for x0, x1 in zip(edges[:-1], edges[1:]):
        xx = np.linspace(x0, x1, 4)
        w = ((0.5 * (x0 + x1) - a[k]) / (a_end - a[k])) ** 0.45
        col = dark + (light - dark) * w
        ax.fill_between(xx, np.interp(xx, sa, sy), np.interp(xx, fa, fy), color=col, lw=0.4, ec=col, zorder=1)

    ax.plot(a_rest, c_rest, color=AQUA, lw=2.0, zorder=3, solid_capstyle="round")
    ax.plot(a[k:], amp[k:], color=BLUE, lw=2.0, zorder=3, solid_capstyle="round")
    ax.plot(a[:k + 1], amp[:k + 1], color=ORANGE, lw=2.0, ls=(0, (3.5, 1.8)), zorder=3)
    ax.plot([a[k]], [amp[k]], "o", color=INK, ms=6.5, mec="white", mew=1.2, zorder=6)

    # pulse profiles along the branches: common xi window, each scaled to its own height above the rest level ahead
    fig.canvas.draw()
    to_axes = ax.transAxes.inverted()
    XI0, XI1, WID = -16.0, 12.0, 0.95

    def glyph(jj, colour, xc, y0, y1, link_to=None):
        xi, C = branch_profile(c[jj])
        m = (xi > XI0) & (xi < XI1)
        ahead = C[np.searchsorted(xi, XI1)]
        y = np.clip((C - ahead) / (C.max() - ahead), -0.06, None)
        x0 = xc - (0 - XI0) / (XI1 - XI0) * WID
        (u0, v0), (u1, v1) = (to_axes.transform(ax.transData.transform(q)) for q in ((x0, y0), (x0 + WID, y1)))
        g = ax.inset_axes([u0, v0, u1 - u0, v1 - v0])
        g.fill_between(xi[m], 0, y[m], color=colour, lw=0)
        g.plot(xi[m], y[m], color=INK, lw=0.55)
        g.plot([XI0, XI1], [0, 0], color=GREY, lw=0.45)
        g.set_xlim(XI0, XI1)
        g.set_ylim(-0.08, 1.08)
        g.axis("off")
        if link_to is not None:
            ax.plot(*link_to, color=LIGHT, lw=0.6, zorder=2)
        return c[jj]

    speeds = {"fast": [], "slow": []}
    for xa in (15.4, 17.4, 19.4):
        jf = k + int(np.argmin(np.abs(a[k:] - xa)))
        js = int(np.argmin(np.abs(a[:k + 1] - xa)))
        speeds["fast"].append(glyph(jf, "#cfe3fa", a[jf], amp[jf] * 1.35, amp[jf] * 3.6))
        speeds["slow"].append(glyph(js, "#fcd9c6", a[js], amp[js] / 3.4, amp[js] / 1.4))
    c_fold = glyph(k, "#e6e0f4", 13.55, 2.6, 7.4, link_to=([13.55 + 0.1, a[k]], [2.6, amp[k] * 1.1]))
    print(f"branch: glyph speeds fast {np.round(speeds['fast'], 2)}, slow {np.round(speeds['slow'], 2)}, "
          f"fold {c_fold:.3f}")

    ax.text(18.9, 4.6, "fast pulses (stable)", color=INK, ha="center", va="top")
    ax.text(18.4, 0.6, "slow pulses (unstable)", color=INK, ha="center", va="bottom")
    ax.text(19.4, 0.03, "rest state (stable)", color=INK, ha="center", va="bottom")
    ax.text(13.55, 9.0, "fold", color=INK, ha="center", va="bottom")

    # schematic escape just above the fold: from the fast pulse past the slow pulse to rest
    xe = 14.42
    jf = k + int(np.argmin(np.abs(a[k:] - xe)))
    ye_rest = float(np.interp(xe, a_rest, c_rest))
    ax.annotate("", xy=(xe + 0.05, ye_rest * 1.4), xytext=(xe, amp[jf] * 0.85),
                arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.0, mutation_scale=10,
                                connectionstyle="arc3,rad=-0.25", shrinkA=0, shrinkB=0), zorder=5)
    ax.text(xe + 0.42, 0.075, "noise-induced\nfailure", color=INK, ha="left", va="center", linespacing=1.1)
    ax.set_xlabel(r"release strength $\alpha$")
    ax.set_ylabel(r"peak calcium $\max_x C$")
    fig.savefig(os.path.join(OUT_DIR, "branch.png"), dpi=300)
    return save(fig, "branch")


# ---------------------------------------------------------------------------------------------------------------
def survival_curve(t_fail, T):
    """Empirical survival S(t) of the failure time; trajectories still alive at T are censored there."""
    t = np.sort(np.where(t_fail < 0, np.inf, t_fail))
    n = len(t)
    steps = t[np.isfinite(t)]
    s = 1.0 - np.arange(1, len(steps) + 1) / n
    return np.concatenate([[0.0], steps, [T]]), np.concatenate([[1.0], s, [s[-1] if len(s) else 1.0]])


def fig_survival():
    """Survival of the pulse at beta = 10, rho = 1e5, three distances from the fold: straight lines after t0.  The area
    under each empirical survival curve is tinted in the colour of its curve (drawn from the highest curve down, so
    that each tint fills the band between neighbouring curves); dashed: constant hazard from the late window."""
    T = 1000.0
    points = [14.087850, 14.088350, 14.088850]
    colours = [BLUE, ORANGE, AQUA]
    tints = ["#dfecfc", "#fde5d7", "#d2f3ea"]
    fig, ax = plt.subplots(figsize=(WIDTH, 2.7))
    curves = []
    for a, col, tint in zip(points, colours, tints):
        f = f"{RESULTS}binscan2/a{a:.6f}_rho100000_rep.csv"
        t = np.genfromtxt(f, delimiter=",", names=True)["tfail"]
        tt, s = survival_curve(t, T)
        # constant hazard from the late window: S(t) = S(t0) exp(-r (t - t0))
        cens = t < 0
        tcap = np.where(cens, T, t)
        late = ((~cens) & (t >= T0)).sum()
        expo = (tcap[tcap >= T0] - T0).sum()
        r = late / expo
        s0 = np.mean(tcap >= T0)
        mu = a - FOLD_B10
        print(f"survival: alpha {a:.6f} mu = {mu:.4f}: {len(t)} runs, late failures {late}, rate {r:.3e}")
        curves.append((tt, s, r, s0, mu, col, tint))
    for tt, s, r, s0, mu, col, tint in sorted(curves, key=lambda q: -q[1][-1]):
        ax.fill_between(tt, 0.001, s, step="post", color=tint, lw=0, zorder=1)
    for tt, s, r, s0, mu, col, tint in curves:
        ax.step(tt, s, where="post", color=col, lw=1.5, zorder=3)
        tl = np.linspace(T0, T, 50)
        ax.plot(tl, s0 * np.exp(-r * (tl - T0)), color=INK, lw=0.8, ls=(0, (2.5, 2)), zorder=4)
        ax.text(T + 15, s0 * np.exp(-r * (T - T0)), rf"$\mu={mu:.5f}$", color=INK, va="center", ha="left")
    ax.axvline(T0, color="white", lw=0.9, zorder=2)
    ax.text(T0 + 12, 0.0105, r"$t_0$", color=GREY, ha="left", va="bottom", zorder=5)
    ax.set_yscale("log")
    ax.set_ylim(0.01, 1.3)
    ax.set_xlim(0, T)
    ax.set_xlabel(r"time $t$")
    ax.set_ylabel(r"fraction of pulses alive")
    return save(fig, "survival")


# ---------------------------------------------------------------------------------------------------------------
def exponent_profile(B, P_grid):
    """Weighted fits ln r = c0 + c1 ln rho - b rho mu^P at fixed P (linear in c0, c1, b); unweighted rms."""
    D = load(B, SETS[B][2])
    D = D[D[:, 2] >= 3]
    rho, mu, n, E = D.T
    lr = np.log(n / E)
    w = np.sqrt(n)
    rms = []
    for P in P_grid:
        X = np.column_stack([np.ones_like(rho), np.log(rho), -rho * mu**P])
        coef, *_ = np.linalg.lstsq(X * w[:, None], lr * w, rcond=None)
        rms.append(np.sqrt(np.mean((X @ coef - lr)**2)))
    return np.array(rms), len(D), np.exp(lr).min(), np.exp(lr).max(), rho.min(), rho.max()


def fig_exponent():
    """rms misfit of ln r against the exponent P of the distance to the fold, beta = 9, 10, 12, with a magnified view
    of the valley floor (P = 1.40-1.60) above it; the curves are named at their right ends, the minima are marked and
    dropped to the axis of the magnified view, and the line p = 3/2 is labelled there."""
    P_grid = np.round(np.arange(0.8, 2.2 + 1e-9, 0.001), 3)
    Z_X, Z_Y = (1.40, 1.60), (0.05, 0.45)            # magnified window
    fig, ax = plt.subplots(figsize=(WIDTH, 3.0))
    ax.set_xlim(0.8, 2.2)
    ax.set_ylim(0, 2.55)
    # magnified view: an opaque, framed panel in the empty space above the valley
    zin = ax.inset_axes([1.10, 1.24, 0.68, 1.16], transform=ax.transData, zorder=6)
    zin.set_facecolor("white")
    ax.plot([1.5, 1.5], [0.0, 1.24], color="#9a9a9a", lw=0.8, ls=(0, (3, 2)), zorder=1)
    zin.axvline(1.5, color="#9a9a9a", lw=0.8, ls=(0, (3, 2)), zorder=1)
    zin.text(1.503, Z_Y[1] - 0.02, r"$p=3/2$", color=GREY, ha="left", va="top", fontsize=7.5)
    ends = []
    for B, col in zip((9, 10, 12), (BLUE, ORANGE, AQUA)):
        rms, npts, rmin, rmax, rho_min, rho_max = exponent_profile(B, P_grid)
        i = np.argmin(rms)
        print(f"exponent: beta {B}: {npts} points, rates {rmin:.1e}-{rmax:.1e}, rho {rho_min:.0f}-{rho_max:.0f}, "
              f"best P = {P_grid[i]:.3f}, rms {rms[i]:.3f}; rms at P = 1, 1.5, 2: "
              + ", ".join(f"{np.interp(p, P_grid, rms):.3f}" for p in (1.0, 1.5, 2.0)))
        ax.plot(P_grid, rms, color=col, lw=1.7, zorder=3, solid_capstyle="round")
        ax.plot([P_grid[i]], [rms[i]], "o", color=col, ms=6, mec="white", mew=1.1, zorder=5)
        m = (P_grid >= Z_X[0] - 0.005) & (P_grid <= Z_X[1] + 0.005)
        zin.plot(P_grid[m], rms[m], color=col, lw=1.5, zorder=3, solid_capstyle="round")
        zin.plot([P_grid[i], P_grid[i]], [Z_Y[0], rms[i]], color=col, lw=0.8, ls=(0, (1, 1.5)), zorder=2)
        zin.plot([P_grid[i]], [rms[i]], "o", color=col, ms=5.5, mec="white", mew=1.0, zorder=5)
        ends.append((rms[-1], B, col))
    zin.set_xlim(*Z_X)
    zin.set_ylim(*Z_Y)
    zin.set_xticks([1.45, 1.50, 1.55])
    zin.set_xticklabels([r"$1.45$", r"$1.50$", r"$1.55$"])
    zin.set_yticks([0.1, 0.2, 0.3, 0.4])
    zin.set_yticklabels([r"$0.1$", r"$0.2$", r"$0.3$", r"$0.4$"])
    zin.tick_params(labelsize=7, length=2, pad=1.5, colors=GREY, labelcolor=INK)
    for side in ("top", "right", "bottom", "left"):
        zin.spines[side].set_visible(True)
        zin.spines[side].set_color("#9a9a9a")
        zin.spines[side].set_linewidth(0.6)
    # the window on the valley floor and its links to the magnified view
    ax.add_patch(plt.Rectangle((Z_X[0], Z_Y[0]), Z_X[1] - Z_X[0], Z_Y[1] - Z_Y[0], fill=False, ec="#9a9a9a",
                               lw=0.6, zorder=4))
    for xa, xb in ((Z_X[0], 1.10), (Z_X[1], 1.78)):
        ax.plot([xa, xb], [Z_Y[1], 1.24], color="#9a9a9a", lw=0.6, zorder=2)
    # right-end names, spread apart if two ends are close
    ends.sort()
    ys = [e[0] for e in ends]
    for j in range(1, len(ys)):
        ys[j] = max(ys[j], ys[j - 1] + 0.17)
    for y, (_, B, col) in zip(ys, ends):
        ax.text(2.22, y, rf"$\beta={B}$", color=INK, ha="left", va="center")
    ax.set_xlabel(r"exponent $p$ in $\ln r \sim -\rho\,\mu^{p}$")
    ax.set_ylabel(r"rms misfit of $\ln r$")
    ax.set_yticks([0, 0.5, 1.0, 1.5, 2.0, 2.5])
    return save(fig, "exponent")


# ---------------------------------------------------------------------------------------------------------------
def all_points():
    """(beta, rho, mu, n, E, predicted hazard) for every stored point of beta 9-12 (fixed rule, delta = 0)."""
    rows = []
    for B in (9, 10, 11, 12):
        g, drift, s_eff = rate_model(B)
        D = load(B, SETS[B][2])
        if B == 11:
            dirs = sorted(glob.glob(RESULTS + "blind_b11_s*"))
            files = [d + "/*_rep.csv" for d in dirs]
            extra = load_all(dict(files=files, T=[1500.0] * len(files), fold=SETS[11][2], delta=0.0))
            D = np.vstack([D, extra])
        for rho, mu, n, E in D:
            h = np.exp(lnh(mu, rho, g, drift, s_eff))
            rows.append((B, rho, mu, n, E, h))
    return np.array(rows)


def fig_parity():
    """Predicted against simulated failure rate, every point with at least three late failures, in two groups: near the
    fold (rho >= 1e4, blue) and farther from it (rho <= 4e3, orange); solid: equality; dashed: 1.3 times equality,
    close to the pooled far-side ratios (1.27-1.40 for beta = 9, 10, 12)."""
    A = all_points()
    keep = A[:, 3] >= 3
    print(f"parity: {len(A)} points, {keep.sum()} with n >= 3, failures {A[keep, 3].sum():.0f}")
    groups = [("near", BLUE, "#a9cbf3", lambda rho: rho >= 1e4),
              ("far", ORANGE, "#f9c4a8", lambda rho: rho < 1e4)]
    fig, ax = plt.subplots(figsize=(WIDTH, 3.6))
    lo, hi = 2e-6, 2e-2
    ax.plot([lo, hi], [lo, hi], color=GREY, lw=1.0, zorder=1)
    ax.plot([lo, hi], [1.3 * lo, 1.3 * hi], color=ORANGE, lw=0.9, ls=(0, (4, 2.5)), zorder=1)
    counts = {}
    for name, col, tint, sel in groups[::-1]:            # far first, so that the near points lie on top
        rows = [row for row in A[keep] if sel(row[1])]
        counts[name] = (len(rows), sum(row[3] for row in rows))
        for B, rho, mu, n, E, h in rows:
            r_lo = chi2.ppf(0.025, 2 * n) / 2 / E
            r_hi = chi2.ppf(0.975, 2 * n + 2) / 2 / E
            ax.plot([h, h], [r_lo, r_hi], color=tint, lw=0.9, zorder=2, solid_capstyle="round")
        for B, rho, mu, n, E, h in rows:
            ax.plot([h], [n / E], "o", ms=5.0, mfc=col, mec="white", mew=0.7, zorder=3)
    print(f"parity: near {counts['near'][0]} points ({counts['near'][1]:.0f} failures), "
          f"far {counts['far'][0]} points ({counts['far'][1]:.0f} failures)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    ticks = [1e-5, 1e-4, 1e-3, 1e-2]
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xlabel(r"predicted rate (normal form)")
    ax.set_ylabel(r"simulated rate (channel level)")
    handles = [plt.Line2D([], [], ls="none", marker="o", ms=5.5, mfc=BLUE, mec="white", mew=0.7,
                          label=r"near the fold, $\rho\ge10^4$"),
               plt.Line2D([], [], ls="none", marker="o", ms=5.5, mfc=ORANGE, mec="white", mew=0.7,
                          label=r"farther, $\rho\le4\times10^3$"),
               plt.Line2D([], [], color=GREY, lw=1.0, label="equality"),
               plt.Line2D([], [], color=ORANGE, lw=0.9, ls=(0, (4, 2.5)), label=r"$1.3\times$ equality")]
    ax.legend(handles=handles, loc="upper left", frameon=False, handletextpad=0.3, borderaxespad=0.3)
    return save(fig, "parity")


# ---------------------------------------------------------------------------------------------------------------
AMS_DIRS = [os.environ.get("AMS_VALID", "../../stochastic/splitting/results/valid"), os.environ.get("AMS_TAIL", "../../stochastic/splitting/results/tail")]
AMS_COLOURS = {100000: "#0e3d7e", 10000: BLUE, 1000: ORANGE}


def ams_rows():
    """Rows of ams_summary.csv (stochastic/splitting/ams_analyse.py) of the validation and deep-tail runs (beta 10)."""
    import csv
    rows = []
    for d in AMS_DIRS:
        f = os.path.join(d, "ams_summary.csv")
        if os.path.exists(f):
            for r in csv.DictReader(open(f)):
                rows.append({k: (v if k == "dir" else float(v)) for k, v in r.items()})
    return rows


def fig_ams():
    """Failure rate against the distance mu to the simulator's fold at beta = 10 for rho = 1e5, 1e4, 1e3: predictor
    (lines), direct simulation (open circles, 95 % Poisson intervals, ensembles with at least three late failures) and
    AMS (filled diamonds, mean of the runs +- 1.96 standard errors)."""
    g, drift, s_eff = rate_model(10)
    D = load(10, SETS[10][2])
    A = ams_rows()
    fig, ax = plt.subplots(figsize=(WIDTH, 3.4))
    for rho, col in AMS_COLOURS.items():
        dsel = D[(D[:, 0] == rho) & (D[:, 2] >= 3)]
        asel = [r for r in A if int(r["rho"]) == rho]
        mus = list(dsel[:, 1]) + [r["mu"] for r in asel]
        if not mus:
            continue
        grid = np.geomspace(min(mus) / 1.08, max(mus) * 1.08, 80)
        ax.plot(grid, [np.exp(lnh(m, rho, g, drift, s_eff)) for m in grid], color=col, lw=1.1, zorder=1)
        for _, mu, n, E in dsel:
            r_lo = chi2.ppf(0.025, 2 * n) / 2 / E
            r_hi = chi2.ppf(0.975, 2 * n + 2) / 2 / E
            ax.plot([mu, mu], [r_lo, r_hi], color=col, lw=0.8, zorder=2)
            ax.plot([mu], [n / E], "o", ms=4.2, mfc="white", mec=col, mew=1.0, zorder=3)
        for r in asel:
            lo, hi = r["rate"] - 1.96 * r["se"], r["rate"] + 1.96 * r["se"]
            ax.plot([r["mu"], r["mu"]], [max(lo, r["rate"] / 30), hi], color=col, lw=0.8, zorder=2)
            ax.plot([r["mu"]], [r["rate"]], "D", ms=4.6, mfc=col, mec="white", mew=0.6, zorder=4)
        # density label above the upper (near-fold) end of the curve
        x_top = grid[0]
        y_top = np.exp(lnh(x_top, rho, g, drift, s_eff))
        ax.text(x_top, y_top * 3.0, rf"$\rho={rho_tex(rho)[1:-1]}$", color=INK, va="bottom", ha="center")
        print(f"ams figure: rho {rho:.0e}: {len(dsel)} direct ensembles, {len(asel)} AMS points")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(2e-4, 0.4)
    ax.set_ylim(1e-10, 0.1)
    ax.set_xlabel(r"distance to the fold, $\mu=\alpha-\alpha_{\mathrm{sim}}$")
    ax.set_ylabel(r"failure rate $r$")
    handles = [plt.Line2D([], [], color=GREY, lw=1.1, label="predicted"),
               plt.Line2D([], [], ls="none", marker="o", ms=4.2, mfc="white", mec=GREY, mew=1.0,
                          label="direct simulation"),
               plt.Line2D([], [], ls="none", marker="D", ms=4.6, mfc=GREY, mec="white", mew=0.6,
                          label="splitting (AMS)")]
    ax.legend(handles=handles, loc="lower left", frameon=False, handletextpad=0.3, borderaxespad=0.3)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    return save(fig, "ams")


# ---------------------------------------------------------------------------------------------------------------
def ratio_table():
    """Near-fold SPDE/model ratios with profile intervals per (beta, rho) and pooled per rho (ratio_by_rho.py)."""
    from replicate_analyse import FOLDS, pooled
    acc = {}
    for B in (9, 10, 11, 12):
        g, drift, s_eff = rate_model(B)
        sets = []
        if B == 11:
            sets.append(pooled([RESULTS + "blind_b11"] + sorted(glob.glob(RESULTS + "blind_b11_s*")), 15.369185))
        else:
            sets.append(load(B, SETS[B][2]))
        if B == 10:
            for name, fold in FOLDS.items():
                sets.append(pooled([RESULTS + f"conv_{name}"] + sorted(glob.glob(RESULTS + f"conv_{name}_s*")), fold))
        for D in sets:
            for rho, mu, n, E in D:
                if rho < 1e4:
                    continue
                h = np.exp(lnh(mu, rho, g, drift, s_eff))
                a = acc.setdefault((B, rho), [0.0, 0.0])
                a[0] += n
                a[1] += h * E
    rows = []
    for rho in (1e5, 3e4, 1e4):
        N = Ee = 0.0
        for B in (9, 10, 11, 12):
            n, e = acc[(B, rho)]
            N += n
            Ee += e
            rows.append((rho, B, n, *prof_ci(np.array([n]), np.array([e]))))
        rows.append((rho, 0, N, *prof_ci(np.array([N]), np.array([Ee]))))
    return rows


def fig_ratio_rho():
    """Forest plot of the near-fold ratio simulated/predicted, by rho and beta (beta 0 = pooled)."""
    rows = ratio_table()
    fig, ax = plt.subplots(figsize=(WIDTH, 3.9))
    ax.axvspan(0.9, 1.1, color="#f0f0f0", lw=0, zorder=0)
    y = 0.0
    yticks, ylabels = [], []
    group_top = y + 0.6
    for rho, B, n, f, lo, hi in rows:
        pooled_row = B == 0
        if pooled_row:
            # diamond spanning the pooled 95 % interval, centred on the pooled ratio
            ax.fill([lo, f, hi, f], [y, y + 0.32, y, y - 0.32], color=INK, lw=0, zorder=3)
        else:
            ax.plot([lo, hi], [y, y], color=BLUE, lw=1.1, zorder=2, solid_capstyle="round")
            ax.plot([f], [y], "o", color=BLUE, ms=5, mec="white", mew=0.9, zorder=3)
        yticks.append(y)
        ylabels.append(rf"$\rho={rho_tex(rho)[1:-1]}$, all $\beta$" if pooled_row else rf"$\beta={B}$")
        print(f"ratio: rho {rho:.0e} {'all' if pooled_row else f'beta {B}'}: n = {n:.0f}, {f:.3f} [{lo:.3f}-{hi:.3f}]")
        if pooled_row:
            # light band behind every second rho group
            if rho == 3e4:
                ax.axhspan(y - 0.6, group_top, color="#f6f8fb", lw=0, zorder=-1)
            group_top = y - 1.0
        y -= 1.6 if pooled_row else 1.0
    ax.axvline(1.0, color=GREY, lw=0.8, zorder=1)
    ax.text(1.05, 1.15, r"$\pm10\,\%$", color=GREY, ha="center", va="bottom")
    ax.set_ylim(y + 1.0, 1.6)
    ax.set_yticks(yticks)
    ax.set_yticklabels(ylabels)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel(r"simulated rate / predicted rate (95\,\% interval)")
    ax.set_xlim(0.85, 1.3)
    return save(fig, "ratio_rho")


# ---------------------------------------------------------------------------------------------------------------
def tint(colour, f):
    """Opaque mixture of a colour with white (fraction f of the colour); EPS has no transparency."""
    from matplotlib.colors import to_rgb
    return tuple(1.0 - f * (1.0 - c) for c in to_rgb(colour))


def fig_path_scaling():
    """Diverging stem chart: ln(simulated / predicted rate), pooled per rho, against the mean half-width q_f =
    sqrt(mu / kappa) of the escape path, for both models; stems from zero, light bars = 95 % profile intervals,
    dashed = Poisson fit ln(ratio) = a q_f through the origin (path_scaling.py, post hoc)."""
    from path_scaling import first_model, fit, second_model
    fig, ax = plt.subplots(figsize=(WIDTH, 2.9))
    ax.axhline(0.0, color=GREY, lw=0.8, zorder=1)
    from matplotlib.lines import Line2D
    handles = []
    series = (("first model", first_model(), BLUE, 0.0015), ("second model", second_model(), ORANGE, -0.0015))
    for name, pts, colour, dx in series:
        a, lo, hi, _, _ = fit(pts)
        for rho in sorted({p[1] for p in pts}):
            P = [p for p in pts if p[1] == rho]
            f, flo, fhi = prof_ci(np.array([p[3] for p in P], float), np.array([p[4] for p in P]))
            qm = np.average([p[2] for p in P], weights=[max(p[3], 1) for p in P]) + dx
            ax.plot([qm, qm], [np.log(flo), np.log(fhi)], color=tint(colour, 0.22), lw=4.5,
                    solid_capstyle="butt", zorder=2)
            ax.plot([qm, qm], [0.0, np.log(f)], color=colour, lw=1.0, zorder=3)
            ax.plot([qm], [np.log(f)], "o", color=colour, ms=5, mec="white", mew=0.9, zorder=4)
            print(f"path scaling: {name} rho {rho:.0f}: q_f {qm - dx:.3f}, ratio {f:.3f} [{flo:.3f}, {fhi:.3f}]")
        xx = np.linspace(0.0, 0.18, 50)
        ax.plot(xx, a * xx, "--", color=colour, lw=1.0, zorder=2)
        sign = "+" if a > 0 else "-"
        handles.append(Line2D([], [], color=colour, ls="--", lw=1.0, marker="o", ms=5, mec="white", mew=0.9,
                              label=rf"{name}, fit ${sign}{abs(a):.1f}\,q_f$"))
        print(f"path scaling: {name}: a = {a:.2f} [{lo:.2f}, {hi:.2f}]")
    ax.legend(handles=handles, loc="upper left", frameon=False, handlelength=2.4)
    ax.set_xlim(0.0, 0.18)
    ax.set_xticks([0.0, 0.05, 0.10, 0.15])
    ax.set_xticklabels(["0", "0.05", "0.10", "0.15"])
    ax.set_xlabel(r"half-width of the escape path, $q_f=\sqrt{\mu/\kappa}$")
    ax.set_ylabel(r"$\ln(r_{\mathrm{sim}}/r_{\mathrm{pred}})$")
    return save(fig, "path_scaling")


# ---------------------------------------------------------------------------------------------------------------
def fit_delta(D, g, drift, s_eff, grid):
    """Maximum-likelihood fold shift delta (mu -> mu - delta/rho) for the points of one rho; profile 95 % interval.
    The Poisson log-likelihood is evaluated on the coarse grid, then on a 0.5 step around the part of the coarse
    grid that lies within 3 log-likelihood units of the maximum."""
    rho, mu, n, E = D.T

    def loglik(d):
        h = np.array([np.exp(lnh(m - d / R, R, g, drift, s_eff)) for m, R in zip(mu, rho)])
        lam = h * E
        return np.sum(n * np.log(lam) - lam)

    coarse = np.array([loglik(d) for d in grid])
    near = grid[coarse >= coarse.max() - 3.0]
    fine = np.arange(near.min() - 5.0, near.max() + 5.0 + 1e-9, 0.5)
    ll = np.array([loglik(d) for d in fine])
    i = np.argmax(ll)
    inside = fine[ll >= ll[i] - 1.92]
    return fine[i], inside.min(), inside.max()


def fig_noise_scheme():
    """Apparent fold shift delta/rho fitted per rho, reflected chemical Langevin against binomial channel updates."""
    g, drift, s_eff = rate_model(10)
    sets = {"reflected Langevin": [RESULTS + "fine/*_rep.csv", RESULTS + "high/a*_rep.csv"],
            "binomial": [RESULTS + "binscan2/*_rep.csv"]}
    # each scheme referenced to its own noise-free fold at dt = 0.005: Euler update of H (the CLE runs, hscheme 0)
    # 14.08734, exponential update (mean of the binomial scheme) 14.08680 (results/detfold, detfold2; Section 8.3 of the paper)
    folds = {"reflected Langevin": 14.08734, "binomial": FOLD_B10}
    rhos = (1000, 2000, 4000, 10000, 30000)
    grid = np.arange(-60.0, 261.0, 5.0)
    out = {}
    for name, files in sets.items():
        D = load_all(dict(files=files, T=[1000.0] * len(files), fold=folds[name], delta=0.0))
        for rho in rhos:
            Dr = D[D[:, 0] == rho]
            if len(Dr) < 2:
                continue
            d, dlo, dhi = fit_delta(Dr, g, drift, s_eff, grid)
            out[(name, rho)] = (d, dlo, dhi)
            print(f"noise scheme: {name:18s} rho {rho:6d}: {len(Dr)} points, delta = {d:.0f} [{dlo:.0f}, {dhi:.0f}], "
                  f"shift delta/rho = {d / rho:.2e}")
    from matplotlib.patches import FancyBboxPatch, Rectangle
    YLO, YHI = -14.0, 140.0
    fig, ax = plt.subplots(figsize=(WIDTH, 2.8))
    xs = np.arange(len(rhos))
    width, gap = 0.34, 0.05
    ax.set_xlim(-0.6, len(rhos) - 0.4)
    ax.set_ylim(YLO, YHI)
    # a light band behind every second rho group
    for x in xs[1::2]:
        ax.axvspan(x - 0.5, x + 0.5, color="#f7f7f7", lw=0, zorder=-1)
    # rounded data ends: the corner radius is given in x units and corrected for the aspect of the axes
    fig.canvas.draw()
    bb = ax.get_window_extent()
    aspect = ((YHI - YLO) / bb.height) / ((len(rhos) - 0.4 + 0.6) / bb.width)
    radius = 0.07
    dark = {ORANGE: "#9c3e10", BLUE: "#123f78"}
    for k, (name, col) in enumerate((("reflected Langevin", ORANGE), ("binomial", BLUE))):
        for x, rho in zip(xs, rhos):
            if (name, rho) not in out:
                continue
            d, dlo, dhi = out[(name, rho)]
            xc = x + (k - 0.5) * (width + gap)
            x0 = xc - width / 2
            h = abs(d)
            y0 = min(d, 0.0)
            if h > 2 * radius * aspect:
                ax.add_patch(FancyBboxPatch((x0, y0), width, h, boxstyle=f"round,pad=0,rounding_size={radius}",
                                            mutation_aspect=aspect, fc=col, ec=col, lw=0.3, zorder=2))
                # square corners at the baseline (edge in the face colour, so that no seam shows)
                y_sq = y0 if d >= 0 else y0 + h / 2
                ax.add_patch(Rectangle((x0, y_sq), width, h / 2, fc=col, ec=col, lw=0.3, zorder=2))
            else:
                ax.add_patch(Rectangle((x0, y0), width, h, fc=col, ec="none", zorder=2))
            ax.plot([xc, xc], [dlo, dhi], color=dark[col], lw=1.0, zorder=3, solid_capstyle="round")
            ax.text(xc, max(dhi, 0.0) + 3.0, rf"${d:.0f}$", color=INK, ha="center", va="bottom", fontsize=7.5,
                    zorder=4)
    ax.axhline(0.0, color=GREY, lw=0.8, zorder=2.5)
    ax.set_xticks(xs)
    ax.set_xticklabels([rho_tex(r) for r in rhos])
    ax.tick_params(axis="x", length=0)
    ax.set_yticks(range(0, 140, 20))
    ax.set_xlabel(r"channel density $\rho$")
    ax.set_ylabel(r"fitted fold shift $\delta$ (units of $1/\rho$)")
    handles = [FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0,rounding_size=0.25", fc=c, ec="none")
               for c in (ORANGE, BLUE)]
    ax.legend(handles, ["reflected Langevin", "binomial updates"], loc="upper right", frameon=False,
              handlelength=1.1, handleheight=0.9)
    return save(fig, "noise_scheme")


# ---------------------------------------------------------------------------------------------------------------
KYMO = "../../analysis/kymograph/results/"   # written by analysis/kymograph/run_kymo.sh (seed 901, rho = 1e4, beta = 10)


GLOW_TOP = 1.75     # C drawn white in Figs. 3 and 4


def glow_cmap():
    """Colour map of Figs. 3 and 4: dark blue background, blue, light blue, white at C = GLOW_TOP."""
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("glow", ["#050b16", "#0d2f63", "#1f6fd6", "#6fc3ff", "#e8f7ff", "#ffffff"])


def lab_frame(d):
    """Lab-frame cell positions of every stored frame of a snapshot record (initial peak at x = 0)."""
    k = np.arange(d["C"].shape[1])
    return d["shift"][:, None] + k[None, :] * d["dx_out"] - d["im0"] * d["dx"]


def fig_kymograph(rep=13):
    """One channel-level realisation at rho = 1e4, beta = 10, alpha = 14.095170: C in the frame that moves with the
    noise-free pulse of the same scheme, from t = 0 until the pulse has failed."""
    det = np.load(KYMO + "det_rep0.npz")
    x_det = lab_frame(det)[np.arange(len(det["t"])), det["C"].argmax(axis=1)]
    late = det["t"] >= 100
    c0 = np.polyfit(det["t"][late], x_det[late], 1)[0]

    d = np.load(KYMO + f"noisy_rep{rep}.npz")
    t = d["t"]
    xi_cells = lab_frame(d) - c0 * t[:, None]
    xi = np.arange(-12.0, 5.0 + 1e-9, 0.05)
    field = np.array([np.interp(xi, xi_cells[j], d["C"][j], left=np.nan, right=np.nan) for j in range(len(t))])
    tf = np.genfromtxt(KYMO + "noisy_rep.csv", delimiter=",", names=True)["tfail"][rep]
    peak = xi_cells[np.arange(len(t)), d["C"].argmax(axis=1)]
    print(f"kymograph: noise-free speed c0 = {c0:.4f}; rep {rep} fails at t = {tf:.0f}; "
          f"peak position x - c0 t at t = 100, 400, 800: {peak[100]:.2f}, {peak[400]:.2f}, {peak[800]:.2f}")

    # same colour scale as the snapshot figure (fig_pulse_strip): dark background, C = 1.75 white
    cmap = glow_cmap()
    cmap.set_bad(cmap(0.0))
    fig, ax = plt.subplots(figsize=(WIDTH, 2.4))
    im = ax.imshow(field.T, origin="lower", aspect="auto", cmap=cmap, vmin=0.0, vmax=GLOW_TOP, interpolation="none",
                   extent=[t[0] - 0.5, t[-1] + 0.5, xi[0] - 0.025, xi[-1] + 0.025])
    ax.set_facecolor(cmap(0.0))
    ax.axhline(0.0, color="#8ea3bd", lw=0.7, ls=(0, (3, 2.5)), zorder=3)
    ax.text(640, 0.55, "noise-free pulse", color="#b9c8da", ha="center", va="bottom")
    j_f = int(np.argmin(np.abs(t - tf)))
    ax.plot([tf], [peak[j_f]], "o", ms=5.5, mfc="none", mec="#ff9a52", mew=1.1, zorder=4)
    ax.text(tf - 14, peak[j_f] - 2.6, rf"failure at $t={tf:.0f}$", color="#ffd2b0", ha="right", va="center")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_xlim(0, 850)
    ax.set_ylim(xi[0], xi[-1])
    ax.set_xlabel(r"time $t$")
    ax.set_ylabel(r"position $x-c_0t$")
    cb = fig.colorbar(im, ax=ax, pad=0.03, fraction=0.06)
    cb.set_label(r"calcium $C$")
    cb.set_ticks([0.0, 0.5, 1.0, 1.5])
    cb.outline.set_visible(False)
    return save(fig, "kymograph")


# ---------------------------------------------------------------------------------------------------------------
def fig_pulse_strip(snap_times=(780.0, 795.0, 810.0, 820.0, 828.0, 832.0, 833.2, 833.6, 834.0),
                    x_from=1000.0, x_to=1086.0):
    """Filmstrip of the failing pulse (same trajectory as the kymograph: rho = 1e4, beta = 10, alpha = 14.095170,
    replicate 13 of seed 901; recorded failure t = 833): at each chosen time the calcium C(x) along the cable is shown
    as a glowing strip on a dark background: along the centre line of each strip the colour is C (colour bar); across
    the strip the brightness falls off like a tube, and a soft halo (a blurred copy, taken where it is brighter) is
    added for display only.  The pulse moves to the right, slows down, dims and is gone.  Simulation output, not an
    image of a cell.  Data: fine_rep13.npz (run_kymo_fine.sh, frames every 0.1 from t = 760)."""
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from scipy.ndimage import gaussian_filter
    c_top = GLOW_TOP
    d = np.load(KYMO + "fine_rep13.npz")
    xl = lab_frame(d)
    xg = np.arange(x_from, x_to + 1e-9, 0.05)
    cmap = glow_cmap()
    ny = 60
    yy = np.linspace(-1.0, 1.0, ny)
    tube = np.exp(-(yy / 0.45) ** 2)[:, None]       # cross-section: brighter along the axis of the strip
    px = (x_to - x_from) / (len(xg) - 1)
    n = len(snap_times)
    gap, h = 0.35, 1.0
    fig, ax = plt.subplots(figsize=(WIDTH, 3.4))
    for k, ts in enumerate(snap_times):
        j = int(np.argmin(np.abs(d["t"] - ts)))
        c = np.interp(xg, xl[j], d["C"][j])
        core = np.clip(c / c_top, 0.0, 1.0)[None, :] * tube
        halo = gaussian_filter(core, sigma=(ny / 6.0, 1.2 / px))   # soft glow around the bright core
        img = np.maximum(core, halo)                                 # the centre line keeps C wherever C is brighter
        y0 = (n - 1 - k) * (h + gap)
        # interpolation "none": the image is embedded as is (fine enough: 1721 x 60 pixels per strip); resampling would
        # add a transparency mask, which pdftops turns into a rasterised EPS page
        ax.imshow(img, extent=[x_from, x_to, y0, y0 + h], cmap=cmap, vmin=0.0, vmax=1.0, aspect="auto",
                  interpolation="none", origin="lower")
        print(f"strip t {d['t'][j]:.1f}: peak {c.max():.2f} at x {xg[np.argmax(c)]:.1f}")
    ax.set_xlim(x_from, x_to)
    ax.set_ylim(-gap, n * (h + gap))
    ax.set_yticks([(n - 1 - k) * (h + gap) + h / 2 for k in range(n)])
    ax.set_yticklabels([rf"${t:g}$" for t in snap_times])
    ax.tick_params(axis="y", length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.set_xlabel(r"position $x$")
    ax.set_ylabel(r"time $t$")
    cb = fig.colorbar(ScalarMappable(Normalize(0.0, c_top), cmap), ax=ax, fraction=0.035, pad=0.025, aspect=30,
                      ticks=[0.0, 0.5, 1.0, 1.5])
    cb.set_label(r"calcium $C$", labelpad=3)
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=2)
    fig.savefig(os.path.join(OUT_DIR, "pulse_strip.png"), dpi=300)
    return save(fig, "pulse_strip")


# ---------------------------------------------------------------------------------------------------------------
def fig_escape():
    """Fan chart of the speed of failing pulses before collapse at rho = 1e4 (SPDE quantile bands and median) with the
    one-mode reduction (median and 10/90 % lines), plus the SPDE medians at rho = 1e5 and 1e3, all in fold units.
    Reads audit/escape_paths.npz (escape_paths.py: SPDE traces of run_escape.sh, time-step speed offset removed) and
    audit/escape_1d.npz (escape_1d.py: the reduction, same speed estimator and alignment)."""
    E = np.load("audit/escape_paths.npz")
    Rd = np.load("audit/escape_1d.npz")
    c_fold = 1.24492                     # speed at the Newton fold, beta = 10
    g, kappa = 0.7415, 2.0230            # Table 2
    keys = ["14.088258_100000", "14.095170_10000", "14.135542_1000"]
    fan = 1                              # rho = 1e4
    fig, ax = plt.subplots(figsize=(WIDTH, 3.3))
    scaled = {}
    for i, key in enumerate(keys):
        mu, rho, c_s, c_u = E["meta"][i][:4]
        q_s = c_s - c_fold
        scale = g * kappa * q_s
        grid = E[key][0]
        scaled[key] = (grid * scale, (E[key + "_paths"] - c_fold) / q_s, (Rd[key + "_paths"] - c_fold) / q_s,
                       rho, (c_u - c_fold) / q_s)
        print(f"escape: rho {rho:.0e}, mu {mu:.6f}: {len(E[key + '_paths'])} SPDE and {len(Rd[key + '_paths'])} "
              f"reduction paths; q_s {q_s:.4f}, slow pulse at {(c_u - c_fold) / q_s:+.3f} q_s, time unit "
              f"1/(g kappa q_s) = {1 / scale:.1f}")
    x, P, Q, rho, y_u = scaled[keys[fan]]
    keep = x >= -3.0
    x = x[keep]
    with np.errstate(all="ignore"):
        p10, p25, p50, p75, p90 = np.nanpercentile(P[:, keep], [10, 25, 50, 75, 90], axis=0)
        r10, r50, r90 = np.nanpercentile(Q[:, keep], [10, 50, 90], axis=0)
    # region past the slow pulse (from where the pulse collapses), tinted warm
    ax.axhspan(-6.6, y_u, color="#fff2ea", lw=0, zorder=-1)
    ax.text(-2.96, -6.45, "past the slow pulse", color="#b4572a", ha="left", va="bottom")
    ax.fill_between(x, p10, p90, color="#e4e9f0", lw=0, zorder=0)
    ax.fill_between(x, p25, p75, color="#c5d0de", lw=0, zorder=0)
    ax.plot(x, r10, color=GREY, lw=0.7, ls=(0, (3, 2)), zorder=2)
    ax.plot(x, r90, color=GREY, lw=0.7, ls=(0, (3, 2)), zorder=2)
    ax.plot(x, r50, color=INK, lw=1.1, ls=(0, (3, 2)), zorder=4)
    for i, key in enumerate(keys):
        xs, Ps, _, rho_i, _ = scaled[key]
        k = xs >= -3.0
        with np.errstate(all="ignore"):
            med = np.nanmedian(Ps[:, k], axis=0)
        ax.plot(xs[k], med, color=rho_colour(rho_i), lw=1.6 if i == fan else 1.0, zorder=3 if i == fan else 2.5)
    ax.axhline(1.0, color=GREY, lw=0.7, zorder=1)
    ax.axhline(y_u, color=GREY, lw=0.7, ls=(0, (1, 1.5)), zorder=1)
    ax.text(-0.04, 1.08, "stable pulse", color=GREY, va="bottom", ha="right")
    ax.text(-2.96, y_u + 0.1, "slow pulse", color=GREY, va="bottom", ha="left")
    from matplotlib.patches import Patch
    handles = [Patch(facecolor="#c5d0de", label=r"$\rho=10^4$: 25--75\,\%"),
               Patch(facecolor="#e4e9f0", label=r"$\rho=10^4$: 10--90\,\%")]
    for i, key in enumerate(keys):
        rho_i = scaled[key][3]
        handles.append(ax.plot([], [], color=rho_colour(rho_i), lw=1.6 if i == fan else 1.0,
                               label=rf"median, $\rho={rho_tex(rho_i)[1:-1]}$")[0])
    handles.append(ax.plot([], [], color=INK, lw=1.1, ls=(0, (3, 2)), label="reduction, median")[0])
    handles.append(ax.plot([], [], color=GREY, lw=0.7, ls=(0, (3, 2)), label=r"reduction, 10, 90\,\%")[0])
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.0, 0.07), frameon=False, handlelength=2.2,
              fontsize=7.5, labelspacing=0.3)
    ax.set_xlim(-3.0, 0.0)
    ax.set_ylim(-6.6, 2.0)
    ax.set_yticks(np.arange(-6, 3, 1))
    ax.set_xlabel(r"time before collapse, $(t-t_c)\,g\kappa q_s$")
    ax.set_ylabel(r"speed deviation $q/q_s$")
    return save(fig, "escape")


FIGURES = {"branch": fig_branch, "survival": fig_survival, "exponent": fig_exponent, "parity": fig_parity,
           "ratio_rho": fig_ratio_rho, "path_scaling": fig_path_scaling, "noise_scheme": fig_noise_scheme, "kymograph": fig_kymograph,
           "escape": fig_escape, "pulse_strip": fig_pulse_strip, "ams": fig_ams}

if __name__ == "__main__":
    names = sys.argv[1:] or list(FIGURES)
    for name in names:
        FIGURES[name]()
