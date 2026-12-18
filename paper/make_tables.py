"""Tables 1-4 of the MATCOM manuscript as LaTeX files in paper/tables/ (Table 5, the computational cost, is typed in
main.tex from analysis/cost/results/cost.txt).

    python3 make_tables.py

Table 1  model and numerical parameters (values as in stochastic/spde/spde.cpp and deterministic/continuation/newton.cpp);
Table 2  fold and normal-form coefficients for beta = 9-12, computed here from the stored branches and branch
         tables of analysis/reduction (s0branch_b*.txt);
Table 3  the beta = 11 test with predictions fixed before the simulations (records/BLIND_B11_PREDICTIONS.txt and the
         seed-4 runs in stochastic/spde/results/blind_b11), recomputed here;
Table 4  convergence of the failure rate in dt, dx and L at beta = 10, read from records/REPLICATE_RESULTS.txt
         (all replicate batches pooled per configuration) and records/CONV_RESULTS.txt (own folds).
Every table spans the text width (tabular* with \\extracolsep{\\fill}); numbers are decimal-aligned (siunitx S).
"""
import glob
import os
import re
import sys

import numpy as np

PAPER = os.path.dirname(os.path.abspath(__file__))
T01 = os.path.join(PAPER, "..", "analysis", "reduction")
RECORDS = os.path.join(PAPER, "..", "records")
OUT = os.path.join(PAPER, "tables")
sys.path.insert(0, T01)
os.chdir(T01)

from frozen_compare import branch, tables  # noqa: E402
from recompute_existing import prof_ci  # noqa: E402
from replicate_analyse import FOLDS  # noqa: E402

OWN_FOLD = {9: 12.79553, 10: 14.08680, 11: 15.369185, 12: 16.64373}   # simulator folds, dt = 0.005 (Section 5.1 of the paper)
T0 = 50.0


def write(name, body):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, name), "w") as f:
        f.write(body)
    print("wrote", os.path.join(OUT, name))


def head(spec):
    return "\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}%s@{}}\n\\toprule\n" % spec


TAIL = "\\bottomrule\n\\end{tabular*}\n"


# ---------------------------------------------------------------------------------------------------------------
def table_params():
    rows = [
        (r"$J_{\mathrm{in}}$", "0.02", r"basal calcium influx"),
        (r"$\alpha$", r"12.8--16.7", r"release strength (control parameter)"),
        (r"$k_P$", "1", r"IP$_3$ constant of the release"),
        (r"$k_A$", "0.4", r"calcium activation constant of the release"),
        (r"$\beta$", r"9--12", r"pump strength"),
        (r"$k_S$", "0.25", r"pump constant"),
        (r"$\eta_C$", "0.001", r"linear calcium removal"),
        (r"$\gamma$", "4.2", r"stimulated IP$_3$ production"),
        (r"$I$", "1", r"stimulus"),
        (r"$\nu$", "0.024", r"calcium-dependent IP$_3$ production"),
        (r"$k_C$", "0.08", r"calcium constant of the IP$_3$ production"),
        (r"$\eta_P$", "0.001", r"IP$_3$ degradation"),
        (r"$\varepsilon_H$", "1000", r"time scale of channel switching"),
        (r"$m_P$, $K_P$", r"30, $10^4$", r"IP$_3$ effect on recovery"),
        (r"$r_C$, $k_R$", "300, 1", r"calcium effect on both switching rates"),
        (r"$k_H$", "0.15", r"calcium constant of inactivation"),
        (r"$D_C$, $D_P$", "1, 1", r"diffusion coefficients (length unit: $D_C=1$)"),
        (r"$\rho$", r"$10^3$--$10^5$", r"channels per unit length"),
        (r"$\Delta x$, $L$", "0.05, 300", r"grid spacing and length of the moving window"),
        (r"$\Delta t$", "0.005", r"time step"),
        (r"$C_{\mathrm{fail}}$, $T_{\mathrm{dead}}$", "0.3, 5", r"failure: peak of $C$ below $C_{\mathrm{fail}}$ for $T_{\mathrm{dead}}$"),
    ]
    body = head("lll") + "Symbol & Value & Role \\\\\n\\midrule\n"
    body += "".join("%s & %s & %s \\\\\n" % r for r in rows)
    write("tab_params.tex", body + TAIL)


# ---------------------------------------------------------------------------------------------------------------
def table_coeffs():
    lines = []
    for B in (9, 10, 11, 12):
        br = np.genfromtxt(f"../../deterministic/continuation/results/beta{B}/branch_dx=0.05_L=300.csv", delimiter=",", names=True)
        o = np.argsort(br["c"])
        cb, ab = br["c"][o], br["alpha"][o]
        k = np.argmin(ab)
        cf = np.polyfit(cb[k - 10:k + 11], ab[k - 10:k + 11], 2)
        c_star = -cf[1] / (2 * cf[0])
        a_star = np.polyval(cf, c_star)
        kappa = cf[0]
        tb = tables(B)
        g0 = np.interp(0.0, tb[:, 0], tb[:, 3])
        s0 = np.interp(0.0, tb[:, 0], tb[:, 4])
        near = np.abs(tb[:, 0]) < 0.06
        lam_slope = np.polyfit(tb[near, 0], tb[near, 1], 1)[0]
        g_loc = -lam_slope / (2 * kappa)
        print(f"beta {B}: alpha* {a_star:.5f} c* {c_star:.4f} kappa {kappa:.4f} own fold {OWN_FOLD[B]:.5f} "
              f"g0 {g0:.4f} g_local {g_loc:.4f} S_eff(0) {s0:.3f}")
        lines.append(f"{B} & {a_star:.4f} & {c_star:.3f} & {kappa:.3f} & {OWN_FOLD[B]:.4f} & {g0:.3f} & "
                     f"{s0:.2f} \\\\\n")
    body = head("S[table-format=2.0] S[table-format=2.4] S[table-format=1.3] S[table-format=1.3] "
                "S[table-format=2.4] S[table-format=1.3] S[table-format=1.2]")
    body += (r"{$\beta$} & {$\alpha^*$} & {$c^*$} & {$\kappa$} & {$\alpha_{\mathrm{sim}}$} & {$g$} & "
             r"{$\Seff(0)$} \\" + "\n\\midrule\n")
    write("tab_coeffs.tex", body + "".join(lines) + TAIL)


# ---------------------------------------------------------------------------------------------------------------
def table_blind(pred_file="BLIND_B11_PREDICTIONS.txt", pattern="blind_b11/*_rep.csv", out="tab_blind.tex",
                label="beta 11"):
    """One test with predictions fixed in advance: every ensemble file matching `pattern` (several seeds of the same
    point are pooled), against the predictions in records/`pred_file`."""
    pred = {}
    for ln in open(os.path.join(RECORDS, pred_file)):
        if ln.startswith("#") or not ln.strip():
            continue
        rho, mu, a, hs, hc, kind = ln.split()
        pred[(int(rho), a)] = (float(mu), float(hs), float(hc), kind)
    acc = {}
    for f in sorted(glob.glob("../../stochastic/spde/results/" + pattern)):
        a, rho = re.search(r"a([0-9.]+)_rho([0-9]+)_rep", f).groups()
        t = np.genfromtxt(f, delimiter=",", names=True)["tfail"]
        cens = t < 0
        tt = np.where(cens, 1500.0, t)
        if ((~cens) & (t < T0)).sum() > 19:     # data rule of both tests: ensembles with <= 19 early failures
            continue
        late = int(((~cens) & (t >= T0)).sum())
        expo = (tt[tt >= T0] - T0).sum()
        n0, e0, k0 = acc.get((int(rho), a), (0, 0.0, 0))
        acc[(int(rho), a)] = (n0 + late, e0 + expo, k0 + 1)
    rows = {"near": [], "far": []}
    pooled_n, pooled_e = [], []
    for (rho, a), (late, expo, nb) in acc.items():
        mu, hs, hc, kind = pred[(rho, a)]
        r_obs = late / expo
        rows[kind].append((rho, mu, hs, hc, late, r_obs, r_obs / hs))
        if kind == "near":
            pooled_n.append(late)
            pooled_e.append(expo * hs)
    f, lo, hi = prof_ci(np.array(pooled_n), np.array(pooled_e))
    print(f"{label} near-fold pooled: {len(pooled_n)} points, {sum(acc[k][2] for k in acc)} ensembles, "
          f"n = {sum(pooled_n)}, ratio {f:.3f} [{lo:.3f}, {hi:.3f}]")
    far_n = [r[4] for r in rows["far"]]
    far_e = [r[4] / r[6] for r in rows["far"]]
    if far_n:
        f, lo, hi = prof_ci(np.array(far_n), np.array(far_e))
        print(f"{label} far pooled: n = {sum(far_n)}, ratio {f:.3f} [{lo:.3f}, {hi:.3f}]")

    def fmt(r):
        rho, mu, hs, hc, n, ro, ratio = r
        e = int(np.floor(np.log10(rho)))
        m = int(round(rho / 10**e))
        rho_s = rf"$10^{{{e}}}$" if m == 1 else rf"${m}\times10^{{{e}}}$"
        return (f"{rho_s} & {mu:.5f} & {hs * 1e4:.2f} & {hc * 1e4:.2f} & {n:d} & {ro * 1e4:.2f} & {ratio:.2f} \\\\\n")
    body = head("l S[table-format=1.5] S[table-format=2.2] S[table-format=2.2] S[table-format=3.0] "
                "S[table-format=2.2] S[table-format=1.2]")
    body += (r"{$\rho$} & {$\mu$} & {$r_{\mathrm{pred}}$} & {$r_{\mathrm{const}}$} & {$n$} & {$r_{\mathrm{sim}}$} & "
             r"{$r_{\mathrm{sim}}/r_{\mathrm{pred}}$} \\" + "\n\\midrule\n")
    body += "".join(fmt(r) for r in sorted(rows["near"]))
    body += "\\midrule\n" + "".join(fmt(r) for r in sorted(rows["far"]))
    write(out, body + TAIL)


# ---------------------------------------------------------------------------------------------------------------
def table_conv():
    folds = {}
    for ln in open(os.path.join(RECORDS, "CONV_RESULTS.txt")):
        m = re.match(r"(\w+)\s+fold=([0-9.]+)", ln)
        if m:
            folds[m.group(1)] = float(m.group(2))
    rat = {}
    for ln in open(os.path.join(RECORDS, "REPLICATE_RESULTS.txt")):
        m = re.match(r"\s+(dt2|dt|dx|L)\s+rho=\s*(\d+).*rate/base ([0-9.]+) \[([0-9.]+)-([0-9.]+)\]", ln)
        if m:
            rat[(m.group(1), int(m.group(2)))] = tuple(float(v) for v in m.group(3, 4, 5))
        m = re.match(r"\s+(base|dt2|dt|dx|L)\s+rho=\s*(\d+) batches=(\d+) n=\s*(\d+)", ln)
        if m:
            rat[("n", m.group(1), int(m.group(2)))] = int(m.group(4))
    names = {"dt": r"$\Delta t=0.0025$", "dt2": r"$\Delta t=0.00125$", "dx": r"$\Delta x=0.025$", "L": r"$L=600$"}
    folds.update({k: v for k, v in FOLDS.items() if k not in folds})
    body = head("l S[table-format=2.6] S[table-format=1.3] S[table-format=1.2] S[table-format=1.2] "
                "S[table-format=1.3] S[table-format=1.2] S[table-format=1.2]")
    body += (r"& & \multicolumn{3}{c}{$\rho=10^5$} & \multicolumn{3}{c}{$\rho=10^4$} \\" + "\n"
             r"\cmidrule(lr){3-5}\cmidrule(l){6-8}" + "\n"
             r"Change & {$\alpha_{\mathrm{sim}}$} & {Ratio} & {Lower} & {Upper} & {Ratio} & {Lower} & {Upper} \\"
             + "\n\\midrule\n")
    for key in ("dt", "dt2", "dx", "L"):
        if (key, 100000) not in rat or (key, 10000) not in rat:
            print(f"convergence table: no results yet for {key}, row left out")
            continue
        a = rat[(key, 100000)]
        b = rat[(key, 10000)]
        body += (f"{names[key]} & {folds[key]:.6f} & {a[0]:.3f} & {a[1]:.2f} & {a[2]:.2f} & "
                 f"{b[0]:.3f} & {b[1]:.2f} & {b[2]:.2f} \\\\\n")
    print("convergence failures per configuration:", {k: v for k, v in rat.items() if k[0] == "n"})
    write("tab_conv.tex", body + TAIL)


# ---------------------------------------------------------------------------------------------------------------
AMS = os.path.join(PAPER, "..", "stochastic", "splitting", "results")


def table_ams():
    """AMS rates at beta 10 (stochastic/splitting/ams_analyse.py --pool, ams_summary.csv of results/valid and results/tail):
    upper panel the points with direct simulations, lower panel the deep tail."""
    import csv
    panels = []
    for sub in ("valid", "tail"):
        f = os.path.join(AMS, sub, "ams_summary.csv")
        if not os.path.exists(f):
            print(f"AMS table: {f} missing, panel left out")
            continue
        panels.append(sorted(({k: (v if k == "dir" else float(v)) for k, v in r.items()}
                              for r in csv.DictReader(open(f))), key=lambda r: (r["rho"], r["mu"])))

    def sci(x):
        e = int(np.floor(np.log10(x)))
        return f"{x / 10 ** e:.2f}e{e}"

    def rho_cell(rho):
        e = int(np.floor(np.log10(rho) + 1e-9))
        m = rho / 10 ** e
        return f"$10^{{{e}}}$" if abs(m - 1) < 1e-9 else f"${m:.0f}\\times10^{{{e}}}$"

    body = head("l S[table-format=1.5] S[table-format=1.2e-2] S[table-format=2.0] S[table-format=1.2e-2] "
                "S[table-format=1.2] S[table-format=3.0] S[table-format=1.2] S[table-format=1.2]")
    body += (r"{$\rho$} & {$\mu$} & {$r_{\mathrm{AMS}}$} & {s.e.\ (\%)} & {$r_{\mathrm{pred}}$} & "
             r"{$R_{\mathrm{AMS}}$} & {$n$} & {$R_{\mathrm{sim}}$} & {$R_{\mathrm{const}}$} \\" + "\n\\midrule\n")
    for k, rows in enumerate(panels):
        if k:
            body += "\\midrule\n"
        for r in rows:
            direct = r["n"] > 0
            body += (f"{rho_cell(r['rho'])} & {r['mu']:.5f} & {sci(r['rate'])} & "
                     f"{100 * r['se'] / r['rate']:.0f} & {sci(r['pred'])} & {r['rate'] / r['pred']:.2f} & "
                     + (f"{r['n']:.0f} & {r['direct'] / r['pred']:.2f}" if direct else "{} & {}")
                     + f" & {r['pred_c'] / r['pred']:.2f} \\\\\n")
    write("tab_ams.tex", body + TAIL)


# ---------------------------------------------------------------------------------------------------------------
def table_steprule():
    """Time-step rule of Proposition (non-uniform time-step error): sample points of the first model (beta = 10,
    audit/theory_checks.txt, section 5) and design points of the second (audit/atri_theory.txt)."""
    rows = []
    for ln in open(os.path.join(T01, "audit", "theory_checks.txt")):
        m = re.match(r"\s+rho (\S+) mu (\S+) \(X (\S+)\): s_mu (\S+);.*: (\S+); rate factor.*exp\((\S+)\) exact", ln)
        if m:
            rho, mu, X, s, dt, ex = (float(v) for v in m.groups())
            rows.append(("First", rho, mu, X, s, dt, -ex))     # continued minus simulator fold
    keep = {(100000, 0.00058), (30000, 0.0014), (10000, 0.00242), (2000, 0.00576)}
    for ln in open(os.path.join(T01, "audit", "atri_theory.txt")):
        m = re.match(r"rho\s+(\d+) mu (\S+) X\s+(\S+): s_mu\s+(\S+) .*dt for 10 % (\S+); ln factor with the "
                     r"continued fold (\S+);", ln)
        if m and (int(m.group(1)), round(float(m.group(2)), 5)) in keep:
            rho, mu, X, s, dt, fac = (float(v) for v in m.groups())
            rows.append(("Second", rho, mu, X, s, dt, fac))    # continued minus simulator fold
    assert len(rows) == 8, rows
    rows = rows[:4] + sorted(rows[4:], key=lambda r: -r[1])     # both blocks by decreasing rho
    body = head("l c S[table-format=1.5] S[table-format=2.1] S[table-format=-5.0] S[table-format=1.1e-1] "
                "S[table-format=-2.2]")
    body += (r"Model & {$\rho$} & {$\mu$} & {$X$} & {$s_\mu$} & {$\Delta t_{0.1}$} & {$\Delta\ln r$} \\" + "\n"
             + "\\midrule\n")
    for i, (mod, rho, mu, X, s, dt, ex) in enumerate(rows):
        if i == 4:
            body += "\\midrule\n"
        e = int(round(np.log10(rho)))
        rtxt = f"$10^{{{e}}}$" if abs(rho - 10**e) < 1 else f"${rho / 10**int(np.log10(rho)):.0f}\\times10^{{{int(np.log10(rho))}}}$"
        body += f"{mod} & {rtxt} & {mu:.5f} & {X:.1f} & {s:.0f} & {dt:.1e} & {ex:+.2f} \\\\\n"
    write("tab_steprule.tex", body + TAIL)


if __name__ == "__main__":
    table_steprule()
    table_params()
    table_coeffs()
    table_blind()
    table_blind("BLIND_EPS1500_PREDICTIONS.txt", "blind_eps1500_s*/*_rep.csv", "tab_blind_eps.tex", "epsH 1500")
    table_conv()
    table_ams()
    # second model (Atri et al. 1993): predictions fixed in advance (records/ATRI_PREDICTIONS.txt; this derived file
    # adds the constant-S closure), seed-1 ensembles in stochastic/spde/results/atri
    table_blind("ATRI_PRED_TABLE.txt", "atri/*_rep.csv", "tab_atri.tex", "atri")
