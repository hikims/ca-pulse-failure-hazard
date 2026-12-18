"""all-theory normal form with the exact linear noise spectrum (tau_theory.py): S(0) and OU tc per beta.
Compares SPDE rates with (a) the earlier white model (arrival-weighted S, normal_form.ln_rate),
(b) white MC with S(0), (c) coloured MC with S(0) and tc.  Data in cnoise_out2.txt."""
import numpy as np
from sq_mfpt import PAR, load
from normal_form import ln_rate
S0 = {9: (3.206, 0.669), 10: (3.686, 0.653), 12: (4.288, 0.626)}
R = {}
for ln in open('cnoise_out2.txt'):
    f = ln.split()
    if len(f) == 7:
        R[(f[0], float(f[3]) > 0)] = float(f[6])
for B, p in PAR.items():
    D = load(p)
    rows = []
    for i, (rho, mu, nf, r) in enumerate(D):
        old = np.exp(ln_rate(mu, rho, p['K'], p['g'], p['kap']))
        rows.append((rho, mu, nf, r / old, r / R[(f"b{B}_{i}", False)], r / R[(f"b{B}_{i}", True)]))
    A = np.array(rows)
    print(f"\nbeta={B}: S(0)={S0[B][0]}, tc={S0[B][1]}, {len(A)} points")
    print("   rho      mu    SPDE / [old white, white S(0), coloured S(0)+tc]")
    for a in A[np.lexsort((A[:, 1], A[:, 0]))]:
        print(f"  {a[0]:6.0f} {a[1]:.5f}   {a[3]:5.2f} {a[4]:5.2f} {a[5]:5.2f}")
    for k, name in ((3, 'old white (arrival S)'), (4, 'white, exact S(0)'), (5, 'coloured, exact S(0) + tc')):
        lr = np.log(A[:, k])
        print(f"  {name:28s} mean ratio {np.exp(lr.mean()):.2f}, rms(ln) {np.sqrt(np.mean(lr**2)):.3f}, "
              f"slope vs ln rho {np.polyfit(np.log(A[:, 0]), lr, 1)[0]:+.3f}")
