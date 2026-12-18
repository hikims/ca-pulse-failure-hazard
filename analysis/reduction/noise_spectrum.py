"""speed spectrum of the SPDE pulse (varqbin / varqbx traces, front position every 0.5):
v_k = (x_{k+1} - x_k)/0.5.  Model: q driven by noise of spectrum A/(1 + w^2 tc^2) (OU-coloured, correlation time tc),
P_v(w) = A sinc^2(w dt/2) / ((w^2 + gam^2)(1 + w^2 tc^2)) + W   (W: white part from phase diffusion / interpolation).
tc = 0 is the white-noise normal form. Reports gam, tc and S(0) = rho * A (two-sided convention matched to varq.py)."""
import sys, glob, re, numpy as np
from scipy.optimize import least_squares
tau = 0.5
burn = 100.0
NSEG = 512


def traces(f):
    tf = np.genfromtxt(f.replace('_x.bin', '_rep.csv'), delimiter=',', names=True)['tfail']
    raw = open(f, 'rb').read()
    p = 0
    V = []
    for r in range(len(tf)):
        m = int(np.frombuffer(raw[p:p + 4], np.int32)[0])
        p += 4
        x = np.frombuffer(raw[p:p + 8 * m], np.float64)
        p += 8 * m
        if tf[r] < 0:
            V.append(np.diff(x[int(burn / tau):]) / tau)
    return np.array(V)


def spectrum(V):
    n = V.shape[1] // NSEG
    segs = V[:, :n * NSEG].reshape(-1, NSEG)
    segs = segs - segs.mean(axis=1, keepdims=True)
    win = np.hanning(NSEG)
    F = np.fft.rfft(segs * win, axis=1)
    P = (np.abs(F)**2).mean(axis=0) * tau / (win**2).sum()      # one-sided density per unit time (x2 omitted)
    w = 2 * np.pi * np.fft.rfftfreq(NSEG, tau)
    return w[1:], P[1:]


def model(x, w, tc_free=True):
    lnA, gam, W = x[0], x[1], x[2]
    tc = x[3] if tc_free else 0.0
    sinc2 = np.sinc(w * tau / 2 / np.pi)**2
    return np.exp(lnA) * sinc2 / ((w**2 + gam**2) * (1 + (w * tc)**2)) + W


if __name__ == '__main__':
    files = sorted(glob.glob('../../stochastic/spde/results/varqbin/*_x.bin')) + sorted(glob.glob('../../stochastic/spde/results/varqbx/*_x.bin'))
    print(f"{'file':28s} {'gam(white)':>10} {'gam':>7} {'tc':>6} {'S0 ratio':>8} | rms white / coloured (log P)")
    for f in files:
        mu, rho = re.search(r'mu([0-9.]+)_rho([0-9e.]+?)_x', f).groups()
        V = traces(f)
        w, P = spectrum(V)
        k = w < 4.0
        w, P = w[k], P[k]
        lw = lambda x, tf: np.log(model(x, w, tf)) - np.log(P)
        x0 = [np.log(P[0] * 0.01), 0.1, P[-1] * 0.5, 0.5]
        a = least_squares(lambda x: lw(x, False), x0[:3], bounds=([-60, 1e-3, 0], [10, 5, 1]))
        b = least_squares(lambda x: lw(x, True), list(a.x) + [0.5], bounds=([-60, 1e-3, 0, 0], [10, 5, 1, 20]))
        rw = np.sqrt(np.mean(a.fun**2))
        rc = np.sqrt(np.mean(b.fun**2))
        # zero-frequency noise intensity of coloured fit relative to the white fit's intensity seen near w ~ gam
        print(f"{f.split('/')[-1][:-6]:28s} {a.x[1]:10.4f} {b.x[1]:7.4f} {b.x[3]:6.2f} {np.exp(b.x[0]-a.x[0]):8.3f} | {rw:.3f} / {rc:.3f}")
