// s01: SPDE of the spatial IP3/Ca2+ model (model M0ip3h of Kim 2026, Chaos Solitons Fractals, with diffusion of
// C and P) with channel noise on the receptor fraction H (Ito, Euler–Maruyama).
//   dC = [D_C C_xx + F_C] dt,  dP = [D_P P_xx + F_P] dt,
//   dH = [a_H (1-H) - b_H H] dt + sqrt((a_H (1-H) + b_H H)/rho) dW(x,t)     (space-time white noise)
// rho = receptors per unit length (length unit: D_C = 1). On the grid each cell holds rho*dx receptors, so the cell noise
// has variance (a(1-H)+bH)/(rho dx) dt. H is reflected into [0,1]. Diffusion implicit (Thomas), reaction/noise explicit.
// A co-moving window recentres on the pulse; new cells ahead are drawn from the stationary rest state
// (C, P at rest, H ~ N(H_r, H_r(1-H_r)/(rho dx)) clipped, the exact stationary variance of the linear CLE).
// One established deterministic pulse (profile file from g03 newton, same grid) is the initial condition.
// Replicates run in parallel with TBB (independent xoshiro streams). Per replicate: failure time (or censoring),
// travelled distance, and the front position every 'every' time units (optional file <out>_x.bin, key 'trace'):
//   trace=1  per check: leading-edge position (C crosses half the peak ahead of the maximum);
//   trace=2  per check: leading-edge position, trailing-edge position (half the peak behind the maximum) and the
//            peak value max C (three doubles per check; used for the escape-path diagnostic, 2026-12-17).
//   File layout per replicate: int32 m, then m doubles.
// Failure: max C in the window, checked every 'every' (default 1) time units, is below Cfail (default 0.3) at
// Tdead / every (default 5) consecutive checks; the recorded failure time is the last check before these, at which
// max C was still >= Cfail (tfail = time of the last of these checks - Tdead).
//
// H update, key 'hscheme':
//   0  reflected chemical-Langevin (Euler) update described above;
//   1  binomial channels (DEFAULT for production runs since 2026-12-15): N = rho*dx receptors per cell (integer),
//      integer open counts, exact two-state transition probabilities over dt with C, P frozen in the step,
//      exact binomial sampler bin_exact (std::binomial_distribution is biased), new cells ~ Bin(N, H_r);
//   2  deterministic exponential update = mean of scheme 1 (no noise), used for the scheme's own fold.
// The deterministic fold depends on dt at first order (dt = 0.005: 14.08734 for 0, 14.08680 for 1/2;
// dt -> 0: 14.0796 for both, Newton 14.0794).
//
// model=1 (2026-12-18): single-pool model of Atri et al. (1993), alpha = k_flux mu, H = n = fraction of receptors not
// inactivated by calcium, P unused (second model of the paper); reaction as deterministic/pulse_simulation/pulse.cpp react_atri.
//
// Snapshots (for the space-time figure), keys 'snap', 'snapdt', 'snapstride':
//   the first 'snap' replicates store C in the window every 'snapdt' time units, every 'snapstride'-th cell,
//   as float, and are written to <out>_snap.bin. Snapshots draw no random numbers, so failure times are
//   unchanged. File layout, per stored replicate:
//     int32 rep, int32 nframes, int32 ncell, int32 im0, double dx_out, double dx
//     then per frame: double t, double shift, float C[ncell]
//   lab-frame position of stored cell k: shift + k*dx_out - im0*dx (initial peak at 0, as for 'dist').
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cstdint>
#include <vector>
#include <string>
#include <map>
#include <algorithm>
#include <tbb/parallel_for.h>
#include <random>
std::map<std::string, double> pr = {{"S", 1},
                                    {"alpha", 15},
                                    {"beta", 10},
                                    {"gamma", 4.2},
                                    {"rho_par", 0.024},
                                    {"mu", 0.001},
                                    {"lam", 0.001},
                                    {"kS", 0.25},
                                    {"kC", 0.08},
                                    {"kH", 0.15},
                                    {"epsH", 1000},
                                    {"gH", 30},
                                    {"dH", 1e4},
                                    {"qoff", 0},
                                    {"kP", 1},
                                    {"kR", 1},
                                    {"nA", 2},
                                    {"kA", 0.4},
                                    {"Jin", 0.02},
                                    {"rC", 300},
                                    {"DC", 1},
                                    {"DP", 1},
                                    {"dt", 0.005},
                                    {"Tmax", 1000},
                                    {"rho", 100},
                                    {"nrep", 192},
                                    {"seed", 1},
                                    {"Cfail", 0.3},
                                    {"Tdead", 5},
                                    {"every", 1},
                                    {"trace", 0},
                                    {"nmode", 0},
                                    {"ncut", 5},
                                    {"Hdrift", 0},
                                    {"hscheme", 0},
                                    {"snap", 0},
                                    {"snapdt", 1},
                                    {"snapstride", 4},
                                    // second model (model = 1, Atri et al. 1993)
                                    {"model", 0},
                                    {"bA", 0.111},
                                    {"V1", 0.889},
                                    {"k1", 0.7},
                                    {"k2", 0.7},
                                    {"vpump", 2.0},
                                    {"kpump", 0.1},
                                    {"jleak", 0.02},
                                    {"taun", 2.0}};

// stored C fields of one replicate (key 'snap')
struct Snapshots {
    std::vector<double> t, shift;
    std::vector<float> C;  // nframes x ncell, row by row
    int im0 = 0;
};

struct K {
    double Hd, Jin, a, kP, kA2, b, kS2, mu, g, S, rho, kC, lam, gH, dH, qoff, rC, kR2, kH2, eps;
    int model;
    double bA, V1, k1, k22, vpump, kpump, jleak, taun;
};

static K kk;

// Atri et al. (model 1), as react_atri in deterministic/pulse_simulation/pulse.cpp
static inline void react_atri(double C, double P, double H, double* o, double& aH, double& bH) {
    double C2 = C * C;
    double release = kk.a * H * (kk.bA + kk.V1 * C / (kk.k1 + C));
    o[0] = release - kk.vpump * C / (kk.kpump + C) + kk.jleak;
    o[1] = -P;
    aH = kk.k22 / (kk.k22 + C2) / kk.taun;
    bH = C2 / (kk.k22 + C2) / kk.taun;
    o[2] = aH * (1 - H) - bH * H + kk.Hd;
}

static inline void react(double C, double P, double H, double* o, double& aH, double& bH) {
    if (kk.model == 1) {
        react_atri(C, P, H, o, aH, bH);
        return;
    }
    double C2 = C * C, act = C2 / (kk.kA2 + C2);
    o[0] = kk.Jin + kk.a * P / (kk.kP + P) * act * H - kk.b * C2 / (kk.kS2 + C2) - kk.mu * C;
    o[1] = kk.g * kk.S / (1 + kk.S) + kk.rho * C / (kk.kC + C) - kk.lam * P;
    double x = kk.gH * P / (kk.dH + P), fP = 1 + x, fPq = 1 + kk.qoff * x,
           fC = 1 + kk.rC * C2 / (kk.kR2 + C2), Q = kk.kH2 / (kk.kH2 + C2);
    aH = fP * fC * Q / kk.eps;
    bH = fPq * fC * (1 - Q) / kk.eps;
    o[2] = aH * (1 - H) - bH * H + kk.Hd;
}

struct RNG {
    using result_type = uint64_t;

    static constexpr uint64_t min() {
        return 0;
    }

    static constexpr uint64_t max() {
        return ~0ULL;
    }

    uint64_t operator()() {
        return next();
    }

    uint64_t s[4];

    static uint64_t rotl(uint64_t x, int k) {
        return (x << k) | (x >> (64 - k));
    }

    void seed(uint64_t v) {
        for (int i = 0; i < 4; i++) {
            v += 0x9E3779B97F4A7C15ULL;
            uint64_t z = v;
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
            s[i] = z ^ (z >> 31);
        }
    }

    uint64_t next() {
        uint64_t r = rotl(s[1] * 5, 7) * 9, t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = rotl(s[3], 45);
        return r;
    }

    double u() {
        return (next() >> 11) * (1.0 / 9007199254740992.0);
    }

    bool has = false;
    double g2;

    double g() {
        if (has) {
            has = false;
            return g2;
        }
        double u1 = u(), u2 = u();
        if (u1 < 1e-300)
            u1 = 1e-300;
        double r = sqrt(-2 * log(u1));
        g2 = r * sin(2 * M_PI * u2);
        has = true;
        return r * cos(2 * M_PI * u2);
    }
};

// exact binomial sampler (libstdc++ std::binomial_distribution showed mean biases ~1e-3 relative near np ~ 10-20).
// gamma: Marsaglia-Tsang; binomial: symmetry p<=1/2, inversion for np<30, Knuth's beta order-statistic split otherwise.
static double gam_mt(RNG& g, double a) {
    if (a < 1) {
        double u = g.u();
        if (u < 1e-300)
            u = 1e-300;
        return gam_mt(g, a + 1) * pow(u, 1.0 / a);
    }
    double d = a - 1.0 / 3, c = 1 / sqrt(9 * d);
    for (;;) {
        double x = g.g(), v = 1 + c * x;
        if (v <= 0)
            continue;
        v = v * v * v;
        double u = g.u();
        if (u < 1e-300)
            continue;
        if (log(u) < 0.5 * x * x + d - d * v + d * log(v))
            return d * v;
    }
}

static long bin_exact(RNG& g, long n, double p) {
    if (n <= 0 || p <= 0)
        return 0;
    if (p >= 1)
        return n;
    if (p > 0.5)
        return n - bin_exact(g, n, 1 - p);
    if (n * p < 30) {
        double q = 1 - p, r = p / q, f = exp(n * log1p(-p)), u = g.u();
        long k = 0;
        while (u > f && k < n) {
            u -= f;
            f *= r * (double)(n - k) / (double)(k + 1);
            k++;
        }
        return k;
    }
    long i = 1 + n / 2;
    double ga = gam_mt(g, (double)i), gb = gam_mt(g, (double)(n + 1 - i)), X = ga / (ga + gb);
    if (X >= p)
        return bin_exact(g, i - 1, p / X);
    return i + bin_exact(g, n - i, (p - X) / (1 - X));
}

static void implicit_diff(std::vector<double>& u, double k, std::vector<double>& cp,
                          std::vector<double>& dp) {
    int n = u.size();
    double b = 1 + 2 * k;
    cp[0] = -2 * k / b;
    dp[0] = u[0] / b;
    for (int i = 1; i < n; i++) {
        double ai = (i == n - 1) ? -2 * k : -k, ci = (i == n - 1) ? 0 : -k;
        double m = b - ai * cp[i - 1];
        cp[i] = ci / m;
        dp[i] = (u[i] - ai * dp[i - 1]) / m;
    }
    u[n - 1] = dp[n - 1];
    for (int i = n - 2; i >= 0; i--)
        u[i] = dp[i] - cp[i] * u[i + 1];
}

int main(int argc, char** argv) {
    std::string prof, out = "out";
    for (int i = 1; i < argc; i++) {
        std::string s = argv[i];
        auto e = s.find('=');
        std::string k = s.substr(0, e), v = s.substr(e + 1);
        if (k == "prof")
            prof = v;
        else if (k == "out")
            out = v;
        else {
            if (!pr.count(k)) {
                fprintf(stderr, "unknown %s\n", k.c_str());
                return 1;
            }
            pr[k] = atof(v.c_str());
        }
    }
    kk.Hd = pr["Hdrift"];
    kk.Jin = pr["Jin"];
    kk.a = pr["alpha"];
    kk.kP = pr["kP"];
    kk.kA2 = pr["kA"] * pr["kA"];
    kk.b = pr["beta"];
    kk.kS2 = pr["kS"] * pr["kS"];
    kk.mu = pr["mu"];
    kk.g = pr["gamma"];
    kk.S = pr["S"];
    kk.rho = pr["rho_par"];
    kk.kC = pr["kC"];
    kk.lam = pr["lam"];
    kk.gH = pr["gH"];
    kk.dH = pr["dH"];
    kk.qoff = pr["qoff"];
    kk.rC = pr["rC"];
    kk.kR2 = pr["kR"] * pr["kR"];
    kk.kH2 = pr["kH"] * pr["kH"];
    kk.eps = pr["epsH"];
    kk.model = (int)pr["model"];
    kk.bA = pr["bA"];
    kk.V1 = pr["V1"];
    kk.k1 = pr["k1"];
    kk.k22 = pr["k2"] * pr["k2"];
    kk.vpump = pr["vpump"];
    kk.kpump = pr["kpump"];
    kk.jleak = pr["jleak"];
    kk.taun = pr["taun"];
    // profile
    FILE* fp = fopen(prof.c_str(), "r");
    if (!fp) {
        fprintf(stderr, "no profile\n");
        return 1;
    }
    char line[512];
    if (!fgets(line, 512, fp))
        return 1;
    double c0, dx;
    int n;
    sscanf(line, "# c=%lf dx=%lf n=%d", &c0, &dx, &n);
    std::vector<double> C0(n), P0(n), H0(n);
    for (int i = 0; i < n; i++)
        if (fscanf(fp, "%lf %lf %lf", &C0[i], &P0[i], &H0[i]) != 3)
            return 1;
    fclose(fp);
    // homogeneous rest state (ODE relaxation)
    double Cr = C0[n - 1], Pr = P0[n - 1], Hr = H0[n - 1];
    {
        double o[3], a, b;
        for (long s = 0; s < 4000000; s++) {
            react(Cr, Pr, Hr, o, a, b);
            Cr += 0.01 * o[0];
            Pr += 0.01 * o[1];
            Hr += 0.01 * o[2];
        }
    }
    // shift profile far field to the rest state of the requested parameters (profile may come from a nearby alpha)
    for (int i = 0; i < n; i++) {
        P0[i] += Pr - P0[n - 1];
    }
    double dt = pr["dt"], rho = pr["rho"], Tmax = pr["Tmax"], Cfail = pr["Cfail"],
           Tdead = pr["Tdead"], every = pr["every"];
    int nmode = (int)pr["nmode"];
    double ncut = pr["ncut"];
    int hs = (int)pr["hscheme"];
    int NC = (int)llround(rho * dx);
    if (hs == 1) {
        if (nmode != 0 || pr["Hdrift"] != 0) {
            fprintf(stderr, "hscheme=1 needs nmode=0, Hdrift=0\n");
            return 1;
        }
        if (NC < 1 || fabs(rho * dx - NC) > 1e-6 * rho * dx) {
            fprintf(stderr, "hscheme=1 needs integer rho*dx (got %g)\n", rho * dx);
            return 1;
        }
    }
    double kC = pr["DC"] * dt / (dx * dx), kP = pr["DP"] * dt / (dx * dx);
    double sq = sqrt(dt), ncell = rho * dx;
    int nrep = (int)pr["nrep"];
    long nst = (long)(Tmax / dt);
    int target = (int)(0.35 * n);
    std::vector<double> tfail(nrep, -1), dist(nrep, 0), cmean(nrep, 0);
    std::vector<std::vector<double>> xs(nrep);
    int nsnap = std::min(nrep, (int)pr["snap"]);
    int snap_stride = std::max(1, (int)pr["snapstride"]);
    int snap_ncell = (n + snap_stride - 1) / snap_stride;
    long snap_st = std::max(1L, (long)llround(pr["snapdt"] / dt));
    std::vector<Snapshots> snaps(nsnap);
    tbb::parallel_for(0, nrep, [&](int r) {
        RNG g;
        g.seed((uint64_t)pr["seed"] * 1000003ULL + (uint64_t)r * 7919ULL + 17);
        std::vector<double> C = C0, P = P0, H = H0, cp(n), dp(n);
        std::vector<int> nO(n, 0);  // hscheme 1: open channels per cell, H = nO/NC
        auto bin = [&](int m, double p) -> int {
            if (m <= 0 || p <= 0)
                return 0;
            if (p >= 1)
                return m;
            return (int)bin_exact(g, m, p);
        };
        if (hs == 1)
            for (int i = 0; i < n; i++) {
                nO[i] = bin(NC, H0[i]);
                H[i] = (double)nO[i] / NC;
            }
        double sdH = (nmode == 1) ? 0.0 : sqrt(std::max(Hr * (1 - Hr), 1e-12) / ncell);
        // stationary H fluctuations ahead of the pulse and in the recovered wake far behind are not needed at t=0 ahead only
        int im0 = 0;
        for (int i = 1; i < n; i++)
            if (C[i] > C[im0])
                im0 = i;
        if (hs == 0)
            for (int i = im0 + (int)(20 / dx); i < n; i++) {
                double h = Hr + sdH * g.g();
                H[i] = std::min(1.0, std::max(0.0, h));
            }
        double shift = 0, dead = 0;
        int im = im0;
        int every_st = (int)std::max(1.0, every / dt);
        auto store_frame = [&](double t) {
            Snapshots& sn = snaps[r];
            sn.t.push_back(t);
            sn.shift.push_back(shift);
            for (int i = 0; i < n; i += snap_stride)
                sn.C.push_back((float)C[i]);
        };
        if (r < nsnap) {
            snaps[r].im0 = im0;
            store_frame(0.0);
        }
        for (long s = 0; s < nst; s++) {
            int icut = im + (int)(ncut / dx);
            for (int i = 0; i < n; i++) {
                double o[3], a, b;
                react(C[i], P[i], H[i], o, a, b);
                double nz = (nmode == 0 || (nmode == 1 && i < icut) || (nmode == 2 && i >= icut))
                                ? 1.0
                                : 0.0;
                C[i] += dt * o[0];
                P[i] += dt * o[1];
                if (C[i] < 0)
                    C[i] = -C[i];
                if (hs ==
                    1) {  // exact two-state transition probabilities over dt with the rates frozen at the start of the step
                    double lam = a + b, e = (lam > 0) ? -std::expm1(-lam * dt) : 0.0,
                           po = (lam > 0) ? a / lam * e : 0.0, pc = (lam > 0) ? b / lam * e : 0.0;
                    int ko = bin(NC - nO[i], po), kc = bin(nO[i], pc);
                    nO[i] += ko - kc;
                    H[i] = (double)nO[i] / NC;
                    continue;
                }
                if (hs == 2) {
                    double lam = a + b, e = (lam > 0) ? -std::expm1(-lam * dt) : 0.0;
                    H[i] += e * (a / lam * (1 - H[i]) - b / lam * H[i]);
                    continue;
                }  // mean of hscheme 1, no noise
                double hn =
                    H[i] + dt * o[2] +
                    nz * sqrt(std::max(0.0, a * (1 - H[i]) + b * H[i]) / ncell) * sq * g.g();
                if (hn < 0)
                    hn = -hn;
                if (hn > 1)
                    hn = 2 - hn;
                H[i] = hn;
            }
            implicit_diff(C, kC, cp, dp);
            implicit_diff(P, kP, cp, dp);
            if (s % every_st == 0) {
                im = 0;
                for (int i = 1; i < n; i++)
                    if (C[i] > C[im])
                        im = i;
                if (pr["trace"] >
                    0) {  // sub-grid leading-edge position: C crosses half the peak ahead of the maximum
                    double half = 0.5 * C[im];
                    int j = im;
                    while (j + 1 < n && C[j + 1] > half)
                        j++;
                    double fr = (j + 1 < n) ? (C[j] - half) / (C[j] - C[j + 1]) : 0.0;
                    xs[r].push_back(shift + (j + fr) * dx);
                    if (pr["trace"] > 1) {
                        int k = im;
                        while (k - 1 >= 0 && C[k - 1] > half)
                            k--;
                        double fb = (k - 1 >= 0) ? (C[k] - half) / (C[k] - C[k - 1]) : 0.0;
                        xs[r].push_back(shift + (k - fb) * dx);
                        xs[r].push_back(C[im]);
                    }
                }
                if (C[im] < Cfail) {
                    dead += every_st * dt;
                    if (dead >= Tdead) {
                        tfail[r] = s * dt - Tdead;
                        break;
                    }
                } else
                    dead = 0;
                int sh = im - target;
                if (sh > 0) {
                    for (int i = 0; i < n - sh; i++) {
                        C[i] = C[i + sh];
                        P[i] = P[i + sh];
                        H[i] = H[i + sh];
                        nO[i] = nO[i + sh];
                    }
                    for (int i = n - sh; i < n; i++) {
                        C[i] = Cr;
                        P[i] = Pr;
                        if (hs == 1) {
                            nO[i] = bin(NC, Hr);
                            H[i] = (double)nO[i] / NC;
                        } else {
                            double h = Hr + sdH * g.g();
                            H[i] = std::min(1.0, std::max(0.0, h));
                        }
                    }
                    shift += sh * dx;
                }
            }
            if (r < nsnap && (s + 1) % snap_st == 0)
                store_frame((s + 1) * dt);
        }
        dist[r] = shift + im * dx - im0 * dx;
        double T = (tfail[r] < 0) ? Tmax : tfail[r];
        cmean[r] = dist[r] / std::max(T, 1e-9);
    });
    FILE* o = fopen((out + "_rep.csv").c_str(), "w");
    fprintf(o, "rep,tfail,dist,cmean\n");
    int nf = 0;
    double Ttot = 0;
    for (int r = 0; r < nrep; r++) {
        fprintf(o, "%d,%.3f,%.4f,%.5f\n", r, tfail[r], dist[r], cmean[r]);
        if (tfail[r] >= 0) {
            nf++;
            Ttot += tfail[r];
        } else
            Ttot += Tmax;
    }
    fclose(o);
    if (pr["trace"] > 0) {
        FILE* q = fopen((out + "_x.bin").c_str(), "wb");
        for (int r = 0; r < nrep; r++) {
            int m = xs[r].size();
            fwrite(&m, sizeof(int), 1, q);
            fwrite(xs[r].data(), sizeof(double), m, q);
        }
        fclose(q);
    }
    if (nsnap > 0) {
        FILE* q = fopen((out + "_snap.bin").c_str(), "wb");
        double dx_out = snap_stride * dx;
        for (int r = 0; r < nsnap; r++) {
            const Snapshots& sn = snaps[r];
            int head[4] = {r, (int)sn.t.size(), snap_ncell, sn.im0};
            fwrite(head, sizeof(int), 4, q);
            fwrite(&dx_out, sizeof(double), 1, q);
            fwrite(&dx, sizeof(double), 1, q);
            for (size_t f = 0; f < sn.t.size(); f++) {
                fwrite(&sn.t[f], sizeof(double), 1, q);
                fwrite(&sn.shift[f], sizeof(double), 1, q);
                fwrite(&sn.C[f * snap_ncell], sizeof(float), snap_ncell, q);
            }
        }
        fclose(q);
    }
    printf("alpha=%g rho=%g nrep=%d failures=%d exposure=%.1f rate=%.4e Crest=%.5f Hrest=%.5f "
           "c0=%.4f\n",
           pr["alpha"], rho, nrep, nf, Ttot, nf / Ttot, Cr, Hr, c0);
}
