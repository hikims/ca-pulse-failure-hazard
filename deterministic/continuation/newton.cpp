// g03: travelling pulses of the spatial IP3/Ca2+ model (M0ip3h with diffusion of C and P) by Newton's method in the
// co-moving frame.
// D_C C'' + c C' + F_C = 0,  D_P P'' + c P' + F_P = 0,  c H' + G_H = 0   (xi = x - c t; H upwinded from the right).
// Continuation parameter = speed c (prescribed); the bifurcation parameter (default beta) is an unknown carried at
// every node (banded "constant variable" trick) and translation is fixed by a local pin C(i0) = theta.
// A fold in the parameter shows up as an extremum of par(c).  Banded LU = LAPACK dgbsv (Accelerate).
// model=1: single-pool model of Atri et al. (1993), control alpha = k_flux mu, P unused (relaxes to 0) (2026-12-18).
// Usage: ./newton prof=FILE c0=.. c1=.. dc=.. [par=beta] [S=..] [save_every=K]
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>
#include <map>
#include "gbsv.h"
std::map<std::string, double> P0 = {
    {"S", 1},
    {"alpha", 20},
    {"beta", 14},
    {"gamma", 4.2},
    {"rho", 0.024},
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
    // second model (model = 1, Atri et al. 1993), as deterministic/pulse_simulation/pulse.cpp
    {"model", 0},
    {"bA", 0.111},
    {"V1", 0.889},
    {"k1", 0.7},
    {"k2", 0.7},
    {"vpump", 2.0},
    {"kpump", 0.1},
    {"jleak", 0.02},
    {"taun", 2.0}};
static std::map<std::string, double> pr;
static std::string par = "beta";
static std::string outdir = "results/prof";
static std::string jacout;

static void react(double C, double P, double H, double pv, double* o) {
    auto p = pr;
    p[par] = pv;
    double C2 = C * C, act = C2 / (p["kA"] * p["kA"] + C2);
    o[0] = p["Jin"] + p["alpha"] * P / (p["kP"] + P) * act * H -
           p["beta"] * C2 / (p["kS"] * p["kS"] + C2) - p["mu"] * C;
    o[1] = p["gamma"] * p["S"] / (1 + p["S"]) + p["rho"] * C / (p["kC"] + C) - p["lam"] * P;
    double x = p["gH"] * P / (p["dH"] + P), fP = 1 + x, fPq = 1 + p["qoff"] * x,
           fC = 1 + p["rC"] * C2 / (p["kR"] * p["kR"] + C2),
           Q = p["kH"] * p["kH"] / (p["kH"] * p["kH"] + C2);
    o[2] = (fP * fC * Q * (1 - H) - fPq * fC * (1 - Q) * H) / p["epsH"];
}

// fast version with cached parameters
struct K {
    double Jin, a, kP, kA2, b, kS2, mu, g, S, rho, kC, lam, gH, dH, qoff, rC, kR2, kH2, eps;
    int pi;
    int model;
    double bA, V1, k1, k22, vpump, kpump, jleak, taun;
};

static K kk;

static void setK() {
    kk.Jin = pr["Jin"];
    kk.a = pr["alpha"];
    kk.kP = pr["kP"];
    kk.kA2 = pr["kA"] * pr["kA"];
    kk.b = pr["beta"];
    kk.kS2 = pr["kS"] * pr["kS"];
    kk.mu = pr["mu"];
    kk.g = pr["gamma"];
    kk.S = pr["S"];
    kk.rho = pr["rho"];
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
    kk.pi = par == "beta" ? 1 : par == "alpha" ? 2 : par == "S" ? 3 : par == "Jin" ? 4 : 0;
    if (!kk.pi) {
        fprintf(stderr, "par must be beta, alpha, S or Jin\n");
        exit(1);
    }
    if (kk.model == 1 && kk.pi != 2) {
        fprintf(stderr, "model 1 needs par=alpha (alpha = k_flux mu)\n");
        exit(1);
    }
}

// Atri et al. (model 1), as react_atri in deterministic/pulse_simulation/pulse.cpp; pv = alpha = k_flux mu
static inline void F_atri(double C, double P, double H, double pv, double* o) {
    double C2 = C * C;
    double release = pv * H * (kk.bA + kk.V1 * C / (kk.k1 + C));
    o[0] = release - kk.vpump * C / (kk.kpump + C) + kk.jleak;
    o[1] = -P;
    double aH = kk.k22 / (kk.k22 + C2) / kk.taun;
    double bH = C2 / (kk.k22 + C2) / kk.taun;
    o[2] = aH * (1 - H) - bH * H;
}

static inline void F(double C, double P, double H, double pv, double* o) {
    if (kk.model == 1) {
        F_atri(C, P, H, pv, o);
        return;
    }
    double a = kk.a, b = kk.b, S = kk.S, Jin = kk.Jin;
    if (kk.pi == 1)
        b = pv;
    else if (kk.pi == 2)
        a = pv;
    else if (kk.pi == 3)
        S = pv;
    else
        Jin = pv;
    double C2 = C * C, act = C2 / (kk.kA2 + C2);
    o[0] = Jin + a * P / (kk.kP + P) * act * H - b * C2 / (kk.kS2 + C2) - kk.mu * C;
    o[1] = kk.g * S / (1 + S) + kk.rho * C / (kk.kC + C) - kk.lam * P;
    double x = kk.gH * P / (kk.dH + P), fP = 1 + x, fPq = 1 + kk.qoff * x,
           fC = 1 + kk.rC * C2 / (kk.kR2 + C2), Q = kk.kH2 / (kk.kH2 + C2);
    o[2] = (fP * fC * Q * (1 - H) - fPq * fC * (1 - Q) * H) / kk.eps;
}

static int n;
static double dx, DC, DP;
static const int KL = 4, KU = 8, LD = 2 * KL + KU + 1;

// residual and banded Jacobian; X = [C,P,H,par] per node
static void build(const std::vector<double>& X, double c, int i0, double theta,
                  std::vector<double>& R, std::vector<double>* AB) {
    int N = 4 * n;
    R.assign(N, 0);
    if (AB)
        AB->assign((size_t)LD * N, 0.0);
    auto A = [&](int r, int col, double v) {
        (*AB)[(size_t)(KL + KU + r - col) + (size_t)col * LD] += v;
    };
    auto Cv = [&](int i) {
        return X[4 * i];
    };
    auto Pv = [&](int i) {
        return X[4 * i + 1];
    };
    auto Hv = [&](int i) {
        return X[4 * i + 2];
    };
    for (int i = 0; i < n; i++) {
        int im = (i == 0) ? 1 : i - 1, ip = (i == n - 1) ? n - 2 : i + 1;
        double f[3];
        F(Cv(i), Pv(i), Hv(i), X[4 * i + 3], f);
        double lapC = (Cv(im) - 2 * Cv(i) + Cv(ip)) / (dx * dx),
               lapP = (Pv(im) - 2 * Pv(i) + Pv(ip)) / (dx * dx);
        double dC = (Cv(ip) - Cv(im)) / (2 * dx), dP = (Pv(ip) - Pv(im)) / (2 * dx);
        // Neumann boundaries: the centred derivative is zero there by the ghost value (ip==im)
        R[4 * i] = DC * lapC + c * dC + f[0];
        R[4 * i + 1] = DP * lapP + c * dP + f[1];
        double dH;
        int up = 0;
        if (i <= n - 3) {
            dH = (-3 * Hv(i) + 4 * Hv(i + 1) - Hv(i + 2)) / (2 * dx);
            up = 2;
        } else if (i == n - 2) {
            dH = (Hv(i + 1) - Hv(i)) / dx;
            up = 1;
        } else {
            dH = 0;
            up = 0;
        }
        R[4 * i + 2] = c * dH + f[2];
        if (i < i0)
            R[4 * i + 3] = X[4 * (i + 1) + 3] - X[4 * i + 3];
        else if (i == i0)
            R[4 * i + 3] = Cv(i0) - theta;
        else
            R[4 * i + 3] = X[4 * i + 3] - X[4 * (i - 1) + 3];
        if (!AB)
            continue;
        // diffusion/advection parts
        A(4 * i, 4 * im, DC / (dx * dx) - c / (2 * dx));
        A(4 * i, 4 * ip, DC / (dx * dx) + c / (2 * dx));
        A(4 * i, 4 * i, -2 * DC / (dx * dx));
        A(4 * i + 1, 4 * im + 1, DP / (dx * dx) - c / (2 * dx));
        A(4 * i + 1, 4 * ip + 1, DP / (dx * dx) + c / (2 * dx));
        A(4 * i + 1, 4 * i + 1, -2 * DP / (dx * dx));
        if (up == 2) {
            A(4 * i + 2, 4 * i + 2, -3 * c / (2 * dx));
            A(4 * i + 2, 4 * (i + 1) + 2, 4 * c / (2 * dx));
            A(4 * i + 2, 4 * (i + 2) + 2, -c / (2 * dx));
        } else if (up == 1) {
            A(4 * i + 2, 4 * i + 2, -c / dx);
            A(4 * i + 2, 4 * (i + 1) + 2, c / dx);
        }
        // reaction partials (forward differences in C,P,H,par)
        double u[4] = {Cv(i), Pv(i), Hv(i), X[4 * i + 3]};
        for (int j = 0; j < 4; j++) {
            double h = 1e-7 * std::max(1.0, fabs(u[j]));
            double v[4] = {u[0], u[1], u[2], u[3]};
            v[j] += h;
            double g[3];
            F(v[0], v[1], v[2], v[3], g);
            for (int r = 0; r < 3; r++)
                A(4 * i + r, 4 * i + j, (g[r] - f[r]) / h);
        }
        if (i < i0) {
            A(4 * i + 3, 4 * (i + 1) + 3, 1);
            A(4 * i + 3, 4 * i + 3, -1);
        } else if (i == i0) {
            A(4 * i + 3, 4 * i0, 1);
        } else {
            A(4 * i + 3, 4 * i + 3, 1);
            A(4 * i + 3, 4 * (i - 1) + 3, -1);
        }
    }
}

static double norm(const std::vector<double>& v) {
    double s = 0;
    for (double x : v)
        s = std::max(s, fabs(x));
    return s;
}

static int solve(std::vector<double>& X, double c, int i0, double theta, int verbose) {
    int N = 4 * n;
    std::vector<double> R, AB;
    std::vector<int> piv(N);
    for (int it = 0; it < 30; it++) {
        build(X, c, i0, theta, R, &AB);
        double r = norm(R);
        if (verbose)
            fprintf(stderr, "  it %d |R|=%.3e par=%.8f\n", it, r, X[3]);
        if (r < 1e-9)
            return it;
        int kl = KL, ku = KU, nrhs = 1, ld = LD, info;
        for (auto& x : R)
            x = -x;
        (void)nrhs;
        my_gbsv(N, kl, ku, AB.data(), ld, piv.data(), R.data(), &info);
        if (info) {
            fprintf(stderr, "dgbsv info %d\n", info);
            return -1;
        }
        double lam = 1;
        double mx = norm(R);
        if (mx > 0.5)
            lam = 0.5 / mx;  // damping
        for (int k = 0; k < N; k++)
            X[k] += lam * R[k];
        if (mx < 1e-10 && r < 1e-6)
            return it + 1;  // rounding floor reached (|R| scales with 1/dx^2 and P ~ 1e3)
        for (int i = 0; i < n; i++) {
            if (X[4 * i] < 0)
                X[4 * i] = 1e-8;
        }
    }
    return -1;
}

int main(int argc, char** argv) {
    pr = P0;
    std::string prof;
    double c0 = 0, c1 = 0, dc = 0.01;
    int save_every = 0;
    for (int i = 1; i < argc; i++) {
        std::string s = argv[i];
        auto e = s.find('=');
        std::string k = s.substr(0, e), v = s.substr(e + 1);
        if (k == "prof")
            prof = v;
        else if (k == "c0")
            c0 = atof(v.c_str());
        else if (k == "c1")
            c1 = atof(v.c_str());
        else if (k == "dc")
            dc = atof(v.c_str());
        else if (k == "par")
            par = v;
        else if (k == "outdir")
            outdir = v;
        else if (k == "jac")
            jacout = v;
        else if (k == "save_every")
            save_every = atoi(v.c_str());
        else {
            if (!pr.count(k)) {
                fprintf(stderr, "unknown %s\n", k.c_str());
                return 1;
            }
            pr[k] = atof(v.c_str());
        }
    }
    setK();
    DC = pr["DC"];
    DP = pr["DP"];
    FILE* fp = fopen(prof.c_str(), "r");
    char line[512];
    fgets(line, 512, fp);
    double cin;
    sscanf(line, "# c=%lf dx=%lf n=%d", &cin, &dx, &n);
    std::vector<double> X(4 * n);
    for (int i = 0; i < n; i++) {
        fscanf(fp, "%lf %lf %lf", &X[4 * i], &X[4 * i + 1], &X[4 * i + 2]);
        X[4 * i + 3] = pr[par];
    }
    fclose(fp);
    {  // move P by the change of its far-field value (P equation decoupled from C at rest to O(rho))
        double Cr = X[4 * (n - 1)], Pold = X[4 * (n - 1) + 1];
        double Pnew = (kk.g * kk.S / (1 + kk.S) + kk.rho * Cr / (kk.kC + Cr)) / kk.lam;
        if (kk.model == 1)
            Pnew = 0;
        for (int i = 0; i < n; i++)
            X[4 * i + 1] += Pnew - Pold;
    }
    if (!jacout.empty()) {
        const char* q = strstr(line, (par + "=").c_str());
        if (q) {
            double pv = atof(q + par.size() + 1);
            for (int i = 0; i < n; i++)
                X[4 * i + 3] = pv;
        }
        std::vector<double> R, AB;
        build(X, cin, n / 2, X[4 * (n / 2)], R, &AB);
        double rmax = 0;
        for (int i = 0; i < n; i++)
            for (int r = 0; r < 3; r++)
                rmax = std::max(rmax, fabs(R[4 * i + r]));
        FILE* o = fopen(jacout.c_str(), "w");
        fprintf(o, "# n=%d c=%.10f %s=%.10f dx=%g residual=%.3e\n", n, cin, par.c_str(), X[3], dx,
                rmax);
        int N = 4 * n;
        for (int col = 0; col < N; col++) {
            if (col % 4 == 3)
                continue;
            for (int row = std::max(0, col - KU); row <= std::min(N - 1, col + KL); row++) {
                if (row % 4 == 3)
                    continue;
                double v = AB[(size_t)(KL + KU + row - col) + (size_t)col * LD];
                if (v != 0.0)
                    fprintf(o, "%d %d %.15g\n", row / 4 * 3 + row % 4, col / 4 * 3 + col % 4, v);
            }
        }
        fclose(o);
        fprintf(stderr, "jac written, residual %.3e\n", rmax);
        return 0;
    }
    if (c0 == 0)
        c0 = cin;
    printf("c,%s,amp,Cmax_at,width,Hmin,iters\n", par.c_str());
    std::vector<double> Xprev = X, Xpp;
    double cprev = 0;
    int step = 0;
    for (double c = c0; (dc < 0 ? c >= c1 - 1e-12 : c <= c1 + 1e-12); c += dc, step++) {
        // pin: steepest point of the leading front of the current guess
        int im = 0;
        for (int i = 1; i < n; i++)
            if (X[4 * i] > X[4 * im])
                im = i;
        int i0 = im;
        double best = 0;
        for (int i = im; i < n - 1; i++) {
            double s = X[4 * i] - X[4 * (i + 1)];
            if (s > best) {
                best = s;
                i0 = i;
            }
        }
        double theta = X[4 * i0];
        int it = solve(X, c, i0, theta, getenv("NV") ? 1 : 0);
        if (it < 0) {
            fprintf(stderr, "no convergence at c=%g\n", c);
            break;
        }
        im = 0;
        for (int i = 1; i < n; i++)
            if (X[4 * i] > X[4 * im])
                im = i;
        double cr = X[4 * (n - 1)], half = cr + 0.5 * (X[4 * im] - cr);
        int a = im, b = im;
        while (a > 0 && X[4 * a] > half)
            a--;
        while (b < n - 1 && X[4 * b] > half)
            b++;
        double hm = 1;
        for (int i = 0; i < n; i++)
            hm = std::min(hm, X[4 * i + 2]);
        printf("%.5f,%.8f,%.6f,%d,%.4f,%.5f,%d\n", c, X[3], X[4 * im], im, (b - a) * dx, hm, it);
        fflush(stdout);
        if (save_every > 0 && step % save_every == 0) {
            char fn[400];
            snprintf(fn, 400, "%s/prof_c%.4f.txt", outdir.c_str(), c);
            FILE* o = fopen(fn, "w");
            fprintf(o, "# c=%.8f dx=%g n=%d %s=%.10f\n", c, dx, n, par.c_str(), X[3]);
            for (int i = 0; i < n; i++)
                fprintf(o, "%.12g %.12g %.12g\n", X[4 * i], X[4 * i + 1], X[4 * i + 2]);
            fclose(o);
        }
        // secant predictor
        if (step > 0) {
            std::vector<double> Xn(X.size());
            for (size_t k = 0; k < X.size(); k++)
                Xn[k] = X[k] + (X[k] - Xprev[k]);
            Xprev = X;
            X = Xn;
            for (int i = 0; i < n; i++)
                if (X[4 * i] < 0)
                    X[4 * i] = 1e-8;
        } else
            Xprev = X;
    }
}
