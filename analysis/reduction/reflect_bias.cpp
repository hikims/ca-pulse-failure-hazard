// Mean of the channel fraction H ahead of the pulse for the two channel updates (companion of the reflection
// proposition of the paper, 2026-12-18). One cell with the rates frozen at the homogeneous rest state of the first
// model (beta = 10, alpha = 14.0868), N = rho * dx channels, dt = 0.005, M independent cells.
//   binomial:      n <- n + Bin(N - n, p_o) - Bin(n, p_c), p_o, p_c as eq. (pswitch); start n ~ Bin(N, H_r)
//   reflected CLE: H <- H + dt (a (1 - H) - b H) + sqrt((a (1 - H) + b H) dt / N) Z, reflected at the nearest bound;
//                  start H_r + sqrt(H_r (1 - H_r) / N) Z clipped to [0, 1]   (as stochastic/spde/spde.cpp, hscheme 0)
// Reported: the deficit H_r - E[H] after T = 156 time units, the time a cell entering at the front needs to reach
// the pulse (195 / 1.25), with its standard error; the SPDE measured about 4 / rho for the reflected CLE.
// For the CLE the program also accumulates the mean reflection correction E[H_tilde - H_new] per step, which by the
// proposition gives the deficit through the recursion d_{k+1} = (1 - k dt) d_k + E[H_tilde - H_new]_k.
// Build: g++ -O3 -std=c++17 -o reflect_bias reflect_bias.cpp -ltbb
// Usage: ./reflect_bias [M] > audit/reflect_bias.txt
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <tbb/parallel_for.h>

// xoshiro256** generator and normal deviates, as stochastic/spde/spde.cpp
struct RNG {
    uint64_t s[4];
    bool has = false;
    double g2 = 0;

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

// exact binomial sampler, as stochastic/spde/spde.cpp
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

// first model, Table 1 (beta = 10, alpha = 14.0868)
struct Rates {
    double a, b, Cr, Pr, Hr;
};

static void switching(double C, double P, double& a, double& b) {
    double C2 = C * C;
    double fP = 1 + 30.0 * P / (1e4 + P);
    double fC = 1 + 300.0 * C2 / (1.0 + C2);
    double Q = 0.15 * 0.15 / (0.15 * 0.15 + C2);
    a = fP * fC * Q / 1000.0;
    b = fC * (1 - Q) / 1000.0;
}

static double rest_residual(double C, double& P, double& H) {
    P = (4.2 * 1.0 / 2.0 + 0.024 * C / (0.08 + C)) / 0.001;
    double a, b;
    switching(C, P, a, b);
    H = a / (a + b);
    double C2 = C * C;
    return 0.02 + 14.0868 * H * P / (1 + P) * C2 / (0.16 + C2) - 10.0 * C2 / (0.0625 + C2) -
           0.001 * C;
}

static Rates rest_state() {
    double lo = 1e-4, hi = 0.05, P, H;
    for (int it = 0; it < 200; it++) {
        double mid = 0.5 * (lo + hi);
        if (rest_residual(lo, P, H) * rest_residual(mid, P, H) <= 0)
            hi = mid;
        else
            lo = mid;
    }
    Rates r;
    r.Cr = 0.5 * (lo + hi);
    rest_residual(r.Cr, r.Pr, r.Hr);
    switching(r.Cr, r.Pr, r.a, r.b);
    return r;
}

int main(int argc, char** argv) {
    long M = argc > 1 ? atol(argv[1]) : 20000;
    const double dt = 0.005, dx = 0.05, T = 156.0;
    const long nstep = lround(T / dt);
    Rates R = rest_state();
    double k = R.a + R.b;
    printf("rest state C_r %.6f P_r %.3f H_r %.6f; a %.4e b %.4e; relaxation time 1/(a+b) %.1f; "
           "M %ld cells, T %.0f\n",
           R.Cr, R.Pr, R.Hr, R.a, R.b, 1 / k, M, T);
    double e = -std::expm1(-k * dt), po = R.a / k * e, pc = R.b / k * e;
    const double rhos[] = {1e3, 2e3, 4e3, 1e4, 3e4, 1e5};
    for (double rho : rhos) {
        long N = lround(rho * dx);
        std::vector<double> hb(M), hc(M), corr(M, 0.0);
        tbb::parallel_for(0L, M, [&](long m) {
            RNG g;
            g.seed(20261218ULL * 1000003ULL + (uint64_t)m * 7919ULL + (uint64_t)rho);
            // binomial channels
            long n = bin_exact(g, N, R.Hr);
            for (long s = 0; s < nstep; s++)
                n += bin_exact(g, N - n, po) - bin_exact(g, n, pc);
            hb[m] = (double)n / N;
            // reflected chemical Langevin update
            double H = R.Hr + sqrt(R.Hr * (1 - R.Hr) / N) * g.g();
            H = std::min(1.0, std::max(0.0, H));
            double c = 0;
            for (long s = 0; s < nstep; s++) {
                double var = std::max(0.0, R.a * (1 - H) + R.b * H) * dt / N;
                double Ht = H + dt * (R.a * (1 - H) - R.b * H) + sqrt(var) * g.g();
                double Hn = Ht;  // reflection in the order of stochastic/spde/spde.cpp: at 0, then at 1
                if (Hn < 0)
                    Hn = -Hn;
                if (Hn > 1)
                    Hn = 2 - Hn;
                c = (1 - k * dt) * c + (Ht - Hn);  // contribution of the reflections to the deficit
                H = Hn;
            }
            hc[m] = H;
            corr[m] = c;
        });
        double mb = 0, mc = 0, vb = 0, vc = 0, mr = 0;
        for (long m = 0; m < M; m++) {
            mb += hb[m];
            mc += hc[m];
            mr += corr[m];
        }
        mb /= M;
        mc /= M;
        mr /= M;
        for (long m = 0; m < M; m++) {
            vb += (hb[m] - mb) * (hb[m] - mb);
            vc += (hc[m] - mc) * (hc[m] - mc);
        }
        double sb = sqrt(vb / (M - 1) / M), sc = sqrt(vc / (M - 1) / M);
        printf("rho %7.0f (N %5ld): binomial  H_r - E[H] = %+.3e +- %.1e (x rho %+6.2f);  "
               "reflected CLE "
               "H_r - E[H] = %+.3e +- %.1e (x rho %+6.2f), of which reflections %.3e\n",
               rho, N, R.Hr - mb, sb, (R.Hr - mb) * rho, R.Hr - mc, sc, (R.Hr - mc) * rho, mr);
        fflush(stdout);
    }
}
