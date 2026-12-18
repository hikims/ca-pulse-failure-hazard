// Bias test of two binomial samplers (MATCOM manuscript, Section 2.2): the binomial generator of the C++ standard
// library and the exact sampler bin_exact of spde.cpp (copied here unchanged, with the same xoshiro256** generator).
// For each (n, p) with n p between 5 and 40, M draws per sampler; prints the sample mean minus n p, its z-score
// (sample standard deviation / sqrt(M)) and the relative bias.  Draws are split over 192 tasks, one stream each,
// with different streams for every case and sampler.
// build: g++ -O3 -std=c++17 -o binom_test binom_test.cpp -ltbb      usage: ./binom_test [M (default 4e8)] [seed]
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
#include <tbb/parallel_for.h>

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

struct Moments {
    double s1 = 0, s2 = 0;
};

int main(int argc, char** argv) {
    double M = argc > 1 ? atof(argv[1]) : 4e8;
    uint64_t seed = argc > 2 ? strtoull(argv[2], nullptr, 10) : 7;
    const int nchunk = 192;
    long per = (long)(M / nchunk);
    std::vector<std::pair<long, double>> cases = {
        {500, 0.01},   {500, 0.02},   {500, 0.03},   {500, 0.04}, {5000, 0.002},
        {5000, 0.003}, {5000, 0.004}, {5000, 0.008}, {50, 0.2},   {50, 0.4}};
    printf("sampler n p np mean-np z rel_bias\n");
    for (size_t ic = 0; ic < cases.size(); ic++) {
        auto [n, p] = cases[ic];
        for (int which = 0; which < 2; which++) {
            std::vector<Moments> mom(nchunk);
            tbb::parallel_for(0, nchunk, [&](int c) {
                RNG g;
                g.seed(seed * 1000003ULL + (uint64_t)c * 7919ULL + 17 + 1000 * which + 100000 * ic);
                std::binomial_distribution<long> bd(n, p);
                double s1 = 0, s2 = 0;
                for (long k = 0; k < per; k++) {
                    double x = which == 0 ? (double)bd(g) : (double)bin_exact(g, n, p);
                    s1 += x;
                    s2 += x * x;
                }
                mom[c].s1 = s1;
                mom[c].s2 = s2;
            });
            double s1 = 0, s2 = 0, N = (double)per * nchunk;
            for (auto& m : mom) {
                s1 += m.s1;
                s2 += m.s2;
            }
            double mean = s1 / N, var = s2 / N - mean * mean, d = mean - n * p;
            printf("%s %ld %g %g %+.5f %+.2f %+.2e\n", which == 0 ? "std" : "exact", n, p, n * p, d,
                   d / sqrt(var / N), d / (n * p));
        }
    }
    return 0;
}
