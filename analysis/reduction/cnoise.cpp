// Mean first-passage time of the 1-D fold normal form driven by white or OU-coloured noise.
//
//   white (tc = 0):  dq = g (mu - kap q^2) dt + sqrt(S/rho) dW
//   coloured:        dq = [g (mu - kap q^2) + eta] dt,
//                    d eta = -eta/tc dt + sqrt(S/rho)/tc dW     (zero-frequency intensity S/rho, as white)
//
// Start at the stable point q0 = sqrt(mu/kap) (eta from its stationary law), absorb at q = -QL.
// Input lines on stdin:  label mu rho g kap S tc ntraj
// Output per line:       label mu rho tc mfpt sem rate
// Replicates in parallel with TBB, one xoshiro256** stream per trajectory.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>
#include <tbb/parallel_for.h>

struct Rng {
    uint64_t s[4];

    static uint64_t rotl(uint64_t x, int k) {
        return (x << k) | (x >> (64 - k));
    }

    explicit Rng(uint64_t seed) {
        for (int i = 0; i < 4; i++) {
            seed += 0x9e3779b97f4a7c15ULL;
            uint64_t z = seed;
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
            s[i] = z ^ (z >> 31);
        }
    }

    uint64_t next() {
        uint64_t r = rotl(s[1] * 5, 7) * 9;
        uint64_t t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = rotl(s[3], 45);
        return r;
    }

    double uniform() {
        return ((next() >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    }

    // Box-Muller, one value per call (simple, adequate here)
    double normal() {
        double u1 = uniform();
        double u2 = uniform();
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2);
    }
};

const double QL = 0.3;
const double DT = 0.002;

double first_passage(double mu, double rho, double g, double kap, double S, double tc, Rng& rng) {
    double q = std::sqrt(mu / kap);
    double t = 0.0;
    double amp = std::sqrt(S / rho);
    if (tc <= 0.0) {
        double sq = amp * std::sqrt(DT);
        while (q > -QL) {
            q += DT * g * (mu - kap * q * q) + sq * rng.normal();
            t += DT;
        }
        return t;
    }
    double decay = std::exp(-DT / tc);
    double sd_stat = amp / std::sqrt(2.0 * tc);
    double sd_step = sd_stat * std::sqrt(1.0 - decay * decay);
    double eta = sd_stat * rng.normal();
    while (q > -QL) {
        double eta_new = eta * decay + sd_step * rng.normal();
        q += DT * (g * (mu - kap * q * q) + 0.5 * (eta + eta_new));
        eta = eta_new;
        t += DT;
    }
    return t;
}

int main() {
    char label[64];
    double mu, rho, g, kap, S, tc;
    int ntraj;
    uint64_t job = 0;
    while (scanf("%63s %lf %lf %lf %lf %lf %lf %d", label, &mu, &rho, &g, &kap, &S, &tc, &ntraj) ==
           8) {
        std::vector<double> T(ntraj);
        tbb::parallel_for(0, ntraj, [&](int r) {
            Rng rng(1000003ULL * job + 7919ULL * r + 12345ULL);
            T[r] = first_passage(mu, rho, g, kap, S, tc, rng);
        });
        double m = 0.0;
        for (double x : T) {
            m += x;
        }
        m /= ntraj;
        double v = 0.0;
        for (double x : T) {
            v += (x - m) * (x - m);
        }
        double sem = std::sqrt(v / (ntraj - 1) / ntraj);
        printf("%s %.6g %.6g %.3f %.6g %.4g %.6g\n", label, mu, rho, tc, m, sem, 1.0 / m);
        fflush(stdout);
        job++;
    }
    return 0;
}
