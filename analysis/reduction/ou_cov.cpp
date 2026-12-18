// Linearised fluctuations around the co-moving pulse: dw = A w dt + noise (H only, variance sig2 dt/(rho dx), rho = 1),
// with the translation mode (e0, f0) and the slow fold mode (e1, arrival-weighted f1t) removed after every step.
// Accumulates same-node covariances (CC, CP, CH, PP, PH, HH) after a burn-in. Replicas in parallel (TBB).
// Usage: ./ou_cov input.bin out.bin nrep T burn dt
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstdint>
#include <vector>
#include <tbb/parallel_for.h>
#include <mutex>

struct RNG {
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

int main(int argc, char** argv) {
    FILE* f = fopen(argv[1], "rb");
    int64_t n, nnz;
    double dx;
    fread(&n, 8, 1, f);
    fread(&dx, 8, 1, f);
    fread(&nnz, 8, 1, f);
    int64_t N = 3 * n;
    std::vector<int64_t> ip(N + 1), ix(nnz);
    std::vector<double> av(nnz);
    fread(ip.data(), 8, N + 1, f);
    fread(ix.data(), 8, nnz, f);
    fread(av.data(), 8, nnz, f);
    std::vector<double> sig2(n), e0(N), f0(N), e1(N), f1(N);
    fread(sig2.data(), 8, n, f);
    fread(e0.data(), 8, N, f);
    fread(f0.data(), 8, N, f);
    fread(e1.data(), 8, N, f);
    fread(f1.data(), 8, N, f);
    fclose(f);
    int nrep = atoi(argv[3]);
    double T = atof(argv[4]), burn = atof(argv[5]), dt = atof(argv[6]);
    long nst = (long)(T / dt), nb = (long)(burn / dt);
    int every = 20;
    std::vector<double> acc(6 * n, 0.0);
    double cnt = 0;
    std::mutex mx;
    tbb::parallel_for(0, nrep, [&](int r) {
        RNG g;
        g.seed(12345 + 7919 * r);
        std::vector<double> w(N, 0.0), Aw(N), loc(6 * n, 0.0);
        double lc = 0;
        std::vector<double> amp(n);
        for (int i = 0; i < n; i++)
            amp[i] = sqrt(sig2[i] * dt / dx);
        for (long s = 0; s < nst; s++) {
            for (int64_t i = 0; i < N; i++) {
                double v = 0;
                for (int64_t k = ip[i]; k < ip[i + 1]; k++)
                    v += av[k] * w[ix[k]];
                Aw[i] = v;
            }
            for (int64_t i = 0; i < N; i++)
                w[i] += dt * Aw[i];
            for (int i = 0; i < n; i++)
                w[3 * i + 2] += amp[i] * g.g();
            double a0 = 0, a1 = 0;
            for (int64_t i = 0; i < N; i++) {
                a0 += f0[i] * w[i];
                a1 += f1[i] * w[i];
            }
            for (int64_t i = 0; i < N; i++)
                w[i] -= a0 * e0[i] + a1 * e1[i];
            if (s >= nb && s % every == 0) {
                for (int i = 0; i < n; i++) {
                    double C = w[3 * i], P = w[3 * i + 1], H = w[3 * i + 2];
                    loc[6 * i] += C * C;
                    loc[6 * i + 1] += C * P;
                    loc[6 * i + 2] += C * H;
                    loc[6 * i + 3] += P * P;
                    loc[6 * i + 4] += P * H;
                    loc[6 * i + 5] += H * H;
                }
                lc += 1;
            }
        }
        std::lock_guard<std::mutex> lk(mx);
        for (size_t k = 0; k < loc.size(); k++)
            acc[k] += loc[k];
        cnt += lc;
    });
    for (auto& v : acc)
        v /= cnt;
    FILE* o = fopen(argv[2], "wb");
    fwrite(&n, 8, 1, o);
    fwrite(acc.data(), 8, acc.size(), o);
    fclose(o);
    fprintf(stderr, "samples %.0f\n", cnt);
}
