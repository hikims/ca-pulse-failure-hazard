// Linearised SPDE around the co-moving pulse, no mode removal. Records the linear front displacement d = L.w every 'every'.
// Usage: ./ou_front input.bin out.bin nrep T dt every
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstdint>
#include <vector>
#include <tbb/parallel_for.h>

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
    std::vector<double> sig2(n), L(N);
    fread(sig2.data(), 8, n, f);
    fread(L.data(), 8, N, f);
    fclose(f);
    int nrep = atoi(argv[3]);
    double T = atof(argv[4]), dt = atof(argv[5]), every = atof(argv[6]);
    long nst = (long)(T / dt);
    int ev = (int)lround(every / dt);
    long m = nst / ev;
    std::vector<double> out((size_t)nrep * m);
    tbb::parallel_for(0, nrep, [&](int r) {
        RNG g;
        g.seed(98765 + 7919 * r);
        std::vector<double> w(N, 0.0), Aw(N), amp(n);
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
            if ((s + 1) % ev == 0) {
                double d = 0;
                for (int64_t i = 0; i < N; i++)
                    d += L[i] * w[i];
                out[(size_t)r * m + (s + 1) / ev - 1] = d;
            }
        }
    });
    FILE* o = fopen(argv[2], "wb");
    int64_t nr = nrep;
    fwrite(&nr, 8, 1, o);
    fwrite(&m, 8, 1, o);
    fwrite(out.data(), 8, out.size(), o);
    fclose(o);
}
