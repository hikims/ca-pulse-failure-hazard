// g02: deterministic travelling-pulse branch of the spatial IP3/Ca2+ model (M0ip3h of Kim 2026, Chaos Solitons
// Fractals, with diffusion of C and P).
// IMEX: implicit diffusion (Thomas, Neumann), explicit reaction. Co-moving recentering keeps the pulse in the window.
// model=1: single-pool model of Atri et al. (1993, Biophys. J. 65:1727) with calcium diffusion and fixed IP3;
// alpha = k_flux mu, the maximal release flux; P is unused and relaxes to 0 (second model of the paper, 2026-12-18).
// Natural continuation: sweep one parameter; each value starts from the converged profile of the previous one.
// Usage: ./pulse key=value ... sweep=NAME lo=A hi=B n=N [lines=K] (K parallel lines over a second key: key2=NAME v2=a,b,c)
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>
#include <map>
#include <sstream>
#include <tbb/parallel_for.h>
#include <tbb/parallel_invoke.h>
#include <tbb/blocked_range.h>

struct Par {
    std::map<std::string, double> v;

    double& operator[](const std::string& k) {
        return v[k];
    }

    double at(const std::string& k) const {
        return v.at(k);
    }
};

static Par defaults() {
    Par p;
    auto& v = p.v;
    v["S"] = 1;
    v["alpha"] = 20;
    v["beta"] = 10;
    v["gamma"] = 4.2;
    v["rho"] = 0.024;
    v["mu"] = 0.001;
    v["lam"] = 0.001;
    v["kS"] = 0.25;
    v["kC"] = 0.08;
    v["kH"] = 0.15;
    v["epsH"] = 1000;
    v["gH"] = 30;
    v["dH"] = 1e4;
    v["qoff"] = 0;
    v["kP"] = 1;
    v["kR"] = 1;
    v["nA"] = 2;
    v["kA"] = 0.4;
    v["Jin"] = 0.02;
    v["rC"] = 300;
    v["DC"] = 1;
    v["DP"] = 1;
    v["L"] = 300;
    v["dx"] = 0.05;
    v["dt"] = 0.005;
    v["Trun"] = 400;
    v["Tmeas"] = 200;
    v["dump"] = 0;
    v["pert"] = 0;
    v["trace"] = 0;
    v["kick"] = 2.0;  // initial calcium raised by kick for x < 10
    // second model (model = 1, Atri et al. 1993, Table 1); time in s, calcium in uM
    v["model"] = 0;
    v["bA"] = 0.111;    // b, basal open fraction of the receptor
    v["V1"] = 0.889;    // V1, calcium-activated fraction
    v["k1"] = 0.7;      // activation constant (uM)
    v["k2"] = 0.7;      // inactivation constant (uM)
    v["vpump"] = 2.0;   // gamma, maximal pump rate (uM/s)
    v["kpump"] = 0.1;   // k_gamma (uM)
    v["jleak"] = 0.02;  // beta, influx (uM/s)
    v["taun"] = 2.0;    // tau_n (s)
    return p;
}

struct R {
    double a, b, g, rho, mu, lam, kS2, kC, kH2, eps, gH, dH, qoff, kP, kR2, nA, kA, Jin, rC, S;
    int model;
    double bA, V1, k1, k22, vpump, kpump, jleak, taun;
};

static R pack(const Par& p) {
    R r;
    r.a = p.at("alpha");
    r.b = p.at("beta");
    r.g = p.at("gamma");
    r.rho = p.at("rho");
    r.mu = p.at("mu");
    r.lam = p.at("lam");
    r.kS2 = p.at("kS") * p.at("kS");
    r.kC = p.at("kC");
    r.kH2 = p.at("kH") * p.at("kH");
    r.eps = p.at("epsH");
    r.gH = p.at("gH");
    r.dH = p.at("dH");
    r.qoff = p.at("qoff");
    r.kP = p.at("kP");
    r.kR2 = p.at("kR") * p.at("kR");
    r.nA = p.at("nA");
    r.kA = p.at("kA");
    r.Jin = p.at("Jin");
    r.rC = p.at("rC");
    r.S = p.at("S");
    r.model = (int)p.at("model");
    r.bA = p.at("bA");
    r.V1 = p.at("V1");
    r.k1 = p.at("k1");
    r.k22 = p.at("k2") * p.at("k2");
    r.vpump = p.at("vpump");
    r.kpump = p.at("kpump");
    r.jleak = p.at("jleak");
    r.taun = p.at("taun");
    return r;
}

// Atri et al. (1993): release alpha H (b + V1 C / (k1 + C)), pump gamma C / (k_gamma + C), influx beta;
// H = n = fraction of receptors not inactivated by calcium, tau_n dn/dt = k2^2 / (k2^2 + C^2) - n, i.e. opening rate
// k2^2 / (k2^2 + C^2) / tau_n and closing rate C^2 / (k2^2 + C^2) / tau_n
static inline void react_atri(const R& r, double C, double P, double H, double& dC, double& dP,
                              double& dH) {
    double C2 = C * C;
    double release = r.a * H * (r.bA + r.V1 * C / (r.k1 + C));
    dC = release - r.vpump * C / (r.kpump + C) + r.jleak;
    dP = -P;
    double aH = r.k22 / (r.k22 + C2) / r.taun;
    double bH = C2 / (r.k22 + C2) / r.taun;
    dH = aH * (1 - H) - bH * H;
}

static inline void react(const R& r, double C, double P, double H, double& dC, double& dP,
                         double& dH) {
    if (r.model == 1) {
        react_atri(r, C, P, H, dC, dP, dH);
        return;
    }
    double C2 = C * C, act = (r.nA == 2.0) ? C2 / (r.kA * r.kA + C2)
                                           : pow(C, r.nA) / (pow(r.kA, r.nA) + pow(C, r.nA));
    dC = r.Jin + r.a * P / (r.kP + P) * act * H - r.b * C2 / (r.kS2 + C2) - r.mu * C;
    dP = r.g * r.S / (1 + r.S) + r.rho * C / (r.kC + C) - r.lam * P;
    double x = r.gH * P / (r.dH + P), fP = 1 + x, fPq = 1 + r.qoff * x,
           fC = 1 + r.rC * C2 / (r.kR2 + C2), Q = r.kH2 / (r.kH2 + C2);
    dH = (fP * fC * Q * (1 - H) - fPq * fC * (1 - Q) * H) / r.eps;
}

// homogeneous rest state by long ODE integration (excitable regime assumed)
static void rest(const R& r, double& C, double& P, double& H) {
    C = 0.03;
    P = r.g * r.S / (1 + r.S) / r.lam + 1;
    H = 1;
    if (r.model == 1) {
        C = 0.1;
        P = 0;
        H = 0.95;
    }
    double dt = 0.01;
    for (int i = 0; i < 4000000; i++) {
        double a, b, c;
        react(r, C, P, H, a, b, c);
        C += dt * a;
        P += dt * b;
        H += dt * c;
        if (C < 0)
            C = 0;
    }
}

struct Field {
    std::vector<double> C, P, H;
};

// tridiagonal solve (I - k Lap) u = rhs, Neumann
static void implicit_diff(std::vector<double>& u, double k, std::vector<double>& cp,
                          std::vector<double>& dp) {
    int n = u.size();
    double a = -k, b = 1 + 2 * k;
    // Neumann: ghost u_{-1}=u_1 -> row0: (1+2k)u0 - 2k u1
    cp[0] = -2 * k / b;
    dp[0] = u[0] / b;
    for (int i = 1; i < n; i++) {
        double ai = a, ci = (i == n - 1) ? 0 : a;
        double bi = b;
        if (i == n - 1)
            ai = -2 * k;
        double m = bi - ai * cp[i - 1];
        cp[i] = ci / m;
        dp[i] = (u[i] - ai * dp[i - 1]) / m;
    }
    u[n - 1] = dp[n - 1];
    for (int i = n - 2; i >= 0; i--)
        u[i] = dp[i] - cp[i] * u[i + 1];
}

struct Out {
    int ok;
    double c, amp, width, Hmin;
};

// run: field F evolves; recentre so the peak stays at 0.35 L; measure speed over last Tmeas
static Out run(const Par& p, Field& F, const double rest3[3]) {
    R r = pack(p);
    int n = F.C.size();
    double dx = p.at("dx"), dt = p.at("dt");
    double kC = p.at("DC") * dt / (dx * dx), kP = p.at("DP") * dt / (dx * dx);
    std::vector<double> cp(n), dp(n), cp2(n), dp2(n);
    long nst = (long)(p.at("Trun") / dt), nmeas = (long)(p.at("Tmeas") / dt);
    double shift_total = 0;
    double xs0 = 0, ts0 = 0;
    int started = 0;
    Out o{0, 0, 0, 0, 0};
    for (long s = 0; s < nst; s++) {
        tbb::parallel_for(tbb::blocked_range<int>(0, n, 1024),
                          [&](const tbb::blocked_range<int>& br) {
                              for (int i = br.begin(); i < br.end(); i++) {
                                  double a, b, c;
                                  react(r, F.C[i], F.P[i], F.H[i], a, b, c);
                                  F.C[i] += dt * a;
                                  F.P[i] += dt * b;
                                  F.H[i] += dt * c;
                                  if (F.C[i] < 0)
                                      F.C[i] = 0;
                              }
                          });
        tbb::parallel_invoke(
            [&] {
                implicit_diff(F.C, kC, cp, dp);
            },
            [&] {
                implicit_diff(F.P, kP, cp2, dp2);
            });
        if (s % 200 == 0) {
            int im = 0;
            for (int i = 1; i < n; i++)
                if (F.C[i] > F.C[im])
                    im = i;
            if (p.at("trace") > 0 && s % 200 == 0)
                fprintf(stdout, "TRACE pert=%g t=%.1f amp=%.5f x=%.3f\n", p.at("pert"), s * dt,
                        F.C[im], shift_total + im * dx);
            if (F.C[im] < rest3[0] + 0.1) {
                return o;
            }  // died
            int target = (int)(0.35 * n);
            int sh = im - target;
            if (sh > 0) {
                for (int i = 0; i < n - sh; i++) {
                    F.C[i] = F.C[i + sh];
                    F.P[i] = F.P[i + sh];
                    F.H[i] = F.H[i + sh];
                }
                for (int i = n - sh; i < n; i++) {
                    F.C[i] = rest3[0];
                    F.P[i] = rest3[1];
                    F.H[i] = rest3[2];
                }
                shift_total += sh * dx;
            }
            if (!started && s >= nst - nmeas) {
                started = 1;
                xs0 = shift_total + target * dx;
                ts0 = s * dt;
            }
        }
    }
    int im = 0;
    for (int i = 1; i < n; i++)
        if (F.C[i] > F.C[im])
            im = i;
    double xe = shift_total + im * dx, te = nst * dt;
    o.c = (xe - xs0) / (te - ts0);
    o.amp = F.C[im];
    int a = im, b = im;
    double half = rest3[0] + 0.5 * (F.C[im] - rest3[0]);
    while (a > 0 && F.C[a] > half)
        a--;
    while (b < n - 1 && F.C[b] > half)
        b++;
    o.width = (b - a) * dx;
    double hm = 1;
    for (int i = 0; i < n; i++)
        hm = std::min(hm, F.H[i]);
    o.Hmin = hm;
    o.ok = 1;
    return o;
}

int main(int argc, char** argv) {
    Par p = defaults();
    std::string sw, k2, init;
    double lo = 0, hi = 0;
    int nv = 1;
    std::vector<double> v2;
    for (int i = 1; i < argc; i++) {
        std::string s = argv[i];
        auto e = s.find('=');
        std::string k = s.substr(0, e), v = s.substr(e + 1);
        if (k == "sweep")
            sw = v;
        else if (k == "lo")
            lo = atof(v.c_str());
        else if (k == "hi")
            hi = atof(v.c_str());
        else if (k == "n")
            nv = atoi(v.c_str());
        else if (k == "key2")
            k2 = v;
        else if (k == "init")
            init = v;
        else if (k == "v2") {
            std::stringstream ss(v);
            std::string t;
            while (std::getline(ss, t, ','))
                v2.push_back(atof(t.c_str()));
        } else {
            if (!p.v.count(k)) {
                fprintf(stderr, "unknown key %s\n", k.c_str());
                return 1;
            }
            p[k] = atof(v.c_str());
        }
    }
    if (k2.empty()) {
        k2 = "S";
        v2 = {p.at("S")};
    }
    int nl = v2.size();
    std::vector<std::vector<std::string>> lines(nl);
    tbb::parallel_for(0, nl, [&](int l) {
        Par q = p;
        q[k2] = v2[l];
        int n = (int)(q.at("L") / q.at("dx"));
        Field F{std::vector<double>(n), std::vector<double>(n), std::vector<double>(n)};
        int first = 1;
        for (int iv = 0; iv < nv; iv++) {
            double v = nv > 1 ? lo + (hi - lo) * iv / (nv - 1.0) : lo;
            if (!sw.empty())
                q[sw] = v;
            R r = pack(q);
            double rs[3];
            rest(r, rs[0], rs[1], rs[2]);
            if (first && init.empty()) {
                for (int i = 0; i < n; i++) {
                    double x = i * q.at("dx");
                    F.C[i] = rs[0] + (x < 10 ? q.at("kick") : 0);
                    F.P[i] = rs[1];
                    F.H[i] = rs[2];
                }
            }
            if (first && !init.empty()) {
                FILE* fp = fopen(init.c_str(), "r");
                char ln[512];
                fgets(ln, 512, fp);
                double s = 1 + q.at("pert");
                for (int i = 0; i < n; i++) {
                    double a, b, c;
                    fscanf(fp, "%lf %lf %lf", &a, &b, &c);
                    F.C[i] = rs[0] + s * (a - rs[0]);
                    F.P[i] = b;
                    F.H[i] = rs[2] + s * (c - rs[2]);
                }
                fclose(fp);
            }
            Par qq = q;
            if (first && init.empty())
                qq["Trun"] = q.at("Trun") * 1.5;
            Out o = run(qq, F, rs);
            first = 0;
            char buf[256];
            snprintf(buf, 256,
                     "%s=%g,%s=%g,ok=%d,c=%.5f,amp=%.4f,width=%.3f,Hmin=%.4f,Crest=%.5f,Hrest=%.4f",
                     k2.c_str(), v2[l], sw.c_str(), v, o.ok, o.c, o.amp, o.width, o.Hmin, rs[0],
                     rs[2]);
            lines[l].push_back(buf);
            fprintf(stderr, "%s\n", buf);
            if (q.at("dump") > 0 && o.ok) {
                char fn[128];
                snprintf(fn, 128, "results/profile_%s%g_%s%g.txt", k2.c_str(), v2[l], sw.c_str(),
                         v);
                FILE* fp = fopen(fn, "w");
                fprintf(fp, "# c=%.8f dx=%g n=%d\n", o.c, q.at("dx"), n);
                for (int i = 0; i < n; i++)
                    fprintf(fp, "%.10g %.10g %.10g\n", F.C[i], F.P[i], F.H[i]);
                fclose(fp);
            }
            if (!o.ok)
                break;
        }
    });
    for (auto& L : lines)
        for (auto& s : L)
            printf("%s\n", s.c_str());
}
