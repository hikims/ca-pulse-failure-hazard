// Banded LU with partial pivoting and solve: same storage and semantics as LAPACK dgbsv (column-major AB,
// ldab = 2kl+ku+1, A(i,j) at AB[kv+i-j + (j-1)*ldab], 1-based i,j, kv = kl+ku). Translation of dgbtf2 + dgbtrs.
#pragma once
#include <cmath>
#include <algorithm>

inline void my_gbsv(int n, int kl, int ku, double* AB, int ldab, int* ipiv, double* b, int* info) {
    int kv = kl + ku;
    *info = 0;
    auto A = [&](int i, int j) -> double& {
        return AB[(size_t)(kv + i - j) + (size_t)(j - 1) * ldab];
    };
    int ju = 1;
    for (int j = 1; j <= n; j++) {
        if (j + kv <= n)
            for (int i = 1; i <= kl; i++)
                AB[(size_t)(i - 1) + (size_t)(j + kv - 1) * ldab] =
                    0.0;  // fill-in rows of column j+kv
        int km = std::min(kl, n - j);
        int p = 0;
        double mx = fabs(A(j, j));
        for (int q = 1; q <= km; q++) {
            double v = fabs(A(j + q, j));
            if (v > mx) {
                mx = v;
                p = q;
            }
        }
        ipiv[j - 1] = j + p;
        if (A(j + p, j) != 0.0) {
            ju = std::max(ju, std::min(j + ku + p, n));
            if (p)
                for (int k = j; k <= ju; k++)
                    std::swap(A(j + p, k), A(j, k));
            if (km > 0) {
                double r = 1.0 / A(j, j);
                for (int i = 1; i <= km; i++)
                    A(j + i, j) *= r;
                for (int k = j + 1; k <= ju; k++) {
                    double a = A(j, k);
                    if (a != 0.0)
                        for (int i = 1; i <= km; i++)
                            A(j + i, k) -= A(j + i, j) * a;
                }
            }
        } else if (*info == 0)
            *info = j;
    }
    if (*info)
        return;
    for (int j = 1; j < n; j++) {
        int lm = std::min(kl, n - j), l = ipiv[j - 1];
        if (l != j)
            std::swap(b[l - 1], b[j - 1]);
        double bj = b[j - 1];
        if (bj != 0.0)
            for (int i = 1; i <= lm; i++)
                b[j + i - 1] -= A(j + i, j) * bj;
    }
    for (int j = n; j >= 1; j--) {
        b[j - 1] /= A(j, j);
        double bj = b[j - 1];
        int i0 = std::max(1, j - kv);
        for (int i = i0; i < j; i++)
            b[i - 1] -= A(i, j) * bj;
    }
}
