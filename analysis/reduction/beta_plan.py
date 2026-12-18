"""job list for the beta rate scan: alpha = own fold + mu, mu for predicted rates (all-theory K)."""
from normal_form import mu_for_rate
BETAS = {9: dict(g=0.73455, kap=1.9601, K=0.3917, fold=12.79553, cs=1.2137),
         12: dict(g=0.69968, kap=2.1480, K=0.2652, fold=16.64373, cs=1.3004)}
if __name__ == '__main__':
  for B, p in BETAS.items():
    for rho in (1000, 3000, 10000, 30000, 100000):
        for r in (3e-3, 1e-3, 3e-4, 1e-4):
            mu = mu_for_rate(r, rho, p['K'], p['g'], p['kap'])
            print(B, p['cs'], rho, f"{p['fold'] + mu:.6f}", f"{mu:.5f}", r)
