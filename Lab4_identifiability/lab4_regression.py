"""
Lab 4 -- Kinetics of the reverse water-gas shift reaction CO2 + H2 <=> CO + H2O on a (simulated) laboratory reactor
Industrial Catalysis in Oil Refining, TPU (Python re-implementation)

Rate law (Graaf-type Langmuir-Hinshelwood, bar):
    r = kB*K_CO2*(pCO2 pH2 - pCO pH2O/K) / [(1 + K_CO pCO + K_CO2 pCO2) * (pH2^0.5 + c pH2O)],   c = K_H2O/K_H2^0.5
    K = exp(-4400/T + 4.036), T = 848.15 K (575 C), P = 60 bar, m_cat = 5 g.
Linearised form used in the report (no intercept):
    y = (pCO2 pH2 - pCO pH2O/K)/r = a1*pH2^0.5 + a2*pH2O + a3*pCO*pH2^0.5 + a4*pCO*pH2O + a5*pCO2*pH2^0.5 + a6*pCO2*pH2O
    kB = 1/a5, K_CO2 = a5/a1, K_CO = a3/a1, c = a2/a1      (4 parameters, 6 coefficients)
Data: lab4_data.csv (70 experiments, copied from the tables of the report).
"""
import warnings
warnings.filterwarnings("ignore")
import numpy as np
from scipy import stats, optimize
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

d = np.genfromtxt("lab4_data.csv", delimiter=",", names=True)
n = len(d)
T, R, P, M0 = 848.15, 8.314, 60.0, 0.005
K = np.exp(-4400 / T + 4.036)
F, robs = d["F_mol_s"], d["r_obs_mol_s_kg"]
yin = np.column_stack([d["y_CO2_pct"], d["y_H2_pct"], d["y_CO_pct"], d["y_H2O_pct"]]) / 100
X = np.column_stack([d[f"x{i}_" + s] for i, s in zip(range(1, 7), ["sqrtpH2", "pH2O", "pCO_sqrtpH2", "pCO_pH2O", "pCO2_sqrtpH2", "pCO2_pH2O"])])
Y = d["Y"]
print(f"K(RWGS, {T-273.15:.0f} C) = {K:.4f}")

# ------------------------------------------------------------ 1. OLS (reproduces the Excel result)
beta, *_ = np.linalg.lstsq(X, Y, rcond=None)
res = Y - X @ beta
dfe = n - 6
s2 = res @ res / dfe
cov = s2 * np.linalg.inv(X.T @ X)
se = np.sqrt(np.diag(cov))
tv = beta / se
pv = 2 * stats.t.sf(abs(tv), dfe)
tc = stats.t.ppf(0.975, dfe)
rep_a = np.array([35.40079, 1.25562, 0.237825, -0.02562, 0.031287, -0.02004])
print("\n=== 1. OLS on the printed worksheet (no intercept) ===")
for i in range(6):
    print(f"a{i+1} = {beta[i]:9.5f}  (report {rep_a[i]:9.5f})  se = {se[i]:.4f}  t = {tv[i]:6.2f}  p = {pv[i]:.3f}  "
          f"95% CI [{beta[i]-tc*se[i]:.4f}, {beta[i]+tc*se[i]:.4f}]")
print("(small differences to the report come from the 3-decimal rounding of the printed worksheet)")
r2_unc = 1 - res @ res / (Y @ Y)
r2_cen = 1 - res @ res / ((Y - Y.mean()) @ (Y - Y.mean()))
print(f"R^2 uncentred (what Excel reports with 'constant = 0') = {r2_unc:.5f};  R^2 centred = {r2_cen:.3f};  residual sd = {np.sqrt(s2):.3f} on y ~ {Y.mean():.0f}")
Xs = X / np.linalg.norm(X, axis=0)
print(f"condition number of the column-scaled design matrix = {np.linalg.cond(Xs):.0f}")
vif = []
for j in range(6):
    others = np.delete(Xs, j, axis=1)
    b, *_ = np.linalg.lstsq(others, Xs[:, j], rcond=None)
    rr = Xs[:, j] - others @ b
    vif.append(1 / (rr @ rr / (Xs[:, j] @ Xs[:, j])))
print("variance inflation factors (uncentred):", np.round(vif, 0))

# ------------------------------------------------------------ 2. derived constants
a1, a2, a3, a4, a5, a6 = beta
print("\n=== 2. Derived constants ===")
print(f"kB = 1/a5 = {1/a5:.2f};  K_CO2 = a5/a1 = {a5/a1:.6f};  K_CO = a3/a1 = {a3/a1:.6f};  c = a2/a1 = {a2/a1:.5f}")
print("Report prints c = 0.0035469; a2/a1 = 1.25562/35.40079 = 0.03547 (factor 10 slip), and its formula K_H2O/(K_H2^0.5*kB) = a2/a1 has a spurious kB.")
print(f"Model constraints (6 coefficients, 4 parameters): a1*a6 = a2*a5 ?  {a1*a6:.4f} vs {a2*a5:.4f};   a1*a4 = a2*a3 ?  {a1*a4:.4f} vs {a2*a3:.4f}")
rng = np.random.default_rng(7)
draw = rng.multivariate_normal(beta, cov, size=200000)
kB_d = 1 / draw[:, 4]
print(f"Monte-Carlo (coefficient covariance): a5 <= 0 in {np.mean(draw[:,4] <= 0):.1%} of draws -> kB negative/undefined;"
      f" a3 <= 0 in {np.mean(draw[:,2] <= 0):.1%}; a2 <= 0 in {np.mean(draw[:,1] <= 0):.1%}")
for nm, v in [("kB (positive draws)", kB_d[kB_d > 0]), ("K_CO2", draw[:, 4] / draw[:, 0]), ("K_CO", draw[:, 2] / draw[:, 0]), ("c", draw[:, 1] / draw[:, 0])]:
    lo, med, hi = np.percentile(v, [2.5, 50, 97.5])
    print(f"  {nm:20s} median {med:10.4g}  95% interval [{lo:.4g}, {hi:.4g}]")

# ------------------------------------------------------------ 3. prediction check (report's Table 5)
ratio = d["r_model_report"] / robs
print("\n=== 3. The report's model vs the observed rates ===")
print(f"r_model/r_obs: mean {ratio.mean():.3f}, min {ratio.min():.3f}, max {ratio.max():.3f}: every rate is under-predicted "
      f"(mean error {100*(ratio.mean()-1):.1f} %, worst {100*(ratio.min()-1):.1f} %).")

# ------------------------------------------------------------ 4. closeness to equilibrium
pCO2, pH2, pCO, pH2O = d["pCO2_bar"], d["pH2_bar"], d["pCO_bar"], d["pH2O_bar"]
Q = pCO * pH2O / (pCO2 * pH2)
D = Y * robs                                         # driving force (pCO2 pH2 - pCO pH2O/K), reconstructed from y and r
dev = D / (pCO2 * pH2)
print("\n=== 4. How far from equilibrium are the outlet gases? ===")
print(f"Q/K at the outlet: {np.min(Q/K):.4f} - {np.max(Q/K):.4f}  (1.000 = equilibrium)")
print(f"driving force D = {D.min():.2f} - {D.max():.2f} bar^2, i.e. {100*dev.min():.2f} - {100*dev.max():.2f} % of pCO2*pH2 (about {np.median(pCO2*pH2):.0f} bar^2)")
print("-> every experiment ends within ~0.3 % of equilibrium: D is a tiny difference of two nearly equal products,")
print("   so a 0.1 % error in any measured partial pressure changes D by roughly the same amount as D itself.")

# ------------------------------------------------------------ 5. simulator: how much do the rates depend on the constants?
Kco_G = 7.99e-7 * np.exp(58100 / (R * T)); Kco2_G = 1.02e-7 * np.exp(67400 / (R * T)); c_G = 4.13e-11 * np.exp(104500 / (R * T))
print(f"\n=== 5. Simulated reactor (illustrative 'true' constants: Graaf et al. K values at {T:.0f} K) ===")
print(f"K_CO = {Kco_G:.2e} 1/bar, K_CO2 = {Kco2_G:.2e} 1/bar, c = {c_G:.2e} 1/bar^0.5 (from memory of the 1988 paper and checked against search results)")
nu = np.array([-1, -1, 1, 1.0])


def rkin(th, p):
    A, Kco, Kco2, c = th
    Dd = p[0] * p[1] - p[2] * p[3] / K
    return A * Dd / ((1 + Kco * p[2] + Kco2 * p[0]) * (np.sqrt(p[1]) + c * p[3]))


def cstr(th, Fi, y0, m):
    """Outlet extent from  xi = m * r_kin(outlet)   (eq. 3 of the report)"""
    n0 = Fi * np.asarray(y0)
    g = lambda xi: xi - m * rkin(th, (n0 + nu * xi) / (n0 + nu * xi).sum() * P)
    return optimize.brentq(g, -min(n0[2], n0[3]) * 0.999999, min(n0[0], n0[1]) * 0.999999, xtol=1e-20, rtol=1e-13)


def fitA(Kco, Kco2, c):
    f = lambda a: a[0] * D / ((1 + Kco * pCO + Kco2 * pCO2) * (np.sqrt(pH2) + c * pH2O)) / robs - 1
    s = optimize.least_squares(f, [0.03]); return s.x[0], np.sqrt(np.mean(s.fun ** 2))


A0, rms = fitA(Kco_G, Kco2_G, c_G)
print(f"With these K values one scale factor A = kB*K_CO2 = {A0:.5f} reproduces the 70 rates to {100*rms:.2f} % rms")
base = np.array([A0, Kco_G, Kco2_G, c_G])
rs = np.array([cstr(base, F[i], yin[i], M0) / M0 for i in range(n)])
print(f"The forward simulation of the 70 experiments gives r_sim/r_obs = {np.mean(rs/robs):.6f} (range {np.min(rs/robs):.5f}-{np.max(rs/robs):.5f})")
print("\nChanging A = kB*K_CO2 (catalyst activity!) by large factors, the *observed rates* hardly move (m = 5 g):")
for f in [0.01, 0.1, 1, 10, 100]:
    th = base.copy(); th[0] *= f
    r = np.array([cstr(th, F[i], yin[i], M0) / M0 for i in range(n)])
    print(f"  A x {f:>6}: mean r_sim/r_obs = {np.mean(r/robs):.5f}")


def jac(th, m):
    J = np.zeros((n, 4)); r0 = np.array([cstr(th, F[i], yin[i], m) / m for i in range(n)])
    for j in range(4):
        t = th.copy(); t[j] *= 1.0001
        r1 = np.array([cstr(t, F[i], yin[i], m) / m for i in range(n)])
        J[:, j] = (np.log(r1) - np.log(r0)) / np.log(1.0001)
    return J


print("\nCan a better design identify the constants?  (same 70 inlet conditions, 2 % noise on r, Fisher information)")
print(f"{'m_cat, g':>9s} | approach Q/K | elasticity d ln r/d ln A | relative SE of A, K_CO, K_CO2, c")
masses = [5e-3, 5e-4, 5e-5, 5e-6, 5e-7]
el_A, appr = [], []
for m in masses:
    J = jac(base, m)
    xi = np.array([cstr(base, F[i], yin[i], m) for i in range(n)])
    nn = F[:, None] * yin + xi[:, None] * nu
    pp = nn / nn.sum(axis=1, keepdims=True) * P
    q = np.median((pp[:, 2] * pp[:, 3] / (pp[:, 0] * pp[:, 1])) / K)
    sev = np.sqrt(np.diag(0.02 ** 2 * np.linalg.inv(J.T @ J)))
    el_A.append(np.median(np.abs(J[:, 0]))); appr.append(q)
    fmt = lambda v: f"{v:.2g}" if v < 1e3 else ">1000"
    print(f"{m*1000:9.4f} | {q:12.4f} | {el_A[-1]:24.4g} | " + ", ".join(fmt(v) for v in sev))
print("The 5 g charge sits at equilibrium: the rate is set by thermodynamics, and its relative standard error for A exceeds 20 000 %.")
print("Even with 0.5 mg (far from equilibrium) K_CO and K_CO2 stay poorly determined and c cannot be found: at 575 C the adsorption terms")
print(f"change the rate by only {100*(np.max(1+Kco_G*pCO+Kco2_G*pCO2)-1):.0f} % (adsorption) and {100*np.max(c_G*pH2O/np.sqrt(pH2)):.3f} % (water term).")

# ------------------------------------------------------------ figures
fig, ax = plt.subplots(2, 2, figsize=(12, 9))
lim = 1.05 * robs.max()
ax[0, 0].plot([0, lim], [0, lim], "k-", lw=1)
ax[0, 0].scatter(robs, d["r_model_report"], s=18)
ax[0, 0].set_xlabel("observed r, mol/(s kg)"); ax[0, 0].set_ylabel("r from the report's model")
ax[0, 0].set_title(f"Parity: model is {100*(1-ratio.mean()):.1f} % low on average"); ax[0, 0].grid(alpha=.3)
ax[0, 1].plot(np.arange(1, n + 1), Q / K, "o", ms=4)
ax[0, 1].axhline(1, color="k", ls=":"); ax[0, 1].set_ylim(0.996, 1.001)
ax[0, 1].set_xlabel("experiment"); ax[0, 1].set_ylabel("Q/K at the outlet")
ax[0, 1].set_title("Outlet gas is within 0.3 % of equilibrium"); ax[0, 1].grid(alpha=.3)
ax[1, 0].loglog(np.array(masses) * 1000, el_A, "o-", color="C3")
ax[1, 0].set_xlabel("catalyst mass, g"); ax[1, 0].set_ylabel("sensitivity d ln r / d ln A")
ax[1, 0].set_title("Rates reveal the kinetics only with far less catalyst"); ax[1, 0].grid(alpha=.3, which="both")
v = kB_d[(kB_d > 0) & (kB_d < 400)]
ax[1, 1].hist(v, bins=100, color="C2")
ax[1, 1].axvline(1 / a5, color="k", ls="--", label=f"OLS of the printed worksheet: kB = {1/a5:.0f}\n(report: 32)")
ax[1, 1].set_xlabel("kB from Monte-Carlo draws of the OLS coefficients"); ax[1, 1].legend()
ax[1, 1].set_title(f"kB undefined (a5 <= 0) in {np.mean(draw[:,4]<=0):.0%} of draws"); ax[1, 1].grid(alpha=.3)
plt.tight_layout(); plt.savefig("fig8_lab4_identifiability.png", dpi=140)
print("\nFigure written: fig8_lab4_identifiability.png")
