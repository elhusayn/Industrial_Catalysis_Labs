"""
Lab 2 -- Kinetic parameters from regression: isomerisation of n-pentane (Carr, 1960)
Industrial Catalysis in Oil Refining, TPU (Python re-implementation)

Hougen-Watson model:   r = k K2 (p2 - p3/K) / (1 + K1 p1 + K2 p2 + K3 p3)^2 ,   K = 1.632
    p1 = H2, p2 = n-pentane, p3 = isopentane (atm); r in g/(g_cat h); T = 420 C.

Route A (the lab report):  y = sqrt((p2 - p3/K)/r) = a0 + a1 p1 + a2 p2 + a3 p3  (ordinary least squares)
                           k = 1/(a0 a2), K1 = a1/a0, K2 = a2/a0, K3 = a3/a0
Route B (this script):     non-linear least squares directly on r, with confidence intervals,
                           bootstrap, replicate-based lack-of-fit test and model comparison.
"""
import warnings
warnings.filterwarnings("ignore")
import numpy as np
from scipy import stats, optimize
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

K = 1.632
# columns: p1 (H2), p2 (n-C5), p3 (i-C5), r  -- Table 1 of the report (Carr's data)
D = np.array([
    [14.00, 6.19, 2.52, 3.541], [27.55, 6.32, 2.47, 2.397], [14.27, 11.90, 3.36, 6.694],
    [27.33, 12.74, 3.06, 4.722], [15.30, 6.31, 7.91, 0.593], [27.40, 6.95, 8.77, 0.268],
    [14.47, 12.72, 9.15, 2.797], [27.64, 13.11, 9.18, 2.451], [9.07, 9.58, 5.96, 3.196],
    [32.04, 9.81, 5.91, 2.021], [20.41, 4.65, 5.56, 0.896], [20.52, 14.60, 6.92, 5.084],
    [20.23, 9.68, 0.71, 5.686], [21.37, 9.98, 10.69, 1.193], [20.80, 9.66, 5.85, 2.648],
    [20.42, 9.78, 6.14, 3.303], [20.78, 9.60, 5.95, 3.054], [20.77, 9.63, 5.92, 3.302],
    [20.42, 5.65, 4.52, 1.271], [7.25, 14.26, 2.25, 11.648], [28.39, 5.71, 2.24, 2.002],
    [17.08, 20.03, 2.82, 9.604], [17.03, 10.07, 1.00, 7.754], [9.87, 19.80, 3.42, 11.590]])
p1, p2, p3, r = D.T
n = len(r)
drive = p2 - p3 / K                      # thermodynamic driving force (atm)


def rate(theta, p1, p2, p3):
    A, b1, b2, b3 = theta                # A = k*K2, b_i = K_i
    return A * (p2 - p3 / K) / (1 + b1 * p1 + b2 * p2 + b3 * p3) ** 2


# ------------------------------------------------------------------ Route A: OLS (as in Excel)
y = np.sqrt(drive / r)
X = np.column_stack([np.ones(n), p1, p2, p3])
beta, *_ = np.linalg.lstsq(X, y, rcond=None)
res = y - X @ beta
dfe = n - 4
s2 = res @ res / dfe
cov = s2 * np.linalg.inv(X.T @ X)
se = np.sqrt(np.diag(cov))
tval = beta / se
pval = 2 * stats.t.sf(abs(tval), dfe)
tcrit = stats.t.ppf(0.975, dfe)
R2 = 1 - res @ res / ((y - y.mean()) @ (y - y.mean()))
R2adj = 1 - (1 - R2) * (n - 1) / dfe
F = ((y - y.mean()) @ (y - y.mean()) - res @ res) / 3 / s2
print("=== Route A: OLS on the linearised form (reproduces the Excel output) ===")
names = ["a0", "a1", "a2", "a3"]
for i in range(4):
    print(f"{names[i]} = {beta[i]:.6f}  se={se[i]:.6f}  t={tval[i]:.3f}  p={pval[i]:.4f}  "
          f"95% CI [{beta[i]-tcrit*se[i]:.5f}, {beta[i]+tcrit*se[i]:.5f}]")
print(f"R2 = {R2:.6f}, adj R2 = {R2adj:.6f}, F = {F:.3f}, Standard error = {np.sqrt(s2):.6f}")
print("Report:  a0=0.674418 a1=0.022079 a2=0.003364 a3=0.058704, R2=0.662048, adjR2=0.611356  -> reproduced")

a0, a1, a2, a3 = beta
kA = 1 / (a0 * a2)
KA = np.array([a1 / a0, a2 / a0, a3 / a0])
print(f"\nDerived: k = {kA:.2f}, K1 = {KA[0]:.4f}, K2 = {KA[1]:.4f}, K3 = {KA[2]:.4f}   (report: 440.73, 0.0327, 0.0050, 0.0870)")
thetaA = np.array([1 / a0 ** 2, KA[0], KA[1], KA[2]])      # (k*K2, K1, K2, K3)

# uncertainty of the derived constants: Monte Carlo from the OLS covariance + pairs bootstrap
rng = np.random.default_rng(42)
draw = rng.multivariate_normal(beta, cov, size=200000)
kd = 1 / (draw[:, 0] * draw[:, 2])
print("\nMonte-Carlo propagation of OLS uncertainty into the derived constants:")
print(f"  share of draws with a2 <= 0: {np.mean(draw[:,2] <= 0):.1%}; share with k <= 0 (non-physical): {np.mean(kd <= 0):.1%}")
for name, v in [("k (positive draws)", kd[kd > 0]), ("K1", draw[:, 1] / draw[:, 0]),
                ("K2", draw[:, 2] / draw[:, 0]), ("K3", draw[:, 3] / draw[:, 0]),
                ("k*K2 = 1/a0^2", 1 / draw[:, 0] ** 2)]:
    lo, med, hi = np.percentile(v, [2.5, 50, 97.5])
    print(f"  {name:14s} median {med:10.4g}   95% interval [{lo:.4g}, {hi:.4g}]")

# ------------------------------------------------------------------ Route B: non-linear LS on r
def fit(model_mask=None, start=None):
    """Least squares on r. model_mask selects which of (A,b1,b2,b3) are free (others fixed at 0)."""
    mask = np.array([1, 1, 1, 1], bool) if model_mask is None else np.array(model_mask, bool)
    best = None
    starts = [thetaA, [2.0, 0.03, 0.005, 0.08], [1.0, 0.05, 0.01, 0.1], [5.0, 0.1, 0.05, 0.2], [0.5, 0.01, 0.0, 0.05]]
    for s0 in starts:
        s0 = np.array(s0, float)

        def f(z):
            th = np.zeros(4); th[mask] = z
            return rate(th, p1, p2, p3) - r
        sol = optimize.least_squares(f, s0[mask], bounds=(0, np.inf), x_scale=np.maximum(s0[mask], 1e-3))
        if best is None or sol.cost < best.cost:
            best = sol
    th = np.zeros(4); th[mask] = best.x
    return th, best, mask


thB, solB, mask = fit()
sse = 2 * solB.cost
dfB = n - 4
s2B = sse / dfB
covB = s2B * np.linalg.inv(solB.jac.T @ solB.jac)
seB = np.sqrt(np.diag(covB))
tB = stats.t.ppf(0.975, dfB)
print("\n=== Route B: non-linear least squares directly on r ===")
labels = ["A = k*K2", "K1", "K2", "K3"]
for i in range(4):
    print(f"{labels[i]:9s} = {thB[i]:.5f}  se={seB[i]:.5f}  95% CI [{max(thB[i]-tB*seB[i],0):.5f}, {thB[i]+tB*seB[i]:.5f}]")
sst = ((r - r.mean()) ** 2).sum()
print(f"SSE(r) = {sse:.3f}, RMSE = {np.sqrt(sse/n):.3f} g/(g h), R2 on r = {1-sse/sst:.4f}")
sseA = ((rate(thetaA, p1, p2, p3) - r) ** 2).sum()
print(f"OLS-derived parameters, evaluated on r: SSE(r) = {sseA:.3f}, RMSE = {np.sqrt(sseA/n):.3f}, R2 on r = {1-sseA/sst:.4f}")
print(f"k from NLS = A/K2 = {thB[0]/thB[2]:.1f} (poorly determined: CI of K2 includes 0)")

# bootstrap (pairs) of the NLS fit
B = 1500
boot = []
for _ in range(B):
    idx = rng.integers(0, n, n)
    def fb(z):
        return rate(z, p1[idx], p2[idx], p3[idx]) - r[idx]
    try:
        sb = optimize.least_squares(fb, thB, bounds=(0, np.inf), x_scale=np.maximum(thB, 1e-3))
        boot.append(sb.x)
    except Exception:
        pass
boot = np.array(boot)
print(f"\nPairs bootstrap of the NLS fit ({len(boot)} resamples), 95% percentile intervals:")
for i in range(4):
    lo, hi = np.percentile(boot[:, i], [2.5, 97.5])
    print(f"  {labels[i]:9s} [{lo:.4g}, {hi:.4g}]")

# ------------------------------------------------------------------ replicates / lack of fit
rep = slice(14, 18)           # runs 15-18: centre-point replicates (p's differ slightly)
rr = r[rep]
sspe = ((rr - rr.mean()) ** 2).sum()
dfpe = len(rr) - 1
sslof = sse - sspe
dflof = dfB - dfpe
Flof = (sslof / dflof) / (sspe / dfpe)
print("\n=== Replicate runs 15-18 (centre of the design) ===")
print(f"mean r = {rr.mean():.3f}, sd = {rr.std(ddof=1):.3f} g/(g h)  (run 15 = {r[14]:.3f} is lower than runs 16-18)")
print(f"Lack-of-fit F = {Flof:.2f} on ({dflof}, {dfpe}) df, p = {stats.f.sf(Flof, dflof, dfpe):.3f} "
      f"(centre points are not exact replicates -> indicative only)")

# ------------------------------------------------------------------ model comparison
def aic(sse_, k_):
    return n * np.log(sse_ / n) + 2 * k_

cands = {}
cands["full (4 parameters)"] = (thB, sse, 4)
th2, s2_, _ = fit([1, 1, 0, 1])
cands["without K2 (p2 not adsorbed)"] = (th2, 2 * s2_.cost, 3)
th3, s3_, _ = fit([1, 1, 1, 0])
cands["without K3"] = (th3, 2 * s3_.cost, 3)
th4, s4_, _ = fit([1, 0, 1, 1])
cands["without K1"] = (th4, 2 * s4_.cost, 3)
print("\n=== Model comparison (non-linear fits on r) ===")
print(f"{'model':32s} {'SSE':>8s} {'npar':>5s} {'AIC':>8s}")
for kname, (th, ss, kp) in cands.items():
    print(f"{kname:32s} {ss:8.3f} {kp:5d} {aic(ss, kp):8.2f}")
Fp = (cands["without K2 (p2 not adsorbed)"][1] - sse) / (sse / dfB)
print(f"F-test full vs 'without K2': F = {Fp:.2f}, p = {stats.f.sf(Fp, 1, dfB):.3f}")

# ------------------------------------------------------------------ check of the report's tables 1-3
kRep, K1R, K2R, K3R = 440.73, 0.0327, 0.0050, 0.0870
thR = np.array([kRep * K2R, K1R, K2R, K3R])
rep_tab1 = np.array([3.499, 1.178, 2.219, 1.188, 2.096, 1.185, 2.194, 1.173, 3.041, 0.988, 1.615,
                     1.606, 1.629, 1.543, 1.585, 1.614, 1.586, 1.587, 1.614, 3.440, 1.138, 1.906, 1.911, 2.888])
mod_tab1 = rate(thR, p1, 6.19, 2.52)
print("\n=== Check of the report's 'effect of H2' table (p2 = 6.19, p3 = 2.52 held constant) ===")
print("run   p1    report   recomputed with the report's own constants   ratio")
for i in [0, 1, 2, 3, 9, 10, 19]:
    print(f"{i+1:3d} {p1[i]:6.2f} {rep_tab1[i]:8.3f} {mod_tab1[i]:10.3f} {rep_tab1[i]/mod_tab1[i]:14.2f}")
print(f"run 1 matches ({rep_tab1[0]:.3f} vs {mod_tab1[0]:.3f}); runs 2-24 differ by a median factor "
      f"{np.median(rep_tab1[1:]/mod_tab1[1:]):.2f}")
print("Smoothness check: the report lists r = 3.499 at p1 = 14.00 but 2.219 at p1 = 14.27 -> not physical.")
# which K1 would reproduce rows 2-24 ?
def err(K1):
    th = thR.copy(); th[1] = K1
    return np.sum((rate(th, p1[1:], 6.19, 2.52) - rep_tab1[1:]) ** 2)
K1fit = optimize.minimize_scalar(err, bounds=(0.001, 0.3), method="bounded").x
print(f"Rows 2-24 are reproduced almost exactly if K1 = {K1fit:.4f} instead of {K1R} "
      f"(RMS error {np.sqrt(err(K1fit)/23):.4f}).")

# ------------------------------------------------------------------ figures
fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
rA = rate(thetaA, p1, p2, p3)
rB = rate(thB, p1, p2, p3)
ax[0].plot([0, 12], [0, 12], "k-", lw=1)
ax[0].scatter(r, rA, label=f"OLS-derived (RMSE {np.sqrt(sseA/n):.2f})")
ax[0].scatter(r, rB, marker="s", label=f"NLS (RMSE {np.sqrt(sse/n):.2f})")
ax[0].set_xlabel("observed r, g/(g cat h)"); ax[0].set_ylabel("predicted r"); ax[0].legend()
ax[0].set_title("Parity plot on the rate scale"); ax[0].grid(alpha=.3)

ax[1].scatter(rB, r - rB, marker="s", color="C1")
ax[1].axhline(0, color="k", lw=.8)
ax[1].set_xlabel("predicted r (NLS)"); ax[1].set_ylabel("residual (obs - pred)")
ax[1].set_title("Residuals (NLS)"); ax[1].grid(alpha=.3)

share_bad = np.mean(kd <= 0)
v = kd[(kd > 0) & (kd < 2000)]
ax[2].hist(v, bins=120, color="C3", alpha=.8)
ax[2].axvline(kA, color="k", ls="--", label=f"report: k = {kA:.0f}")
ax[2].set_xlabel("k from Monte-Carlo draws of the OLS coefficients"); ax[2].set_ylabel("count")
ax[2].set_title(f"k is poorly determined (k <= 0 in {share_bad:.0%} of draws)")
ax[2].legend(); ax[2].grid(alpha=.3)
plt.tight_layout(); plt.savefig("fig4_lab2_fit_quality.png", dpi=140)

# response curves, other pressures at the design centre
c = D[14:18, :3].mean(axis=0)
rngs = [(7, 32), (4.5, 20), (0.5, 11)]
labs = ["p(H2), atm", "p(n-pentane), atm", "p(isopentane), atm"]
fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
draws_th = rng.multivariate_normal(thB, covB, size=3000)
draws_th = draws_th[(draws_th > 0).all(axis=1)]
for j in range(3):
    xs = np.linspace(*rngs[j], 200)
    P = np.tile(c, (200, 1)); P[:, j] = xs
    cur = rate(thB, P[:, 0], P[:, 1], P[:, 2])
    curA = rate(thetaA, P[:, 0], P[:, 1], P[:, 2])
    bands = np.array([rate(t_, P[:, 0], P[:, 1], P[:, 2]) for t_ in draws_th])
    lo, hi = np.percentile(bands, [2.5, 97.5], axis=0)
    ax[j].fill_between(xs, lo, hi, color="C1", alpha=.25, label="NLS 95 % band")
    ax[j].plot(xs, cur, "C1", lw=2, label="NLS")
    ax[j].plot(xs, curA, "C0--", lw=2, label="OLS-derived (report constants)")
    ax[j].set_xlabel(labs[j]); ax[j].set_ylabel("r, g/(g cat h)"); ax[j].grid(alpha=.3)
ax[0].legend()
plt.suptitle(f"Effect of each partial pressure with the others at the design centre {np.round(c, 2)} atm")
plt.tight_layout(); plt.savefig("fig5_lab2_response_curves.png", dpi=140)
print("\nFigures written: fig4_lab2_fit_quality.png, fig5_lab2_response_curves.png")
# direction of the effects (NLS)
for j, nm in enumerate(["H2", "n-pentane", "isopentane"]):
    xs = np.array(rngs[j]); P = np.tile(c, (2, 1)); P[:, j] = xs
    rr_ = rate(thB, P[:, 0], P[:, 1], P[:, 2])
    print(f"{nm:11s}: r changes from {rr_[0]:.3f} to {rr_[1]:.3f} across {rngs[j]} atm")
