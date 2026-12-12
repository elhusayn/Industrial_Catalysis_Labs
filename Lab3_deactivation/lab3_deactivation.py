"""
Lab 3 -- Catalyst deactivation (Python re-implementation)
Industrial Catalysis in Oil Refining, TPU.   Variant 6 (data as printed in the report).

Part 1  Sintering (-dS/dt = k S^n) + attrition: time until the nominal productivity falls by 5 %
        G = m_cat * k_sp * s_sp * eta   ->   G(t)/G0 = [m(t)/m0] * [S(t)/S0]  (k_sp, eta constant)
Part 2  Coke on gamma-Al2O3: coverage theta, shape factor lambda, structure parameter psi, film thickness t
        A_KM = A0 (1-X)(1-theta) + Ag X ; zeta = Ag X / A_KM ; psi = A_KM / (A0 (1-X))
        theta = 1 - psi (1 - zeta) ; lambda = 1 + (psi - 1)/theta = Ag X / (A0 (1-X) theta)
        V_KM = V0 (1-X) - X/rho_g ; t = (X/rho_g) / (A0 (1-X) theta)
"""
import warnings
warnings.filterwarnings("ignore")
import numpy as np
from scipy import optimize, stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = 8.314

# =============================================================== PART 1
VARIANTS = {  # no: (S0, m0, m5000, m6000, m7000, m8000, k0, E, T, n)
    1: (90, 2100, 2051.00, 2048.00, 2044.00, 2039.00, 5e-5, 14000, 800, 2.5),
    2: (66, 3600, 3528.99, 3510.19, 3493.10, 3474.65, 5e-5, 14500, 810, 2.6),
    3: (58, 2670, 2616.97, 2604.59, 2591.82, 2577.73, 8e-5, 16000, 850, 2.0),
    4: (102, 3010, 2949.88, 2934.82, 2920.51, 2905.76, 6e-5, 12500, 865, 2.1),
    5: (120, 1800, 1765.22, 1755.86, 1746.85, 1738.15, 5e-6, 13500, 890, 2.9),
    6: (240, 1950, 1912.29, 1902.41, 1893.03, 1883.39, 2e-5, 12500, 870, 3.0),
    7: (188, 990, 971.76, 966.98, 961.60, 956.28, 2e-6, 15500, 905, 3.4),
    8: (196, 850, 834.35, 828.84, 825.63, 820.31, 3e-6, 13000, 1000, 3.6),
    9: (111, 1400, 1372.27, 1366.68, 1359.28, 1351.20, 1e-6, 16500, 990, 3.4),
    10: (129, 3500, 3430.20, 3413.39, 3395.49, 3378.57, 1e-5, 11000, 880, 3.2),
}
TIMES = np.array([0, 5000, 6000, 7000, 8000], float)


def k_sint(k0, E, T, Rg=R):
    return k0 * np.exp(-E / (Rg * T))


def S_of_t(t, S0, k, n):
    """Integral of -dS/dt = k S^n.  n = 1 gives the exponential law."""
    if abs(n - 1) < 1e-12:
        return S0 * np.exp(-k * t)
    return (S0 ** (1 - n) + (n - 1) * k * t) ** (1.0 / (1 - n))


def t_loss(frac, S0, k, n, mass_fn=None):
    """Time (h) for G/G0 to drop to 1-frac, with optional attrition law m(t)/m0 = mass_fn(t)."""
    def f(t):
        g = S_of_t(t, S0, k, n) / S0
        if mass_fn is not None:
            g *= mass_fn(t)
        return g - (1 - frac)
    return optimize.brentq(f, 0, 1e6)


S0, m0, *ms, k0, E, T, n = VARIANTS[6]
ms = np.array([m0] + ms)
dM = m0 - ms
J = dM / m0 * 100
print("=== PART 1: sintering + attrition, variant 6 ===")
k = k_sint(k0, E, T)
print(f"k = {k:.5e}  (R = 8.314). The report prints R = 8.413 in the formula; with 8.413 k would be "
      f"{k_sint(k0, E, T, 8.413):.4e}, but its number 3.55226E-06 corresponds to R = 8.314.")
print("attrition J (%):", np.round(J, 3), " (report: 1.934, 2.441, 2.922, 3.416)")

# --- attrition laws
t5 = TIMES[1:]
d5 = dM[1:]
A_rep = d5[0] / t5[0] ** 2                      # report: A t^2 through the 5000 h point only
A_ls = (d5 * t5 ** 2).sum() / (t5 ** 4).sum()    # least-squares t^2 through the origin
b_log = np.polyfit(np.log(t5), np.log(d5), 1)
b_exp, A_pow = b_log[0], np.exp(b_log[1])
lin0 = (d5 * t5).sum() / (t5 ** 2).sum()
lin1 = np.polyfit(t5, d5, 1)
laws = {
    "report: A t^2 (A from the 5000 h point)": A_rep * t5 ** 2,
    "least-squares A t^2": A_ls * t5 ** 2,
    f"power law A t^b (b = {b_exp:.2f})": A_pow * t5 ** b_exp,
    "linear through the origin": lin0 * t5,
    f"linear with intercept ({lin1[0]*1000:.2f} g/1000 h)": np.polyval(lin1, t5),
}
print("\nAttrition law comparison (mass loss, g):  data =", np.round(d5, 2))
print(f"{'law':44s} {'RMSE, g':>8s} {'error at 8000 h':>16s}")
for name, pred in laws.items():
    print(f"{name:44s} {np.sqrt(np.mean((pred-d5)**2)):8.2f} {pred[-1]-d5[-1]:+16.2f}")
print(f"-> the data scale as t^{b_exp:.2f}, not t^2; the t^2 law of the report over-predicts the mass loss at 8000 h "
      f"by {laws['report: A t^2 (A from the 5000 h point)'][-1]-d5[-1]:.1f} g "
      f"({(laws['report: A t^2 (A from the 5000 h point)'][-1]-d5[-1])/m0*100:.1f} % of the initial mass).")

# --- sintering
print("\nS(t), m2/g: t = 5000, 6000, 7000, 8000 h ->", np.round(S_of_t(t5, S0, k, n), 3),
      " (report: 5.304, 4.842, 4.483, 4.194)")
print(f"Surface retained after 5000 h: {S_of_t(5000, S0, k, n)/S0:.1%} of the initial value")

# --- 5 % productivity loss
mass_rep = lambda t: 1 - A_rep * t ** 2 / m0
mass_pow = lambda t: 1 - A_pow * t ** b_exp / m0
t_sint = t_loss(0.05, S0, k, n)
t_rep = t_loss(0.05, S0, k, n, mass_rep)
t_pow = t_loss(0.05, S0, k, n, mass_pow)
t_closed = S0 ** (1 - n) * (0.95 ** (1 - n) - 1) / ((n - 1) * k)
print(f"\nTime to a 5 % loss of nominal productivity:")
print(f"  closed form, sintering only      : {t_closed:.4f} h = {t_closed*60:.2f} min")
print(f"  numerical, sintering only        : {t_sint:.4f} h = {t_sint*60:.2f} min")
print(f"  + attrition (report's t^2 law)   : {t_rep:.4f} h = {t_rep*60:.2f} min")
print(f"  + attrition (fitted power law)   : {t_pow:.4f} h = {t_pow*60:.2f} min")
print("  report (0.1 h table, read off)   : 16.2 min")
print("  attrition changes G by < 1e-6 over this time, so sintering alone decides the 5 % criterion.")

print("\nAll ten variants of the task (sintering only, closed form):")
print(f"{'var':>3s} {'S0':>5s} {'n':>4s} {'k':>10s} {'t(5 %), min':>12s} {'S(5000 h)':>10s} {'S(8000 h)':>10s} {'b_attr':>7s}")
allres = []
for v, (S0_, m0_, a, b, c, d, k0_, E_, T_, n_) in VARIANTS.items():
    k_ = k_sint(k0_, E_, T_)
    ts = S0_ ** (1 - n_) * (0.95 ** (1 - n_) - 1) / ((n_ - 1) * k_)
    dm = m0_ - np.array([a, b, c, d])
    bb = np.polyfit(np.log(t5), np.log(dm), 1)[0]
    allres.append((v, ts * 60))
    print(f"{v:3d} {S0_:5.0f} {n_:4.1f} {k_:10.3e} {ts*60:12.2f} {S_of_t(5000,S0_,k_,n_):10.3f} {S_of_t(8000,S0_,k_,n_):10.3f} {bb:7.2f}")

# --- figure 6
fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
tt = np.linspace(0, 8000, 300)
ax[0].plot(t5, d5, "ko", label="data")
ax[0].plot(tt, A_rep * tt ** 2, "C3--", label="report: A t^2")
ax[0].plot(tt, A_pow * tt ** b_exp, "C0", label=f"fit: A t^{b_exp:.2f}")
ax[0].set_xlabel("time, h"); ax[0].set_ylabel("mass loss, g"); ax[0].set_title("Attrition of the catalyst")
ax[0].legend(); ax[0].grid(alpha=.3)
ts_ = np.logspace(-2, np.log10(8000), 400)
ax[1].loglog(ts_, S_of_t(ts_, S0, k, n), "C1", lw=2)
ax[1].loglog(t5, S_of_t(t5, S0, k, n), "ko")
ax[1].set_xlabel("time, h"); ax[1].set_ylabel("specific surface S, m$^2$/g")
ax[1].set_title("Sintering, n = 3 (log-log)"); ax[1].grid(alpha=.3, which="both")
tm = np.linspace(0, 0.6, 300) * 60
G = [S_of_t(x / 60, S0, k, n) / S0 for x in tm]
ax[2].plot(tm, G, "C2", lw=2)
ax[2].axhline(0.95, color="k", ls=":")
ax[2].axvline(t_closed * 60, color="C3", ls="--", label=f"t(5 %) = {t_closed*60:.1f} min")
ax[2].set_xlabel("time, min"); ax[2].set_ylabel("G(t)/G0"); ax[2].set_title("Loss of nominal productivity")
ax[2].legend(); ax[2].grid(alpha=.3)
plt.tight_layout(); plt.savefig("fig6_lab3_sintering_wear.png", dpi=140)

# =============================================================== PART 2
print("\n=== PART 2: coke on gamma-Al2O3, variant 6 ===")
A0, V0 = 216.0, 0.6
X = np.array([0.011, 0.013, 0.070, 0.098, 0.115, 0.175, 0.208, 0.263, 0.295, 0.340])
AKM = np.array([183, 200, 167, 161, 190, 159, 132, 125, 106, 89.8])
VKM = np.array([0.588, 0.577, 0.535, 0.500, 0.470, 0.428, 0.391, 0.329, 0.274, 0.239])
Ag = np.array([1712, 1297, 1694, 1448, 1265, 814, 667, 532, 343, 266], float)  # variant 6

zeta = Ag * X / AKM
psi = AKM / (A0 * (1 - X))
theta = 1 - psi * (1 - zeta)
lam_a = 1 + (psi - 1) / theta
lam_b = Ag * X / (A0 * (1 - X) * theta)
print("check: the two forms of lambda agree to", np.max(np.abs(lam_a - lam_b)))

# density of coke from V_KM = V0 (1-X) - X/rho  ->  V_KM = V0 - X (V0 + 1/rho)
Xf = np.concatenate([[0], X]); Vf = np.concatenate([[V0], VKM])
sl = stats.linregress(Xf, Vf)
rho_free = 1 / (-sl.slope - V0)
slope_origin = ((Vf - V0) * Xf).sum() / (Xf ** 2).sum()
rho_origin = 1 / (-slope_origin - V0)
tc = stats.t.ppf(0.975, len(Xf) - 2)
sl_lo, sl_hi = sl.slope - tc * sl.stderr, sl.slope + tc * sl.stderr
rho_lo, rho_hi = sorted([1 / (-sl_hi - V0), 1 / (-sl_lo - V0)])
print(f"V_KM = {sl.intercept:.4f} + ({sl.slope:.4f}) X,  R^2 = {sl.rvalue**2:.4f}")
print(f"report slope: -1.056 -> rho_g = 1/(1.056 - 0.6) = 2.193 g/cm^3 (the report prints the unit as 'g/cm^2'; conclusion says 2.11)")
print(f"free intercept   : rho_g = {rho_free:.3f} g/cm^3  (95 % interval from the slope: {rho_lo:.2f} - {rho_hi:.2f})")
print(f"intercept = V0   : rho_g = {rho_origin:.3f} g/cm^3")
rho = 1 / (1.056 - V0)             # value used in the report's table, for comparison
t_A = X / rho / (A0 * 1e4 * (1 - X) * theta) * 1e8     # cm -> angstrom
rep = dict(
    theta=[0.23, 0.14, 0.76, 0.90, 0.77, 0.91, 1.04, 1.09, 0.97, 1.00],
    lam=[0.38, 0.56, 0.78, 0.81, 0.99, 0.88, 0.78, 0.80, 0.69, 0.63],
    psi=[0.86, 0.94, 0.83, 0.83, 0.99, 0.89, 0.77, 0.79, 0.70, 0.63],
    t=[1.014227, 1.972499, 2.093647, 2.542885, 3.576198, 4.936552, 5.33425, 6.888083, 9.122092, 10.82673],
    zeta=[0.10, 0.08, 0.71, 0.88, 0.77, 0.90, 1.05, 1.12, 0.95, 1.01])
print(f"\n{'#':>2s} {'X':>6s} {'zeta':>6s} {'theta':>6s} {'lambda':>7s} {'psi':>6s} {'t, A':>7s} | report: theta lambda psi t")
for i in range(10):
    flag = "  <-- zeta > 1 (non-physical)" if zeta[i] > 1 else ""
    print(f"{i+1:2d} {X[i]:6.3f} {zeta[i]:6.2f} {theta[i]:6.2f} {lam_a[i]:7.2f} {psi[i]:6.2f} {t_A[i]:7.3f} |"
          f" {rep['theta'][i]:6.2f} {rep['lam'][i]:6.2f} {rep['psi'][i]:5.2f} {rep['t'][i]:8.3f}{flag}")
print("max |difference| to the report: theta %.3f, lambda %.3f, psi %.3f, t %.4f (the report's t is in angstrom)" % (
    np.max(np.abs(theta - rep['theta'])), np.max(np.abs(lam_a - rep['lam'])),
    np.max(np.abs(psi - rep['psi'])), np.max(np.abs(t_A - rep['t']))))
print("Points with zeta > 1:", [i + 1 for i in range(10) if zeta[i] > 1],
      "-> accessible coke surface larger than the whole measured surface; check the I2-adsorption data.")

# illustrative Monte-Carlo: 10 % relative error on A_g (I2 adsorption) and 3 % on A_KM
rng = np.random.default_rng(1)
N = 20000
print("\nIllustrative uncertainty (assumed errors: 10 % on A_g, 3 % on A_KM; not from the report):")
print(f"{'#':>2s} {'theta 95 % interval':>22s} {'lambda 95 % interval':>24s}")
for i in range(10):
    Agm = Ag[i] * (1 + 0.10 * rng.standard_normal(N))
    Akm = AKM[i] * (1 + 0.03 * rng.standard_normal(N))
    z = Agm * X[i] / Akm
    ps = Akm / (A0 * (1 - X[i]))
    th = 1 - ps * (1 - z)
    lm = 1 + (ps - 1) / th
    print(f"{i+1:2d} {np.percentile(th,2.5):10.2f}-{np.percentile(th,97.5):5.2f}      {np.percentile(lm,2.5):10.2f}-{np.percentile(lm,97.5):5.2f}")

fig, ax = plt.subplots(1, 4, figsize=(18, 4.6))
ax[0].plot(X, zeta, "o-", label="zeta"); ax[0].plot(X, theta, "s-", label="theta")
ax[0].axhline(1, color="k", ls=":"); ax[0].set_xlabel("X, g coke / g composite"); ax[0].legend()
ax[0].set_title("Coverage (values > 1 are non-physical)")
ax[1].plot(X, lam_a, "o-", label="lambda"); ax[1].plot(X, psi, "s-", label="psi")
ax[1].axhline(1, color="k", ls=":"); ax[1].set_xlabel("X"); ax[1].legend(); ax[1].set_title("Shape factor and structure parameter")
xx = np.linspace(0, 0.36, 50)
ax[2].plot(Xf, Vf, "ko"); ax[2].plot(xx, sl.intercept + sl.slope * xx, "C0", label=f"slope {sl.slope:.3f}")
ax[2].plot(xx, V0 + slope_origin * xx, "C1--", label="through V0")
ax[2].set_xlabel("X"); ax[2].set_ylabel("V_KM, cm$^3$/g"); ax[2].legend(); ax[2].set_title(f"coke density {rho_free:.2f} g/cm$^3$")
ax[3].plot(X, t_A, "o-"); ax[3].set_xlabel("X"); ax[3].set_ylabel("film thickness t, angstrom")
ax[3].set_title("Average coke film thickness (1 A = 0.1 nm)")
for a in ax: a.grid(alpha=.3)
plt.tight_layout(); plt.savefig("fig7_lab3_coke.png", dpi=140)
print("\nFigures written: fig6_lab3_sintering_wear.png, fig7_lab3_coke.png")
