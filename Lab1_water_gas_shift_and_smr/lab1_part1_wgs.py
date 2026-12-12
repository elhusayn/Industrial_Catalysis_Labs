"""
Lab 1, Part 1 -- Kinetic modelling of the water-gas shift (WGS) reaction
Industrial Catalysis in Oil Refining, TPU (Python re-implementation)

Reaction (as written in the lab):  CO2 + H2 <=> CO + H2O   (reverse water-gas shift, RWGS)
Batch isothermal, isobaric reactor; equimolar reaction (no change in moles).

Rate law (from the lab report, Graaf-type Langmuir-Hinshelwood form):
    r_f = kB*K_CO2*(p_CO2*p_H2 - p_CO*p_H2O/Kp) /
          ((1 + K_CO2*p_CO2) * (1 + sqrt(K_H2*p_H2) + K_H2O*p_H2O))
    r_f > 0  ->  net RWGS (CO2 + H2 -> CO + H2O),  r_f < 0  ->  net WGS.

Parameters are copied from the printed report; they could not be checked
against the original paper (Son et al., 2019 / Graaf et al., 1988).
Pressures in MPa, rate in mol/(kg_cat s).
"""
import warnings; warnings.filterwarnings("ignore")
import numpy as np
from scipy.integrate import solve_ivp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = 8.314  # J/(mol K)

# ---------------- constants ----------------
def constants(T):
    kB   = 1.16e11 * np.exp(-126573.0 / (R * T))   # mol/(kg s MPa)
    Kco2 = 1.02e-6 * np.exp(67439.0 / (R * T))      # 1/MPa
    Kh2  = 2.71e2  * np.exp(-6291.0 / (R * T))      # 1/MPa (printed sign kept)
    Kh2o = 3.8e-10 * np.exp(80876.0 / (R * T))      # 1/MPa
    # Equilibrium constant of CO2 + H2 = CO + H2O.
    # The report prints 10^(-2090/T - 2.018), which gives ~5e-7 at 220 C (unphysical).
    # The physically consistent reading is 10^(2.018 - 2090/T) (~6e-3 at 220 C),
    # close to the Moe correlation K_RWGS = exp(4.33 - 4577.8/T) (~7e-3).
    Kp   = 10.0 ** (2.018 - 2090.0 / T)
    return kB, Kco2, Kh2, Kh2o, Kp


def forward_rate(n, T, P, consts=None):
    """Net RWGS rate, mol/(kg s). n = [CO2, H2, CO, H2O] in mol."""
    kB, Kco2, Kh2, Kh2o, Kp = consts or constants(T)
    y = n / n.sum()
    p = y * P
    pco2, ph2, pco, ph2o = p
    num = kB * Kco2 * (pco2 * ph2 - pco * ph2o / Kp)
    den = (1 + Kco2 * pco2) * (1 + np.sqrt(max(Kh2 * ph2, 0.0)) + Kh2o * ph2o)
    return num / den


NU = np.array([-1.0, -1.0, 1.0, 1.0])  # CO2, H2, CO, H2O


def rhs(t, n, T, P, m, sign=+1.0):
    # sign=-1 reproduces the sign convention that appears in the original report
    return sign * NU * forward_rate(n, T, P) * m


def initial_moles(y0, T, P, V):
    ntot = P * 1e6 * V / (R * T)
    return np.array([y0["CO2"], y0["H2"], y0["CO"], y0["H2O"]]) * ntot


def equilibrium_extent(n0, T):
    """Extent xi (mol) such that nCO*nH2O/(nCO2*nH2) = Kp (equimolar reaction)."""
    Kp = constants(T)[4]
    a, b, c, d = n0  # CO2, H2, CO, H2O
    # (c+x)(d+x) = Kp (a-x)(b-x)  ->  (1-Kp)x^2 + (c+d+Kp(a+b))x + (cd - Kp ab) = 0
    A = 1 - Kp
    B = c + d + Kp * (a + b)
    C = c * d - Kp * a * b
    roots = np.roots([A, B, C])
    roots = roots[np.isreal(roots)].real
    lo = -min(c, d)
    hi = min(a, b)
    ok = [x for x in roots if lo <= x <= hi]
    return ok[0]


def simulate(y0, T_C=220.0, P=4.5, m=0.0075, V=1e-5, tmax=None, sign=+1.0, method="LSODA"):
    T = T_C + 273.15
    n0 = initial_moles(y0, T, P, V)
    if tmax is None:
        tmax = 2000.0
    sol = solve_ivp(rhs, (0, tmax), n0, args=(T, P, m, sign), method=method,
                    rtol=1e-9, atol=1e-14, dense_output=True)
    return sol, n0, T


def time_to_fraction(sol, n0, T, frac=0.95):
    xi_eq = equilibrium_extent(n0, T)
    ts = np.logspace(-4, np.log10(sol.t[-1]), 4000)
    xi = (sol.sol(ts)[2] - n0[2])  # extent from CO
    target = frac * xi_eq
    if xi_eq >= 0:
        idx = np.where(xi >= target)[0]
    else:
        idx = np.where(xi <= target)[0]
    return (ts[idx[0]] if len(idx) else np.nan), xi_eq


def euler(y0, dt, tend, T_C=220.0, P=4.5, m=0.0075, V=1e-5, sign=+1.0):
    T = T_C + 273.15
    n = initial_moles(y0, T, P, V)
    ts = [0.0]
    ns = [n.copy()]
    t = 0.0
    while t < tend - 1e-15:
        n = n + dt * rhs(t, n, T, P, m, sign)
        t += dt
        ts.append(t)
        ns.append(n.copy())
        if not np.all(np.isfinite(n)) or np.abs(n).max() > 1e3:
            break
    return np.array(ts), np.array(ns)


Y0 = dict(CO2=0.09, H2=0.58, CO=0.06, H2O=0.27)

if __name__ == "__main__":
    T_C, P, m, V = 220.0, 4.5, 0.0075, 1e-5
    T = T_C + 273.15
    n0 = initial_moles(Y0, T, P, V)
    kB, Kco2, Kh2, Kh2o, Kp = constants(T)
    Q0 = (n0[2] * n0[3]) / (n0[0] * n0[1])
    print(f"T = {T:.2f} K, Kp(RWGS) = {Kp:.4g}, initial reaction quotient Q0 = {Q0:.3f}")
    print("Q0 > Kp  -> thermodynamics favours WGS (CO is consumed, CO2 and H2 are formed).")
    print(f"n_total = {n0.sum():.5f} mol, initial rate = {forward_rate(n0, T, P):.4g} mol/(kg s)")

    # ---------- 1) reference solution (stiff solver) ----------
    sol, n0, T = simulate(Y0, T_C, P, m, V, tmax=3000.0)
    t95, xi_eq = time_to_fraction(sol, n0, T, 0.95)
    t99, _ = time_to_fraction(sol, n0, T, 0.99)
    neq = n0 + NU * xi_eq
    yeq = neq / neq.sum()
    print(f"\nEquilibrium extent = {xi_eq:.4e} mol")
    print(f"t(95% of equilibrium) = {t95:.2f} s ; t(99%) = {t99:.2f} s")
    print("Equilibrium mole fractions  CO2, H2, CO, H2O:", np.round(yeq, 4))
    nend = sol.y[:, -1]
    print("ODE end state (t=3000 s):            ", np.round(nend / nend.sum(), 4))
    X_co2 = (n0[0] - neq[0]) / n0[0]
    print(f"CO2 conversion at equilibrium = {X_co2:.3f}  (negative => CO2 is formed)")

    # ---------- 2) the sign convention printed in the report ----------
    solw, _, _ = simulate(Y0, T_C, P, m, V, tmax=300.0, sign=-1.0)
    yw = solw.y / solw.y.sum(axis=0)
    neg = np.where(solw.y[0] <= 0)[0]
    t_neg = solw.t[neg[0]] if len(neg) else np.nan
    print(f"\nWith the report's sign convention CO2 reaches zero at t = {t_neg:.2f} s "
          f"(moves AWAY from equilibrium).")

    # ---------- 3) explicit Euler vs reference ----------
    # stiffness: linearise numerically around the initial point
    eps = 1e-10
    f0 = rhs(0, n0, T, P, m)
    J = np.zeros((4, 4))
    for j in range(4):
        dn = n0.copy(); dn[j] += eps
        J[:, j] = (rhs(0, dn, T, P, m) - f0) / eps
    lam = np.linalg.eigvals(J)
    lam_max = np.max(np.abs(lam))
    print(f"\nLargest |eigenvalue| of Jacobian = {lam_max:.3g} 1/s -> Euler stability limit dt < {2/lam_max:.3g} s")

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
    tt = np.logspace(-3, np.log10(3000), 600)
    ys = solw.sol(np.logspace(-3, np.log10(300), 600))
    ax[0].semilogx(tt, (sol.sol(tt) / n0.sum()).T, lw=2)
    ax[0].set_title("Corrected model (LSODA)")
    ax[0].set_xlabel("time, s"); ax[0].set_ylabel("mole fraction")
    ax[0].legend(["CO2", "H2", "CO", "H2O"]); ax[0].grid(alpha=.3)

    tw = np.logspace(-3, np.log10(300), 600)
    ax[1].semilogx(tw, (solw.sol(tw) / n0.sum()).T, lw=2)
    ax[1].axhline(0, color="k", lw=.8)
    ax[1].set_title("Report's sign convention (runs away; CO2 < 0)")
    ax[1].set_xlabel("time, s"); ax[1].set_ylabel("mole fraction")
    ax[1].set_ylim(-0.5, 1.0); ax[1].grid(alpha=.3)

    tend = 3 * t95
    for dt, st in [(2.0, "--"), (0.5, "-."), (0.05, ":")]:
        te, ne = euler(Y0, dt, tend, T_C, P, m, V)
        ax[2].plot(te, ne[:, 0] / n0.sum(), st, label=f"Euler dt={dt} s")
    tl = np.linspace(0, tend, 400)
    ax[2].plot(tl, sol.sol(tl)[0] / n0.sum(), "k-", lw=1.5, label="LSODA reference")
    ax[2].set_title("CO2 mole fraction: Euler vs reference")
    ax[2].set_xlabel("time, s"); ax[2].legend(); ax[2].grid(alpha=.3)
    plt.tight_layout()
    plt.savefig("fig1_part1_trajectories.png", dpi=140)

    # Euler error table
    print("\nEuler accuracy at t = %.1f s (CO2 mole fraction):" % tend)
    yref = sol.sol(tend)[0] / n0.sum()
    for dt in [5.0, 2.0, 1.0, 0.5, 0.1, 0.01]:
        te, ne = euler(Y0, dt, tend, T_C, P, m, V)
        print(f"  dt = {dt:5.2f} s -> y_CO2 = {ne[-1,0]/n0.sum():.5f} (ref {yref:.5f}), "
              f"error = {abs(ne[-1,0]/n0.sum()-yref):.2e}")

    # ---------- 4) parametric study ----------
    def study(label, values, builder):
        out = []
        for v in values:
            y0, Tc, Pp, mm = builder(v)
            s, n0_, T_ = simulate(y0, Tc, Pp, mm, V, tmax=20000.0)
            t95_, xi_ = time_to_fraction(s, n0_, T_, 0.95)
            ne_ = n0_ + NU * xi_
            out.append((v, t95_, (n0_[0] - ne_[0]) / n0_[0], *(ne_ / ne_.sum())))
        return np.array(out)

    base = dict(Y0)

    def b_ratio(r):  # keep CO + CO2 = 0.15, others fixed, vary CO/CO2
        co2 = 0.15 / (1 + r); co = 0.15 - co2
        y = dict(base); y["CO2"] = co2; y["CO"] = co
        return y, T_C, P, m

    R1 = study("CO/CO2", [0.1, 0.25, 0.5, 0.667, 1.0, 2.0, 3.0], b_ratio)
    R2 = study("P", [2.5, 3.5, 4.5, 5.5, 6.5], lambda p: (base, T_C, p, m))
    R3 = study("T", [200, 220, 250, 300, 350, 400], lambda tc: (base, tc, P, m))
    R4 = study("m", [0.005, 0.0075, 0.01], lambda mm: (base, T_C, P, mm))

    def show(name, A, unit):
        print(f"\n{name}")
        print(f"  {unit:>10} | t95, s | X_CO2,eq | y_CO2  y_H2   y_CO   y_H2O")
        for row in A:
            print(f"  {row[0]:10.4g} | {row[1]:7.2f} | {row[2]:8.3f} | " + " ".join(f"{x:.4f}" for x in row[3:]))

    show("CO/CO2 ratio at the inlet (CO+CO2 = 0.15)", R1, "CO/CO2")
    show("Pressure, MPa", R2, "P, MPa")
    show("Temperature, C", R3, "T, C")
    show("Catalyst mass, kg", R4, "m_cat, kg")

    fig, ax = plt.subplots(2, 2, figsize=(11, 8))
    for a, A, xl in zip(ax.ravel(), [R1, R2, R3, R4],
                        ["inlet CO/CO2", "P, MPa", "T, °C", "catalyst mass, kg"]):
        a2 = a.twinx()
        a.plot(A[:, 0], A[:, 2], "o-", color="C0")
        a2.semilogy(A[:, 0], A[:, 1], "s--", color="C3")
        a.set_xlabel(xl); a.set_ylabel("equilibrium CO2 conversion", color="C0")
        a2.set_ylabel("time to 95% of equilibrium, s", color="C3")
        a.grid(alpha=.3)
    plt.suptitle("Parametric study (equilibrium composition vs. kinetics)")
    plt.tight_layout(); plt.savefig("fig2_part1_parametric.png", dpi=140)
    np.savez("part1_results.npz", R1=R1, R2=R2, R3=R3, R4=R4)
