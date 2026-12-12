"""
Lab 1, Part 2 -- Xu & Froment (1989) intrinsic kinetics of steam methane reforming
    (1) CH4 + H2O  = CO  + 3 H2
    (2) CO  + H2O  = CO2 + H2
    (3) CH4 + 2H2O = CO2 + 4 H2

Initial-rate method: all partial pressures are fixed except steam, which is varied.
Parameters are those printed in the lab report (pre-exponential factors there are
~2.25x those in the original paper -- kept as given). Units: p in bar,
rates in kmol/(kg_cat h).
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = 8.314  # J/(mol K)


def params(T):
    k1 = 9.489e15 * np.exp(-240100 / (R * T))   # kmol bar^0.5/(kg h)
    k2 = 4.391e6 * np.exp(-67130 / (R * T))     # kmol/(kg h bar)
    k3 = 2.291e15 * np.exp(-243900 / (R * T))   # kmol bar^0.5/(kg h)
    Kco = 8.23e-5 * np.exp(70650 / (R * T))     # 1/bar
    Kch4 = 6.65e-4 * np.exp(38280 / (R * T))
    Kh2o = 1.77e5 * np.exp(-88680 / (R * T))
    Kh2 = 6.12e-9 * np.exp(82900 / (R * T))
    # equilibrium constants (Xu & Froment 1989)
    K1 = np.exp(-26830 / T + 30.114)            # bar^2
    K2 = np.exp(4400 / T - 4.036)
    K3 = K1 * K2                                # bar^2
    return k1, k2, k3, Kco, Kch4, Kh2o, Kh2, K1, K2, K3


def rates(T, pch4, ph2o, pco, pco2, ph2):
    k1, k2, k3, Kco, Kch4, Kh2o, Kh2, K1, K2, K3 = params(T)
    den = 1 + Kco * pco + Kh2 * ph2 + Kch4 * pch4 + Kh2o * ph2o / ph2
    r1 = k1 / ph2 ** 2.5 * (pch4 * ph2o - ph2 ** 3 * pco / K1) / den ** 2
    r2 = k2 / ph2 * (pco * ph2o - ph2 * pco2 / K2) / den ** 2
    r3 = k3 / ph2 ** 3.5 * (pch4 * ph2o ** 2 - ph2 ** 4 * pco2 / K3) / den ** 2
    return r1, r2, r3


if __name__ == "__main__":
    # fixed partial pressures (bar), as in the figure captions of the report
    pco, pco2, ph2, pch4 = 0.1, 0.1, 0.3, 0.2
    pst = np.linspace(0.02, 4.0, 400)
    temps = [900, 950, 1000, 1073]

    fig, ax = plt.subplots(2, 3, figsize=(15, 8))
    summary = []
    for i, T in enumerate(temps):
        r1, r2, r3 = rates(T, pch4, pst, pco, pco2, ph2)
        rch4 = r1 + r3
        for a, r, name in zip(ax[0], [r1, r2, r3], ["r1", "r2", "r3"]):
            a.plot(pst, r, label=f"{T} K")
            a.set_title(f"{name} vs steam partial pressure")
            a.set_xlabel("p(H2O), bar"); a.set_ylabel("kmol/(kg cat h)")
        ax[1][0].plot(pst, rch4, label=f"{T} K")
        imax = np.argmax(rch4)
        summary.append((T, pst[imax], rch4[imax], rch4[-1], np.argmax(r1), np.argmax(r3)))
    ax[1][0].set_title("net CH4 consumption r1 + r3")
    ax[1][0].set_xlabel("p(H2O), bar"); ax[1][0].set_ylabel("kmol/(kg cat h)")
    for a in list(ax[0]) + [ax[1][0]]:
        a.grid(alpha=.3); a.legend()

    # sensitivity to the sign / non-monotonic analysis at 900 K
    T = 900
    r1, r2, r3 = rates(T, pch4, pst, pco, pco2, ph2)
    ax[1][1].plot(pst, r1, label="r1"); ax[1][1].plot(pst, r2, label="r2"); ax[1][1].plot(pst, r3, label="r3")
    ax[1][1].axhline(0, color="k", lw=.8); ax[1][1].set_title("All three rates at 900 K")
    ax[1][1].set_xlabel("p(H2O), bar"); ax[1][1].legend(); ax[1][1].grid(alpha=.3)

    # analytic location of the maximum (low-steam limit): d/dp [p/(a+b p)^2] = 0 -> p = a/b
    k1, k2, k3, Kco, Kch4, Kh2o, Kh2, K1, K2, K3 = params(T)
    a = 1 + Kco * pco + Kh2 * ph2 + Kch4 * pch4
    b = Kh2o / ph2
    ax[1][2].axis("off")
    txt = (f"At 900 K: DEN = {a:.3f} + {b:.2f}*p(H2O)\n"
           f"Rate ~ p/DEN^2 has a maximum at p = a/b = {a/b:.3f} bar\n"
           f"(above it the adsorption of steam blocks sites\n and the rate FALLS: non-monotonic behaviour)")
    ax[1][2].text(0.0, 0.5, txt, fontsize=12, va="center")
    plt.tight_layout(); plt.savefig("fig3_part2_rates.png", dpi=140)

    print("T, K | p(H2O) at max net CH4 rate, bar | max rate | rate at 4 bar")
    for T, pm, rm, rend, i1, i3 in summary:
        print(f"{T:5d} | {pm:6.3f} | {rm:9.3f} | {rend:9.3f}")
    # where do r1, r2, r3 peak at 900 K?
    for name, r in zip(["r1", "r2", "r3"], [r1, r2, r3]):
        print(f"900 K: {name} peaks at p(H2O) = {pst[np.argmax(r)]:.3f} bar, value {r.max():.4g}; "
              f"at 4 bar: {r[-1]:.4g}")
    print(f"analytic maximum p = a/b = {a/b:.3f} bar")
