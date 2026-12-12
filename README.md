# **Course: Industrial Catalysis in Oil Refining, Tomsk Polytechnic University (MSc Chemical Technology).**

# Lab 1 – Kinetic modelling of heterogeneous reactions.


Original work: Excel + Wolfram Mathematica, explicit Euler method. This repository re-implements it in Python
(NumPy / SciPy / Matplotlib) with a stiff ODE solver, and checks the model against thermodynamics.

## Files

|File|Content|
|-|-|
|lab1\_part1\_wgs.py|Batch reactor, water-gas shift (CO2 + H2 <=> CO + H2O): reference solution, Euler comparison, parametric study|
|lab1\_part2\_smr.py|Xu–Froment steam methane reforming: initial rates r1, r2, r3 vs steam pressure|
|fig1\_part1\_trajectories.png, fig2\_part1\_parametric.png, fig3\_part2\_rates.png|Results|

Run: python lab1\_part1\_wgs.py and python lab1\_part2\_smr.py (needs numpy, scipy, matplotlib).

## Part 1 – main results (220 °C, 4.5 MPa, 0.0075 kg catalyst, V = 10 mL)

* Equilibrium constant K(RWGS) = 6.0e-3. Initial reaction quotient Q0 = 0.31 >> K, so the system must move
toward **CO2 + H2** (CO is consumed).
* Equilibrium mole fractions (CO2, H2, CO, H2O): **0.147, 0.637, 0.0027, 0.213**.
The ODE end state matches the analytic equilibrium (validation).
* Time to 95 % / 99 % of equilibrium: **11 s / 18 s**.
* Pressure does **not** change the equilibrium composition (equimolar reaction); it only changes the rate.
Higher temperature favours CO (endothermic RWGS) and shortens the time sharply (27 s at 200 °C -> 0.2 s at 400 °C).
More catalyst only shortens the time (16.6 s at 5 g -> 8.3 s at 10 g).

## What differed from the original report

|Item|Original report|This rebuild|
|-|-|-|
|Direction of the reaction|CO rises, CO2 falls|CO falls, CO2 rises (thermodynamically required)|
|Mole fractions|become negative (CO2 = -0.05, -0.10)|stay positive|
|Time to equilibrium|1.5e-5 s|about 11 s (95 %)|
|Pressure effect|composition said to change|equilibrium unchanged; rate only|

**Cause of the instability:** the printed rate has a leading minus sign, and the balance equations then use
dn(CO)/dt = +r\*m`, which sends the system *away* from equilibrium (positive feedback). With the report's signs,
CO2 reaches zero after \~1.2 s in the corrected-units model. The 15-microsecond time scale cannot be reproduced
with the printed constants; I could not identify the unit mix-up that caused it.

## Part 2 – main results (pCO = 0.1, pCO2 = 0.1, pH2 = 0.3, pCH4 = 0.2 bar)

* The denominator is 1.126 + 4.21·p(H2O) at 900 K, so rates r1, r2 and the net CH4 rate **peak at low steam pressure**
(r1 at 0.29 bar, net CH4 at 0.39 bar at 900 K) and then fall: **non-monotonic behaviour** (Elnashaie et al.).
* **r3 keeps increasing** with steam over 0–4 bar, so the report's statement that steam slows all three rates
is true only above the maxima and not for r3.
* r2 is negative at low steam (reverse WGS) because the CO2·H2 term dominates.

## Caveats

* All constants were copied from the printed report and not checked against the original papers
(Graaf et al. 1988; Son et al. 2019; Xu \& Froment 1989). Part 2 pre-exponentials are \~2.25x the Xu–Froment values.
* Equilibrium constant: the printed exponent (-2090/T - 2.018) gives K = 5.5e-7 at 220 °C, which is unphysical.
I used 10^(2.018 - 2090/T) = 6.0e-3, close to the Moe correlation (7.1e-3).
* The report's figures and Mathematica file were not available to me; only its text and equations.

\---

# Lab 2 – Regression of kinetic parameters: n-pentane isomerisation (Carr, 1960)

File: lab2\_regression.py (figures fig4\_lab2\_fit\_quality.png, fig5\_lab2\_response\_curves.png).
Model: r = k·K2·(p2 − p3/K) / (1 + K1·p1 + K2·p2 + K3·p3)², K = 1.632, 24 runs, 420 °C.

## What was done

1. **Reproduced the Excel regression exactly** (linearised form y = √((p2 − p3/K)/r)): a0…a3, R² = 0.662, adj. R² = 0.611.
2. **Propagated the uncertainty** of the OLS coefficients into k, K1, K2, K3 (Monte Carlo, 200 000 draws).
3. **Fitted the model directly to r** by non-linear least squares (bounds ≥ 0, five start points), with confidence
intervals, a pairs bootstrap (1 500 resamples), a replicate-based lack-of-fit check and model comparison (F-test, AIC).
4. **Checked the report's part-3 tables** against the report's own constants.

## Main results

||Report (OLS, linearised)|NLS on r|
|-|-|-|
|k·K2|2.20|**2.47** (95 % CI 1.60–3.33)|
|K1 (1/atm)|0.0327|0.0330 (0.022–0.044)|
|K2 (1/atm)|0.0050 (p = 0.73)|0.0186 (0.0073–0.0298)|
|K3 (1/atm)|0.0870|0.0718 (0.045–0.099)|
|k|440.7|133 (poorly determined)|
|R² on the rate r|0.963 (RMSE 0.61)|**0.986 (RMSE 0.38)**|

* **The coefficient a2 is not significant (p = 0.73).** Because k = 1/(a0·a2), k and K2 are unreliable:
in 36 % of Monte-Carlo draws k is ≤ 0 (non-physical); the positive draws span 90–3 550 (median 224, report 441).
The product k·K2 = 1/a0² is well determined (about 2.2).
* **Fitting on the linearised scale is not optimal:** it weights runs differently from the data's error structure.
Direct NLS lowers the sum of squared errors on r from 9.0 to 3.5 and makes K2 clearly different from zero by the
asymptotic CI (the bootstrap lower bound still touches zero, so K2 remains uncertain).
* **Model checks:** runs 15–18 (centre points) have sd = 0.31 g/(g h); the NLS RMSE (0.38) is of the same size, and the
lack-of-fit test gives p = 0.32 (indicative only, the centre points are not exact replicates). Removing K2 raises the
SSE from 3.5 to 7.4 (F = 22, AIC −38 vs −22), so the adsorption term of n-pentane is needed.
* **Qualitative conclusions of the report are confirmed:** the rate falls with H2 and with isopentane and rises with
n-pentane (fig. 5), with NLS 95 % bands.

## Problem found in the report's tables (part 3)

Using the report's own constants (k = 440.73, K1 = 0.0327, K2 = 0.0050, K3 = 0.0870):

* Run 1 of the "effect of hydrogen" table is correct (3.499 vs 3.509 recomputed).
* Runs 2–24 are about 0.58 times the correct values (e.g. 1.178 vs 2.213 at p1 = 27.55 atm), and r drops from 3.499 at
p1 = 14.00 to 2.219 at p1 = 14.27, which is physically impossible.
* Runs 2–24 are reproduced almost exactly with K1 = 0.0626 (about twice the fitted 0.0327), pointing to a
**spreadsheet reference error** (for example a fixed-cell reference that was not locked, or a copied formula). Check the original file.

## Caveats

* Carr's data and the equilibrium constant K = 1.632 are taken from the report. Equation (10) of the task (the "different
form" of the Hougen–Watson model) was an image that I could not read, so I used the model the report itself solved.
* Run 15 (r = 2.65) is lower than the other three centre runs (3.05–3.30); I kept it in all fits.

\---

# Lab 3 – Catalyst deactivation: sintering, attrition and coking (variant 6)

File: lab3\_deactivation.py (figures fig6\_lab3\_sintering\_wear.png, fig7\_lab3\_coke.png). Data are the values supplied in the task.

## Part 1 – sintering (−dS/dt = k·Sⁿ, n = 3) and attrition

* The nominal productivity G = m·k\_sp·S·η, with k\_sp and η constant, so G(t)/G0 = \[m(t)/m0]·\[S(t)/S0].
* **Time to a 5 % loss of productivity: 15.84 min** (closed form S⁻²= S0⁻² + 2kt, confirmed numerically).
The report reads 16.2 min from a 0.1 h table; the difference is the table resolution.
* Attrition does not influence this result (its effect is below 1e-6 over 16 min); **sintering alone decides** the 5 % criterion.
* Surface area after 5000 h is 5.3 m²/g, i.e. 2.2 % of the initial 240 m²/g (matches the report).
* **The attrition law of the report (A·t², with A set from the 5000 h point only) does not fit the data**:
fitted exponent b = 1.21; the t² law over-predicts the mass loss at 8000 h by 30 g (1.5 % of the charge). A power law with b = 1.21
(RMSE 0.24 g) or a straight line (RMSE 0.10 g) describes the four points. This does not change the 5 % answer but matters for service-life forecasts.
* The report writes R = 8.413 in the formula for k; its number (3.55226e-6) is consistent with the correct R = 8.314 (8.413 would give 3.63e-6).
* All ten variants (sintering only): t(5 %) ranges from 5.8 min (variant 8) to about 6 550 min (variant 3); see the printed table.

## Part 2 – coke on γ-Al₂O₃ (A0 = 216 m²/g, V0 = 0.6 cm³/g)

* θ, λ, Ψ and film thickness reproduce the report's tables within rounding (max difference 0.005).
* The film thickness t of the report is in **ångströms** (1.0 → 10.8 Å, i.e. 0.1–1.1 nm), but the unit is not stated.
* Coke density from V\_KM = V0 − X(V0 + 1/ρ): slope −1.056 (R² = 0.995) → **ρ = 2.19 g/cm³** (95 % interval about 1.96–2.50).
The report's conclusion quotes 2.11 g/cm³, which disagrees with its own calculation, and the unit is printed as g/cm².
* **Points 7, 8 and 10 have ζ > 1** (1.05, 1.12, 1.01), hence θ ≥ 1.04, 1.09, 1.00: the accessible coke surface exceeds the whole measured surface,
which is impossible. With an assumed 10 % error in A\_g, the intervals for θ at these points extend beyond 1.2, so the data (I₂ adsorption) are suspect or noisy there.
* Interpretation (mine): λ rises from 0.38 to ≈ 1 at θ ≈ 0.8 (coke spreading as a film), then falls to 0.63 as X grows while Ψ falls to 0.63 and the pore volume drops by 60 %,
consistent with pore filling and blocking. The report's conclusion ("coke settles in concave areas, which increases λ") contradicts the definition given in the task (λ < 1 for pore filling).

\---

# Lab 4 – Water-gas shift kinetics from simulated laboratory-reactor data

Files: lab4\_regression.py, lab4\_data.csv (the 70 experiments, copied from the report's tables), fig8\_lab4\_identifiability.png.
The "experiments" come from an Excel simulator, not from a real catalyst: 5 g of catalyst, 575 °C, 60 bar, 50–200 Ncm³/min.
Model: Graaf-type rate law for CO2 + H2 <=> CO + H2O, linearised into a six-coefficient regression without intercept.

## What reproduces

* The regression of the printed worksheet reproduces the report: a1 = 35.4 (significant), a2…a6 not significant (p = 0.14–0.91).
Differences of a few percent come from the 3-decimal rounding of the printed table.
* R² = 0.9999 is the *uncentred* R² that Excel reports when the constant is forced to zero; the centred R² is 0.983.

## What the analysis shows

1. **The reactor runs at equilibrium.** The outlet gas is within 0.3 % of equilibrium (Q/K = 0.997–1.0005) in all 70 runs. The driving force
pCO2·pH2 − pCO·pH2O/K is only 0.05–0.2 % of the product pCO2·pH2 (about 361 bar²).
The kinetic information sits in a tiny difference of two nearly equal numbers.
2. **The observed rates hardly depend on the kinetic constants.** In a simulation of the experiment, changing the catalyst activity constant
A = kB·K\_CO2 by a factor of 10 or 100 changes the rates by 0.05 %; even a 100-fold *decrease* only lowers them by 5 %.
With 5 g of catalyst the rate is fixed by thermodynamics, and the relative standard error of A would exceed 20 000 % (2 % noise on r).
3. **The regression is severely ill-conditioned.** Variance inflation factors are 2 000–20 000 and the condition number of the scaled matrix is 560.
The six coefficients violate the constraints of the four-parameter model (a1·a6 should equal a2·a5: −0.73 vs 0.04).
Rounding the worksheet to 3 decimals alone moves kB from 32.0 to 29.6.
4. **kB, K\_CO2 and K\_CO are not determined.** In Monte-Carlo draws of the OLS coefficients, a5 ≤ 0 in 45 % of draws (kB undefined);
the 95 % interval of K\_CO2 is −0.014 to 0.019. The report's conclusion that the constants are "reliable and physically meaningful" is not supported.
5. **The report's model under-predicts every rate** (mean −4.2 %, worst −10.4 %), because a least-squares fit of y = D/r on the absolute scale
weights runs unevenly.
6. **Errors in the write-up:** c = a2/a1 is 0.0355 (the report prints 0.0035469), and the formula K\_H2O/(K\_H2^0.5·kB) = a2/a1 contains a spurious kB.
The rate column is labelled mol/(s·g) but is mol/(s·kg) (5 g gives 6.1e-6 mol/s from 2.2e-5 mol/s of CO2 in run 1).

## Better design (simulated, assumptions below)

Using Graaf's K values as illustrative "true" constants and the same inlet gases, with a fraction of the catalyst:

|catalyst|approach to equilibrium|relative SE of A|
|-|-|-|
|5 g (report)|0.999|> 20 000 %|
|0.5 g|0.990|2 300 %|
|50 mg|0.91|180 %|
|5 mg|0.48|8.5 %|
|0.5 mg|0.11|3.7 %|
|Even then K\_CO and K\_CO2 are poorly known (54–180 % SE at 0.5–5 mg) and the water term c cannot be determined, because at 575 °C the adsorption terms change the rate|||
|by only about 8 % and 0.04 %. Identifying them needs a much lower temperature as well, and Graaf's own constants were measured in a lower-temperature window|||
|(about 200–250 °C, from memory, to be verified), so the simulator extrapolates them far beyond their range.|||

## Caveats

* The "true" constants are my illustration: Graaf's K\_CO, K\_CO2 and K\_H2O/K\_H2^0.5 (7.99e-7·e^(58100/RT), 1.02e-7·e^(67400/RT), 4.13e-11·e^(104500/RT) in 1/bar) and a scale factor A fitted to the data.
The simulator's actual hidden values are unknown and cannot be recovered from these data (that is point 2).
* The "2 % noise" is an assumption, not a property of the report's data.
* I used the printed worksheet (3 decimals) and rebuilt the driving force from y × r.

