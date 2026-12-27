# Conservative Helmholtz–QUMOND Screening and the Small-Scale Gravity Trilemma (Paper VII)

**Author:** Peyton Randolph Barrett (`p@eftc.us`) — *Independent Theoretical Physics Research*

Standalone reproduction repository and Physical Review D manuscript for **Paper VII**:
*Resolving the Small-Scale Gravity Trilemma with Exact Momentum Conservation: First-Derivative Helmholtz–QUMOND Screening Across Cassini Quadrupoles, Gaia Wide Binaries, and Open-Cluster Tidal Tails*.

## Summary of Results
1. **Four Non-Viable Screening Mechanisms Diagnosed:**
   - **Pure-$\mathcal{F}(X)$ Pareto No-Go (`0/16` pass):** No monotonic interpolating function simultaneously clears Solar-neighborhood wide binaries ($<+2\%$) and 83 SPARC spirals ($<0.125\;\mathrm{dex}$), while unscreened QUMOND is excluded at $14.1\text{--}17.5\sigma$ by Cassini $Q_2$.
   - **2D Galileon Pathology:** Cubic and Quartic Galileons lose Monge–Ampère ellipticity inside QUMOND's negative phantom-DM saddle lobes ($S(r,\theta) < 0$), and pure spatial Cubic Galileons exhibit $c_r^2 > 10^3 c^2$ superluminality (cured in 1D by Aether coupling $\beta_t = 4$, $c_r^2 \le 0.93 c^2$).
   - **Pointwise Saturation Momentum Violation (`4.79%` Fatal Self-Force):** Applying $S_{\rm eff} = \mathcal{C}(S_{\rm QUMOND})$ breaks exact variational form, generating a grid-independent $|\vec{F}_{\rm net}|/F_{\rm int} = 4.79\times 10^{-2}$ ($a_{\rm self} = 7.89\times 10^{-3}\,a_0$) net self-force on an unequal-mass binary ($1.0 + 0.5\,M_\odot$, $10\;\mathrm{kAU}$) inside the Milky Way external field ($g_{\rm ext} = 1.78\,a_0$).
   - **Fourth-Derivative Curvature Actions $\mathcal{Q}(Y_N + \mathcal{T}_N^2)$:** Restore momentum conservation, but their inward tidal divergence $(\nabla\cdot M)_r = -2\ell_V^2\frac{GM}{r^3}\frac{d\hat{\nu}_{\rm eff}}{dr} < 0$ produces $+33\text{--}800\%$ wide-binary spikes and $5\text{--}32\times$ open-cluster blowups.
2. **Exact First-Derivative Conservative Helmholtz–QUMOND Action $\mathcal{L}_{\rm UV}[\Phi, \Phi_N, \tilde{\Phi}_N, \sigma]$:**
   - Purely first-order in derivatives, globally elliptic, Ostrogradsky-ghost-free, $c_{\rm GW} = c$, strictly subluminal, and **identically momentum-conserving** by Noether's theorem ($\vec{F}_{\rm net} \equiv \vec{0}$ for all $M_1 \ne M_2$; verified numerically at `3.59 × 10^-9`, **$1.3\times 10^7\times$ below pointwise saturation**).
   - At zero-new-scale $\lambda_D = \ell_Q = 0.45\;\mathrm{pc}$ (wide passing windows $[0.05, 3.0]\;\mathrm{pc}$ Boltzmann / $[0.08, 0.45]\;\mathrm{pc}$ McGaugh):
     - **Cassini $Q_2$ (Desmond+24):** $+0.001\times 10^{-27}\;\mathrm{s}^{-2}$ (`0.89σ`, exact $r^2$ harmonicity)
     - **Saturn-Orbit $\rho_{\rm ph}(0)$ (Pitjev+13):** $2.87\times 10^{-24}\;\mathrm{g\,cm^{-3}}$ (`3800×` below `1.1 × 10^-20 g cm^-3`)
     - **Gaia DR3/DR4 Wide Binaries (Banik+24):** `+0.00%` (Boltzmann) / `+0.01%` (McGaugh) at `10–15 kAU` (`0.33σ`, monotonically spike-free across `2–100 kAU`)
     - **Four Plummer Open Clusters (Kroupa+22):** `99.7%` L1/L2 asymmetry, `99.7–99.9%` tidal gravity, `92.3–97.5%` core gravity
     - **83 SPARC Spirals & Lyman-$\alpha$:** `0.1215` / `0.1160 dex` (`< 10^-6` shift), `2.5 × 10^-10` Lyman-$\alpha$ shift.

## Reproduction
```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
PYTHONPATH=src python3 scripts/generate_paper7_figures.py
```
