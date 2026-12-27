# First-Derivative Conservative Helmholtz–QUMOND Screening (Paper VII)

**Author:** Peyton Randolph Barrett (`p@eftc.us`) — *Independent Theoretical Physics Research*

Standalone reproduction repository and Physical Review D manuscript for **Paper VII**:
*First-Derivative Conservative Helmholtz–QUMOND Screening: Momentum Conservation and Small-Scale Gravity Constraints Across Cassini Quadrupoles, Wide Binaries, and Open Star Clusters*.

## Summary of Results
1. **Four Non-Viable Screening Approaches Audited:**
   - **Pure-$\mathcal{F}(X)$ Parametric Tension (`0/16` tested curves):** None of 16 monotonic interpolating functions across three standard families simultaneously clear $<+2\%$ wide-binary boosts and $<0.125\;\mathrm{dex}$ SPARC scatter, while unscreened QUMOND is excluded at $14.1\text{--}17.5\sigma$ by Cassini $Q_2$ (Park et al. 2026).
   - **2D Galileon Pathology:** Cubic and Quartic Galileons lose Monge–Ampère ellipticity inside QUMOND's negative phantom-DM saddle lobes ($S(r,\theta) < 0$), and pure spatial Cubic Galileons suffer $c_r^2 > 10^3 c^2$ superluminality in 1D.
   - **Pointwise Saturation Momentum Violation (Fatal Self-Force):** Pointwise saturation $S_{\rm eff} = \mathcal{C}(S_{\rm QUMOND})$ breaks exact variational form, generating a grid-independent Milky Way self-force of `4.77%` of $F_N$ at `10 kAU` and `16.4%` of $F_N$ (**`20×` the active phantom force $F_{\rm ph}$**) at `93 kAU`.
   - **Fourth-Derivative Curvature Actions $\mathcal{Q}(Y_N + \mathcal{T}_N^2)$:** Restore momentum conservation, but their inward tidal divergence $(\nabla\cdot M)_r = -2\ell_V^2\frac{GM}{r^3}\frac{d\hat{\nu}_{\rm eff}}{dr} < 0$ produces `+33–800%` wide-binary spikes and `5–32×` open-cluster blowups.
2. **First-Derivative Strictly Conservative Quasistatic Helmholtz–QUMOND Action $\mathcal{L}_{\rm UV}[\Phi, \Phi_N, \tilde{\Phi}_N, \sigma]$:**
   - Parameterized by **one phenomenological spatial coherence length $\lambda_D$** (building on finite-range generalized-QUMOND proposals, Milgrom 2023): purely first-order in spatial derivatives, globally elliptic, and **identically momentum-conserving** by Noether's theorem ($\vec{F}_{\rm net} \equiv \vec{0}$ for all $M_1 \ne M_2$).
   - Verified via $O(h^2)$ grid convergence directly in the **active-MOND regimes** $s = \lambda_D$ (`93 kAU`, $|\vec{F}_{\rm net}|/|\vec{F}_{\rm ph}| = 1.85\times 10^{-5}$) and $s = 2\lambda_D$ (`186 kAU`, `4.64e-5`).
   - Across wide empirical windows ($\lambda_D \in [0.05, 3.0]\;\mathrm{pc}$ Boltzmann / $[0.08, 0.45]\;\mathrm{pc}$ McGaugh; fiducial $\lambda_D = 0.45\;\mathrm{pc}$):
     - **Cassini $Q_2$ (Park et al. 2026):** $+0.001\times 10^{-27}\;\mathrm{s}^{-2}$ (`0.89σ`, exact $r^2$ harmonicity)
     - **Saturn-Orbit $\rho_{\rm ph}(0)$ (Pitjev & Pitjeva 2013):** $2.9\times 10^{-24}\;\mathrm{g\,cm^{-3}}$ (`3800×` below `1.1 × 10^-20 g cm^-3`)
     - **Wide Binaries (Banik et al. 2024):** `+0.00%` (Boltzmann) / `+0.01%` (McGaugh) at `10–15 kAU` (`0.33σ`, monotonically spike-free across `2–100 kAU`)
     - **Four Plummer Open Clusters (Kroupa et al. 2022):** `99.7%` L1/L2 asymmetry, `99.7–99.9%` tidal gravity, `92.3–97.5%` core gravity
     - **83 SPARC Spirals:** `0.1215` / `0.1160 dex` (`< 10^-6` shift).
   - *Explicit scope boundary:* $\mathcal{L}_{\rm UV}$ is a non-relativistic quasistatic 3D action; constructing a full time-dependent covariant relativistic completion remains an open problem.

## Reproduction
```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
PYTHONPATH=src python3 scripts/generate_paper7_figures.py
```
