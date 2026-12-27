# Vacuum Polarization Saturation and the Small-Scale Gravity Trilemma (Paper VII)

**Author:** Peyton Randolph Barrett (`p@eftc.us`) — *Independent Theoretical Physics Research*

Standalone reproduction repository and Physical Review D manuscript for **Paper VII**:
*Resolving the Small-Scale Gravity Trilemma: Vacuum Polarization Saturation Across Cassini Quadrupoles, Gaia Wide Binaries, and Open-Cluster Tidal Tails*.

## Summary of Results
1. **Pure-$\mathcal{F}(X)$ Pareto No-Go (`0/16` pass):** Sweeping 16 monotonic interpolating functions across three families proves that no pure $\mathcal{F}(X)$ law can simultaneously clear Solar-neighborhood wide binaries ($<+2\%$) and 83 SPARC spirals ($<0.125\;\mathrm{dex}$), while unscreened QUMOND is excluded at $14.1\text{--}17.6\sigma$ by Cassini Saturn quadrupole tracking ($Q_2 = (+1.6 \pm 1.8)\times 10^{-27}\;\mathrm{s}^{-2}$).
2. **2D Galileon Pathology Diagnosed:** Exact 2D axisymmetric coupled-multipole Newton–Raphson solves reveal that Cubic and Quartic Galileon operators lose Monge–Ampère ellipticity inside QUMOND's negative phantom-dark-matter saddle lobes ($S(r,\theta) < 0$), while pure spatial Cubic Galileons also suffer $c_r^2 > 10^3 c^2$ superluminality (cured in 1D by Aether coupling $\beta_t = 4$, $c_r^2 \le 0.93 c^2$).
3. **Exact 16-Digit Landau–Ginzburg Vacuum Polarization Saturation:** Introducing a strictly convex, quartic $\mathcal{O}(\rho_{\rm eff}^4)$, Ostrogradsky-ghost-free polarization-density saturation law $S_{\rm eff} + (\ell_V/a_0)^2 S_{\rm eff}^3 = S_{\rm QUMOND}(r,\theta)$ ($\rho_{\rm sat} = a_0/(4\pi G \ell_V) = 19.74\,M_\odot\,\mathrm{pc}^{-3}$ at the zero-new-scale $\ell_V = \ell_Q/\sqrt{\mathcal{K}_2} = 3.47\;\mathrm{pc}$) resolves all four small-scale gates simultaneously:
   - **Cassini $Q_2$:** $+2.27\times 10^{-27}\;\mathrm{s}^{-2}$ (`0.37σ`, exact $r^2$ harmonic `10 AU = 50 AU`)
   - **Gaia DR3/DR4 Wide Binaries:** `+0.34%` (10 kAU) / `+0.24%` (15 kAU) (`0.54σ` vs. Banik+24)
   - **Four Open Star Clusters (Hyades, Praesepe, Coma Berenices, NGC 752):** `100.0%` L1/L2 dipole asymmetry & `99.8–100.0%` MOND gravity retained
   - **83 SPARC Spirals & Galaxy Clusters:** `0.1215` / `0.1160 dex` (`0.0000` shift), `100.000%` unscreened, identically `0` linear CMB/Lyman-$\alpha$ shift.

## Reproduction
```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
PYTHONPATH=src python3 scripts/generate_paper7_figures.py
```
