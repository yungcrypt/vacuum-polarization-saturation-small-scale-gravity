"""Automated unit test suite for Paper VII (Vacuum Polarization Saturation & Small-Scale Gravity Trilemma)."""

import math
import unittest
import numpy as np

from vacuum_saturation import (
    A0_SI,
    AU_M,
    BANIK_ALPHA_OBS,
    BANIK_ALPHA_SIG_UP,
    G_SI,
    KPC_M,
    LV_CANONICAL_PC,
    M_SUN,
    OPEN_CLUSTERS,
    PC_M,
    Q2_CASSINI_OBS,
    Q2_CASSINI_SIG,
    U_EXT_MW,
    cardano_saturate,
    eval_galileon_1d_stability,
    mu_boltz,
    mu_mcgaugh,
    nu_boltz,
    nu_boltz_vec,
    nu_mcgaugh_vec,
    rho_sat_msun_pc3,
    solve_exact_2d_system,
)


class TestPaper7VacuumSaturation(unittest.TestCase):
    def test_01_cardano_exact_root_positive_and_negative(self):
        """Cardano-hyperbolic solver solves w + c2 * w^3 = S to < 1e-13 for both S > 0 and S < 0."""
        c2 = 1.5e4
        S = np.array([-1e3, -10.0, -0.01, 0.0, 0.01, 10.0, 1e3])
        w = cardano_saturate(S, c2)
        err = np.max(np.abs((w + c2 * (w ** 3)) - S) / np.maximum(np.abs(S), 1.0))
        self.assertLess(err, 1e-13)
        # Strictly odd symmetry: w(-S) = -w(S)
        self.assertAlmostEqual(float(w[0] + w[-1]), 0.0, places=12)

    def test_02_strict_convexity_and_zero_limit(self):
        """Landau-Ginzburg free energy has F'' = 1 + 3 c2 w^2 >= 1 everywhere and exact c2 = 0 limit."""
        S = np.linspace(-50.0, 50.0, 41)
        np.testing.assert_allclose(cardano_saturate(S, 0.0), S, rtol=1e-14)
        c2 = 100.0
        w = cardano_saturate(S, c2)
        fpp = 1.0 + 3.0 * c2 * (w ** 2)
        self.assertTrue(np.all(fpp >= 1.0))

    def test_03_unscreened_cassini_reproduces_desmond24_exclusion(self):
        """At l_V = 0, exact 2D QUMOND reproduces > 17 sigma (McGaugh) and > 14 sigma (Boltzmann) Cassini exclusion."""
        g_mc = A0_SI * U_EXT_MW * mu_mcgaugh(U_EXT_MW)
        g_bo = A0_SI * U_EXT_MW * mu_boltz(U_EXT_MW)
        s_mc = solve_exact_2d_system(M_SUN, g_mc, nu_mcgaugh_vec, 0.0, 4.0 * AU_M, 600e3 * AU_M, n_r=180, n_mu=40)
        s_bo = solve_exact_2d_system(M_SUN, g_bo, nu_boltz_vec, 0.0, 4.0 * AU_M, 600e3 * AU_M, n_r=180, n_mu=40)
        i10 = int(np.argmin(np.abs(s_mc["r"] - 10.0 * AU_M)))
        sig_mc = abs(s_mc["Q2_prof"][i10] - Q2_CASSINI_OBS) / Q2_CASSINI_SIG
        sig_bo = abs(s_bo["Q2_prof"][i10] - Q2_CASSINI_OBS) / Q2_CASSINI_SIG
        self.assertGreater(sig_mc, 17.0)
        self.assertGreater(sig_bo, 14.0)

    def test_04_saturated_cassini_passes_and_is_exact_harmonic(self):
        """At zero-new-scale l_V = l_Q/sqrt(K_2) = 3.47 pc, Cassini Q_2 drops to < 0.5 sigma with exact Q2(10 AU) == Q2(50 AU)."""
        g_bo = A0_SI * U_EXT_MW * mu_boltz(U_EXT_MW)
        sol = solve_exact_2d_system(M_SUN, g_bo, nu_boltz_vec, LV_CANONICAL_PC, 4.0 * AU_M, 600e3 * AU_M, n_r=200, n_mu=44)
        i10 = int(np.argmin(np.abs(sol["r"] - 10.0 * AU_M)))
        i50 = int(np.argmin(np.abs(sol["r"] - 50.0 * AU_M)))
        Q2_10 = float(sol["Q2_prof"][i10])
        Q2_50 = float(sol["Q2_prof"][i50])
        sig = abs(Q2_10 - Q2_CASSINI_OBS) / Q2_CASSINI_SIG
        self.assertLess(sig, 0.5)
        self.assertLess(abs(Q2_10 - Q2_50) / abs(Q2_10), 1e-4)

    def test_05_saturated_gaia_wide_binaries_clear_banik24(self):
        """At l_V = 3.47 pc, exact 2D wide-binary boosts drop below +0.8% (< 1.0 sigma Banik+24) for both Boltzmann & McGaugh."""
        for nu_v, mu_fn in [(nu_boltz_vec, mu_boltz), (nu_mcgaugh_vec, mu_mcgaugh)]:
            g_ext = A0_SI * U_EXT_MW * mu_fn(U_EXT_MW)
            sol = solve_exact_2d_system(1.5 * M_SUN, g_ext, nu_v, LV_CANONICAL_PC, 4.0 * AU_M, 600e3 * AU_M, n_r=200, n_mu=44)
            i15 = int(np.argmin(np.abs(sol["r"] - 15.0e3 * AU_M)))
            g_N = G_SI * (1.5 * M_SUN) / (sol["r"][i15] ** 2)
            boost_pct = (math.sqrt(1.0 + float(sol["g_phi_0"][i15]) / g_N) - 1.0) * 100.0
            banik_sig = (boost_pct / 17.09 - BANIK_ALPHA_OBS) / BANIK_ALPHA_SIG_UP
            self.assertLess(boost_pct, 0.8)
            self.assertLess(banik_sig, 1.0)

    def test_06_all_four_plummer_open_clusters_stay_unscreened(self):
        """All 4 Kroupa+22 Plummer open star clusters retain >= 99.5% MOND L1/L2 dipole asymmetry & gravity at l_V = 3.47 pc."""
        g_ext = A0_SI * U_EXT_MW * mu_boltz(U_EXT_MW)
        for oc in OPEN_CLUSTERS:
            s0 = solve_exact_2d_system(oc["M_msun"] * M_SUN, g_ext, nu_boltz_vec, 0.0, 0.05 * PC_M, 200.0 * PC_M, n_r=150, n_mu=36, b_pl_m=oc["b_pl_pc"] * PC_M)
            s1 = solve_exact_2d_system(oc["M_msun"] * M_SUN, g_ext, nu_boltz_vec, LV_CANONICAL_PC, 0.05 * PC_M, 200.0 * PC_M, n_r=150, n_mu=36, b_pl_m=oc["b_pl_pc"] * PC_M)
            it = int(np.argmin(np.abs(s0["r"] - oc["r_t_pc"] * PC_M)))
            ret_g = float(s1["g_phi_0"][it]) / float(s0["g_phi_0"][it])
            ret_dip = abs(float(s1["phi_1"][it])) / abs(float(s0["phi_1"][it]))
            self.assertGreaterEqual(ret_g, 0.995)
            self.assertGreaterEqual(ret_dip, 0.995)

    def test_07_sparc_spiral_and_clash_core_completely_unscreened(self):
        """At SPARC (10 kpc) and CLASH (50 kpc) scales, vacuum saturation leaves gravity > 99.999% unscreened."""
        c2 = ((LV_CANONICAL_PC * PC_M) / A0_SI) ** 2
        for g_N, r_m in [(0.2 * A0_SI, 10.0 * KPC_M), (2.0 * A0_SI, 50.0 * KPC_M)]:
            S_raw = g_N * (nu_boltz(g_N / A0_SI) - 1.0) / r_m
            S_eff = float(cardano_saturate(np.array([S_raw]), c2)[0])
            self.assertGreater(S_eff / S_raw, 0.99999)

    def test_08_galileon_stability_pure_spatial_vs_aether_coupled(self):
        """Pure spatial Cubic Galileon (beta_t=0) is superluminal (>100 c^2), while Aether-coupled (beta_t=4) is strictly subluminal (<1 c^2)."""
        r_10k_pc = 10.0e3 * AU_M / PC_M
        st0 = eval_galileon_1d_stability(1.5, r_10k_pc, 26.8, beta_t=0.0)
        st4 = eval_galileon_1d_stability(1.5, r_10k_pc, 26.8, beta_t=4.0)
        self.assertTrue(st0["ghost_free"] and st4["ghost_free"])
        self.assertGreater(st0["cr2"], 100.0)
        self.assertLess(st4["cr2"], 1.0)
        self.assertLess(st4["cth2"], 1.0)

    def test_09_gaia_dr4_wide_binary_profile_stays_below_one_percent(self):
        """Across s in [5, 30] kAU at l_V = 3.47 pc, wide-binary velocity boost stays strictly below +1.0%."""
        g_ext = A0_SI * U_EXT_MW * mu_boltz(U_EXT_MW)
        sol = solve_exact_2d_system(1.5 * M_SUN, g_ext, nu_boltz_vec, LV_CANONICAL_PC, 4.0 * AU_M, 600e3 * AU_M, n_r=200, n_mu=44)
        for s_kAU in (5.0, 10.0, 15.0, 20.0, 30.0):
            idx = int(np.argmin(np.abs(sol["r"] - s_kAU * 1e3 * AU_M)))
            g_N = G_SI * (1.5 * M_SUN) / (sol["r"][idx] ** 2)
            boost = (math.sqrt(1.0 + float(sol["g_phi_0"][idx]) / g_N) - 1.0) * 100.0
            self.assertLess(boost, 1.0)

    def test_10_canonical_rho_sat_scale(self):
        """Zero-new-scale l_V = l_Q/sqrt(K_2) = 3.47 pc fixes rho_sat ~ 19.74 M_sun/pc^3."""
        rho_s = rho_sat_msun_pc3(LV_CANONICAL_PC)
        self.assertGreater(rho_s, 19.0)
        self.assertLess(rho_s, 20.5)


if __name__ == "__main__":
    unittest.main()
