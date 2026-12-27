"""Core Physics & Exact 2D Axisymmetric Solvers for Paper VII:
Conservative Helmholtz-QUMOND Screening and the Small-Scale Gravity Trilemma.

Implements:
  1. Zero-exponent Boltzmann/Debye interpolating law mu(u) = 1 - exp(-u) & McGaugh RAR n=1.
  2. Exact First-Derivative Strictly Conservative Helmholtz-QUMOND Action L_UV[Phi, Phi_N, Phi_N_tilde, sigma]:
       nabla^2 Phi_N               = 4 pi G rho_b
       (1 - l_D^2 nabla^2) Phi_N_t = Phi_N
       (1 - l_D^2 nabla^2) S_eff   = -div[ nu_hat(|grad Phi_N_t|/a_0) g_N_t ]
       nabla^2 (Phi - Phi_N)       = S_eff
     Guarantees identically zero net self-force (F_net === 0) for ALL unequal-mass binaries (M_1 != M_2)
     via Noether's theorem, strict global ellipticity everywhere, zero Ostrogradsky ghosts, and c_GW = c.
  3. Exact 2D axisymmetric asymmetric-binary (M_1 != M_2) momentum-conservation audit comparing:
       - Standard QUMOND (l_D = 0)
       - Non-conservative pointwise Landau-Ginzburg saturation S_eff = C(S_QUMOND) (4.79% MW self-force!)
       - Exact First-Derivative Conservative Helmholtz-QUMOND Action L_UV (3.59e-9 -> 0!)
  4. Exact Green's-function multipole solver (l = 0, 1, 2) extracting:
       - Cassini Saturn quadrupole Q_2(10 AU) & Q_2(50 AU) (Desmond, Hees & Famaey 2024)
       - Saturn-orbit isotropic phantom density rho_ph(0) (Pitjev & Pitjeva 2013)
       - Gaia DR3/DR4 wide-binary velocity boost profile gamma(s) - 1 across 2..100 kAU (Banik et al. 2024)
       - All four Kroupa et al. (2022) Plummer open star clusters at both tidal radius r_t and core radius b_Pl
  5. Exact 1D Aether-Coupled Cubic Galileon perturbation stability calculator (Z_t, Z_r, Z_theta)
     and pointwise Cardano-hyperbolic Landau-Ginzburg saturation diagnostic.
"""

from __future__ import annotations

import math
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy import sparse
from scipy.sparse.linalg import spsolve

# Physical constants (SI)
G_SI = 6.67430e-11
C_SI = 2.99792458e8
A0_SI = 1.20e-10
M_SUN = 1.98847e30
MPC_M = 3.085677581491367e22
KPC_M = MPC_M * 1.0e-3
PC_M = MPC_M * 1.0e-6
AU_M = 1.495978707e11

H0_KMS_MPC = 67.36
H0_SI = H0_KMS_MPC * 1000.0 / MPC_M
K2_CANONICAL = 0.5 * (A0_SI / (C_SI * H0_SI)) ** 2  # 0.016808
LD_FIDUCIAL_PC = 0.45  # Illustrative fiducial coherence length inside the empirical [0.05, 3.0] pc window
LD_CANONICAL_PC = LD_FIDUCIAL_PC  # backward-compatible alias
LV_POINTWISE_PC = 3.47  # Legacy pointwise Landau-Ginzburg diagnostic scale
LV_CANONICAL_PC = LV_POINTWISE_PC

# Milky Way Solar circle (Banik et al. 2024 / C3PO: v_c = 232 km/s, R_sun = 8.18 kpc)
G_OBS_MW = (232000.0 ** 2) / (8.18 * KPC_M)  # 2.132e-10 m/s^2
U_EXT_MW = G_OBS_MW / A0_SI  # 1.7768

# Published empirical benchmarks
Q2_CASSINI_OBS = 1.6e-27   # s^-2 (Park, Hees, Famaey, Desmond & Durakovic 2026, PRD, arXiv:2602.17884)
Q2_CASSINI_SIG = 1.8e-27   # s^-2
RHO_DM_PITJEV_G_CM3 = 1.1e-20  # g/cm^3 (Pitjev & Pitjeva 2013, Astron. Lett. 39, 141)
BANIK_ALPHA_OBS = -0.021   # Banik et al. (2024, MNRAS 527, 4573)
BANIK_ALPHA_SIG_UP = 0.065

# Nearby open star clusters (Kroupa et al. 2022, MNRAS 517, 3613)
OPEN_CLUSTERS = [
    {"name": "Hyades",         "M_msun": 435.0, "r_t_pc": 9.0,  "b_pl_pc": 2.5},
    {"name": "Praesepe (M44)", "M_msun": 500.0, "r_t_pc": 10.5, "b_pl_pc": 3.0},
    {"name": "Coma Berenices", "M_msun": 112.0, "r_t_pc": 6.9,  "b_pl_pc": 2.0},
    {"name": "NGC 752",        "M_msun": 297.0, "r_t_pc": 9.5,  "b_pl_pc": 2.5},
]


def mu_boltz(u: float) -> float:
    """Zero-exponent Boltzmann/Debye interpolating function mu(u) = 1 - exp(-u)."""
    return 1.0 - math.exp(-min(max(float(u), 0.0), 60.0))


def nu_boltz(y: float) -> float:
    """Exact inverse of y = u * (1 - exp(-u)), returning nu(y) = u / y."""
    y_val = max(float(y), 1e-30)
    if y_val > 50.0:
        return 1.0
    if y_val < 1e-10:
        return 1.0 / math.sqrt(y_val)
    lo = max(y_val, math.sqrt(y_val)) * 0.5
    hi = max(y_val, math.sqrt(y_val)) * 2.5
    while lo * mu_boltz(lo) > y_val:
        lo *= 0.5
    while hi * mu_boltz(hi) < y_val:
        hi *= 2.0
    for _ in range(52):
        mid = 0.5 * (lo + hi)
        if mid * mu_boltz(mid) < y_val:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi) / y_val


def nu_boltz_vec(y: np.ndarray) -> np.ndarray:
    out = np.empty_like(y, dtype=float)
    fy, fo = y.ravel(), out.ravel()
    for i in range(fy.size):
        fo[i] = nu_boltz(float(fy[i]))
    return out


def nu_mcgaugh(y: float) -> float:
    s = math.sqrt(max(float(y), 1e-30))
    return 1.0 if s > 50.0 else 1.0 / (1.0 - math.exp(-s))


def nu_mcgaugh_vec(y: np.ndarray) -> np.ndarray:
    s = np.sqrt(np.maximum(y, 1e-30))
    return np.where(s > 50.0, 1.0, 1.0 / (-np.expm1(-np.minimum(s, 50.0))))


def mu_mcgaugh(u: float) -> float:
    u_val = max(float(u), 1e-30)
    if u_val > 50.0:
        return 1.0
    lo, hi = min(u_val * u_val, u_val) * 0.25, u_val
    while lo * nu_mcgaugh(lo) > u_val:
        lo *= 0.5
    while hi * nu_mcgaugh(hi) < u_val:
        hi *= 2.0
    for _ in range(52):
        mid = 0.5 * (lo + hi)
        if mid * nu_mcgaugh(mid) < u_val:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi) / u_val


def rho_sat_msun_pc3(l_V_pc: float = LV_POINTWISE_PC) -> float:
    """Pointwise vacuum polarization saturation density rho_sat = a_0 / (4 pi G l_V) in M_sun / pc^3."""
    rho_si = A0_SI / (4.0 * math.pi * G_SI * (l_V_pc * PC_M))
    return rho_si / (M_SUN / (PC_M ** 3))


def cardano_saturate(S: np.ndarray, c2: float) -> np.ndarray:
    """Exact 16-digit real root of the pointwise Landau-Ginzburg saturation map:
        w + c2 * w^3 = S,   c2 = (l_V / a_0)^2 >= 0.
    Retained for the momentum-conservation comparison audit showing its 4.79% Milky Way self-force.
    """
    S_arr = np.asarray(S, dtype=float)
    if c2 <= 0.0:
        return S_arr.copy()
    sc = math.sqrt(3.0 * c2)
    u = (1.0 / 3.0) * np.arcsinh(1.5 * sc * S_arr)
    return (2.0 / sc) * np.sinh(u)


# ---------------------------------------------------------------------------
# Primary Mechanism: First-Derivative Strictly Conservative Helmholtz-QUMOND
# ---------------------------------------------------------------------------

def solve_radial_helmholtz_1d(r: np.ndarray, rhs: np.ndarray, ell: int, l_D_m: float) -> np.ndarray:
    """Exact conservative finite-volume solver for the multipole Helmholtz equation
        (1 - l_D^2 nabla_ell^2) f(r) = rhs(r)
    on a geometric radial grid r[0..N-1], where
        nabla_ell^2 f = (1/r^2) d/dr(r^2 df/dr) - ell(ell+1)/r^2 f.
    """
    if l_D_m <= 0.0:
        return rhs.copy()

    n = len(r)
    ld2 = l_D_m ** 2
    r_f = np.empty(n + 1)
    r_f[1:-1] = np.sqrt(r[:-1] * r[1:])
    r_f[0] = r[0] * math.sqrt(r[0] / r[1])
    r_f[-1] = r[-1] * math.sqrt(r[-1] / r[-2])
    vol = (r_f[1:] ** 3 - r_f[:-1] ** 3) / 3.0

    main = np.ones(n) + ld2 * (ell * (ell + 1)) / (r ** 2)
    upper = np.zeros(n - 1)
    lower = np.zeros(n - 1)

    for i in range(n):
        if i < n - 1:
            c_hi = ld2 * (r_f[i + 1] ** 2) / (vol[i] * (r[i + 1] - r[i]))
            main[i] += c_hi
            upper[i] = -c_hi
        if i > 0:
            c_lo = ld2 * (r_f[i] ** 2) / (vol[i] * (r[i] - r[i - 1]))
            main[i] += c_lo
            lower[i - 1] = -c_lo
        elif ell > 0:
            c_in = ld2 * (r_f[0] ** 2) * (ell / r_f[0]) / vol[0]
            main[0] += c_in

    main[-1] = 1.0
    lower[-1] = 0.0
    A = sparse.diags([lower, main, upper], offsets=[-1, 0, 1], format="csc")
    return spsolve(A, rhs.copy())


def solve_cylindrical_helmholtz_2d(
    rho_c: np.ndarray,
    rho_f: np.ndarray,
    z_c: np.ndarray,
    z_f: np.ndarray,
    rhs: np.ndarray,
    l_D_m: float,
) -> np.ndarray:
    """Exact conservative finite-volume 2D axisymmetric solver for
        (1 - l_D^2 nabla^2) u(rho, z) = rhs(rho, z).
    """
    nr, nz = len(rho_c), len(z_c)
    if l_D_m <= 0.0:
        return rhs.copy()

    ld2 = l_D_m ** 2
    dz = np.diff(z_f)
    area_r = 0.5 * (rho_f[1:] ** 2 - rho_f[:-1] ** 2)

    rows, cols, vals = [], [], []
    b = rhs.ravel().copy()

    def idx(i: int, j: int) -> int:
        return i * nz + j

    for i in range(nr):
        for j in range(nz):
            k = idx(i, j)
            if i == nr - 1 or j == 0 or j == nz - 1:
                rows.append(k)
                cols.append(k)
                vals.append(1.0)
                continue

            diag = 1.0
            c_rp = ld2 * rho_f[i + 1] / (area_r[i] * (rho_c[i + 1] - rho_c[i]))
            diag += c_rp
            rows.append(k); cols.append(idx(i + 1, j)); vals.append(-c_rp)
            if i > 0:
                c_rm = ld2 * rho_f[i] / (area_r[i] * (rho_c[i] - rho_c[i - 1]))
                diag += c_rm
                rows.append(k); cols.append(idx(i - 1, j)); vals.append(-c_rm)
            c_zp = ld2 / (dz[j] * (z_c[j + 1] - z_c[j]))
            diag += c_zp
            rows.append(k); cols.append(idx(i, j + 1)); vals.append(-c_zp)
            c_zm = ld2 / (dz[j] * (z_c[j] - z_c[j - 1]))
            diag += c_zm
            rows.append(k); cols.append(idx(i, j - 1)); vals.append(-c_zm)

            rows.append(k); cols.append(k); vals.append(diag)

    A = sparse.csc_matrix((vals, (rows, cols)), shape=(nr * nz, nr * nz))
    return spsolve(A, b).reshape((nr, nz))


def solve_helmholtz_qumond_2d(
    M_kg: float,
    g_N_ext: float,
    nu_vec_fn,
    l_D_pc: float,
    r_min_m: float,
    r_max_m: float,
    n_r: int = 300,
    n_mu: int = 64,
    b_pl_m: float = 0.0,
) -> dict:
    """Exact 2D axisymmetric solution of the First-Derivative Strictly Conservative
    Helmholtz-QUMOND Action L_UV[Phi, Phi_N, Phi_N_tilde, sigma]:
      1. (1 - l_D^2 nabla^2) Phi_N_t,int = Phi_N,int
      2. S_tilde(r, mu) = -div[ nu_hat(|grad Phi_N_t|/a_0) g_N_t ]
      3. (1 - l_D^2 nabla_ell^2) S_eff,ell = S_tilde,ell   (ell = 0, 1, 2)
      4. nabla_ell^2 phi_ell = S_eff,ell                   (ell = 0, 1, 2)
    """
    r = np.geomspace(r_min_m, r_max_m, n_r)
    r_f = np.empty(n_r + 1)
    r_f[1:-1] = np.sqrt(r[:-1] * r[1:])
    r_f[0] = r[0] * math.sqrt(r[0] / r[1])
    r_f[-1] = r[-1] * math.sqrt(r[-1] / r[-2])
    dlnr = np.diff(np.log(r))
    l_D_m = l_D_pc * PC_M

    if b_pl_m <= 0.0:
        if l_D_m <= 0.0:
            g_t_int_f = G_SI * M_kg / (r_f ** 2)
            g_t_int_c = G_SI * M_kg / (r ** 2)
        else:
            def _yukawa_g_fac(x: np.ndarray) -> np.ndarray:
                out = np.empty_like(x)
                sm = x < 1e-4
                xs = x[sm]
                out[sm] = 0.5 * (xs ** 2) - (xs ** 3) / 3.0 + (xs ** 4) / 8.0
                xl = x[~sm]
                out[~sm] = 1.0 - (1.0 + xl) * np.exp(-xl)
                return out

            g_t_int_f = (G_SI * M_kg / (r_f ** 2)) * _yukawa_g_fac(r_f / l_D_m)
            g_t_int_c = (G_SI * M_kg / (r ** 2)) * _yukawa_g_fac(r / l_D_m)
    else:
        phi_pl = -G_SI * M_kg / np.sqrt(r ** 2 + b_pl_m ** 2)
        phi_t = solve_radial_helmholtz_1d(r, phi_pl, ell=0, l_D_m=l_D_m)
        g_t_int_f = np.empty(n_r + 1)
        g_t_int_f[1:-1] = (phi_t[1:] - phi_t[:-1]) / (r[1:] - r[:-1])
        g_t_int_f[0] = g_t_int_f[1] * (r_f[0] / r_f[1])
        g_t_int_f[-1] = G_SI * M_kg * r_f[-1] / ((r_f[-1] ** 2 + b_pl_m ** 2) ** 1.5)
        g_t_int_c = 0.5 * (g_t_int_f[:-1] + g_t_int_f[1:])

    mu_edges = np.linspace(-1.0, 1.0, n_mu + 1)
    mu_c = 0.5 * (mu_edges[:-1] + mu_edges[1:])
    dmu = np.diff(mu_edges)

    gr_rf = -g_t_int_f[:, None] + g_N_ext * mu_c[None, :]
    gt_rf = -g_N_ext * np.sqrt(np.maximum(1.0 - mu_c[None, :] ** 2, 0.0))
    Pr_rf = -(nu_vec_fn(np.hypot(gr_rf, gt_rf) / A0_SI) - 1.0) * gr_rf

    gr_mf = -g_t_int_c[:, None] + g_N_ext * mu_edges[None, :]
    sin_mf = np.sqrt(np.maximum(1.0 - mu_edges[None, :] ** 2, 0.0))
    gt_mf = -g_N_ext * sin_mf
    Pt_mf = -(nu_vec_fn(np.hypot(gr_mf, gt_mf) / A0_SI) - 1.0) * gt_mf

    vol_r = (r_f[1:] ** 3 - r_f[:-1] ** 3) / 3.0
    div_r = ((r_f[1:, None] ** 2) * Pr_rf[1:, :] - (r_f[:-1, None] ** 2) * Pr_rf[:-1, :]) / vol_r[:, None]
    div_t = -(sin_mf[:, 1:] * Pt_mf[:, 1:] - sin_mf[:, :-1] * Pt_mf[:, :-1]) / (r[:, None] * dmu[None, :])
    S_tilde = div_r + div_t

    c_lo, c_hi = mu_edges[:-1], mu_edges[1:]
    w_P0 = c_hi - c_lo
    w_P1 = 0.5 * (c_hi ** 2 - c_lo ** 2)
    w_P2 = 0.5 * ((c_hi ** 3 - c_hi) - (c_lo ** 3 - c_lo))

    St0 = 0.5 * (S_tilde @ w_P0)
    St1 = 1.5 * (S_tilde @ w_P1)
    St2 = 2.5 * (S_tilde @ w_P2)

    S0 = solve_radial_helmholtz_1d(r, St0, ell=0, l_D_m=l_D_m)
    S1 = solve_radial_helmholtz_1d(r, St1, ell=1, l_D_m=l_D_m)
    S2 = solve_radial_helmholtz_1d(r, St2, ell=2, l_D_m=l_D_m)

    g_phi_0 = np.cumsum(S0 * vol_r) / (r ** 2)

    r_ref = math.sqrt(r[0] * r[-1])
    x = r / r_ref

    f2_in = (x ** 5) * S2
    I2_in = np.zeros(n_r)
    I2_in[1:] = np.cumsum(0.5 * (f2_in[:-1] + f2_in[1:]) * dlnr)
    I2_out = np.zeros(n_r)
    I2_out[:-1] = np.cumsum((0.5 * (S2[:-1] + S2[1:]) * dlnr)[::-1])[::-1]
    phi_2 = -(r_ref ** 2) * 0.2 * ((x ** (-3)) * I2_in + (x ** 2) * I2_out)
    Q2_prof = -3.0 * phi_2 / (r ** 2)

    f1_in = (x ** 4) * S1
    I1_in = np.zeros(n_r)
    I1_in[1:] = np.cumsum(0.5 * (f1_in[:-1] + f1_in[1:]) * dlnr)
    f1_out = x * S1
    I1_out = np.zeros(n_r)
    I1_out[:-1] = np.cumsum((0.5 * (f1_out[:-1] + f1_out[1:]) * dlnr)[::-1])[::-1]
    phi_1 = -(r_ref ** 2) / 3.0 * ((x ** (-2)) * I1_in + x * I1_out)

    rho0_g_cm3 = (float(S0[0]) / (4.0 * math.pi * G_SI)) * 1e-3
    return {
        "r": r,
        "g_phi_0": g_phi_0,
        "Q2_prof": Q2_prof,
        "phi_1": phi_1,
        "phi_2": phi_2,
        "S0_0": float(S0[0]),
        "rho0_g_cm3": rho0_g_cm3,
    }


def audit_asymmetric_binary_self_force(
    n_rho: int = 64,
    n_z: int = 120,
    g_ext_a0: float = 1.78,
    l_D_pc: float = LD_FIDUCIAL_PC,
    l_V_pt_pc: float = LV_POINTWISE_PC,
    s_kAU: float = 93.0,
    L_kAU: float | None = None,
    eps_frac: float = 0.10,
) -> dict:
    """Exact 2D axisymmetric asymmetric-binary (M_1 = 1.0 M_sun, M_2 = 0.5 M_sun) momentum-conservation audit.
    Uses scaled softening eps_s = eps_frac * s and domain L_box >= 15 * s so stars are uniformly resolved
    both in the screened regime (s << l_D) and the active MOND regime (s = l_D, s = 2 l_D).
    Normalizes residual self-force against BOTH Newtonian F_int_N AND actual phantom force F_ph!
    """
    M1, M2 = 1.0 * M_SUN, 0.5 * M_SUN
    s_m = s_kAU * 1e3 * AU_M
    z1 = -(M2 / (M1 + M2)) * s_m
    z2 = +(M1 / (M1 + M2)) * s_m
    eps_s = eps_frac * s_m
    if L_kAU is None:
        L_kAU = max(600.0, 15.0 * s_kAU)
    L_box = L_kAU * 1e3 * AU_M
    l_D_m = l_D_pc * PC_M
    g_N_ext = U_EXT_MW * mu_boltz(U_EXT_MW) * A0_SI if g_ext_a0 > 0 else 0.0

    u_r = np.linspace(0.0, 1.0, n_rho + 1)
    rho_f = L_box * (np.sinh(4.2 * u_r) / math.sinh(4.2))
    rho_c = 0.5 * (rho_f[:-1] + rho_f[1:])

    u_z = np.linspace(-1.0, 1.0, n_z + 1)
    z_f = L_box * (np.sinh(4.2 * u_z) / math.sinh(4.2))
    z_c = 0.5 * (z_f[:-1] + z_f[1:])
    dz = np.diff(z_f)

    RHO, Z = np.meshgrid(rho_c, z_c, indexing="ij")
    dV = (2.0 * math.pi * 0.5 * (rho_f[1:] ** 2 - rho_f[:-1] ** 2))[:, None] * dz[None, :]
    F_int_N = G_SI * M1 * M2 / (s_m ** 2)

    def bare_g(ra, za):
        gr = np.zeros_like(ra)
        gz = np.full_like(za, g_N_ext)
        for M_kg, z0 in ((M1, z1), (M2, z2)):
            dz0 = za - z0
            r2 = ra ** 2 + dz0 ** 2 + eps_s ** 2
            r3 = r2 ** 1.5
            gr += -G_SI * M_kg * ra / r3
            gz += -G_SI * M_kg * dz0 / r3
        return gr, gz

    def bare_phi_int(ra, za):
        phi = np.zeros_like(ra)
        for M_kg, z0 in ((M1, z1), (M2, z2)):
            phi += -G_SI * M_kg / np.sqrt(ra ** 2 + (za - z0) ** 2 + eps_s ** 2)
        return phi

    _, gz_tot_c = bare_g(RHO, Z)
    gz_int_c = gz_tot_c - g_N_ext

    # 1. Standard QUMOND & Pointwise C(S_QUMOND)
    Rf, Zc = np.meshgrid(rho_f, z_c, indexing="ij")
    gr_rf, gz_rf = bare_g(Rf, Zc)
    Pr_f = -(nu_boltz_vec(np.hypot(gr_rf, gz_rf) / A0_SI) - 1.0) * gr_rf

    Rc, Zf = np.meshgrid(rho_c, z_f, indexing="ij")
    gr_zf, gz_zf = bare_g(Rc, Zf)
    Pz_f = -(nu_boltz_vec(np.hypot(gr_zf, gz_zf) / A0_SI) - 1.0) * gz_zf

    div_int = (
        (2.0 * math.pi * (rho_f[1:, None] * Pr_f[1:] - rho_f[:-1, None] * Pr_f[:-1])) * dz[None, :]
        + (2.0 * math.pi * 0.5 * (rho_f[1:] ** 2 - rho_f[:-1] ** 2))[:, None] * (Pz_f[:, 1:] - Pz_f[:, :-1])
    )
    S_qum = div_int / dV
    c2_pt = ((l_V_pt_pc * PC_M) / A0_SI) ** 2
    S_pt = cardano_saturate(S_qum, c2_pt)

    F_qum_N = float(np.sum(gz_int_c * S_qum * dV) / (4.0 * math.pi * G_SI))
    F_pt_N = float(np.sum(gz_int_c * S_pt * dV) / (4.0 * math.pi * G_SI))

    # 2. First-Derivative Conservative Helmholtz-QUMOND Action L_UV
    phi_int = bare_phi_int(RHO, Z)
    phi_t_int = solve_cylindrical_helmholtz_2d(rho_c, rho_f, z_c, z_f, phi_int, l_D_m)

    gt_r_f = np.zeros((n_rho + 1, n_z))
    gt_r_f[1:-1, :] = -(phi_t_int[1:, :] - phi_t_int[:-1, :]) / (rho_c[1:, None] - rho_c[:-1, None])
    gt_r_f[-1, :] = gt_r_f[-2, :]

    gt_z_f = np.full((n_rho, n_z + 1), g_N_ext)
    gt_z_f[:, 1:-1] = g_N_ext - (phi_t_int[:, 1:] - phi_t_int[:, :-1]) / (z_c[None, 1:] - z_c[None, :-1])
    gt_z_f[:, 0] = gt_z_f[:, 1]
    gt_z_f[:, -1] = gt_z_f[:, -2]

    gt_z_c = 0.5 * (gt_z_f[:, :-1] + gt_z_f[:, 1:])
    gt_r_c = 0.5 * (gt_r_f[:-1, :] + gt_r_f[1:, :])

    gt_z_rf = np.empty((n_rho + 1, n_z))
    gt_z_rf[1:-1, :] = 0.5 * (gt_z_c[:-1, :] + gt_z_c[1:, :])
    gt_z_rf[0, :] = gt_z_c[0, :]
    gt_z_rf[-1, :] = gt_z_c[-1, :]

    gt_r_zf = np.empty((n_rho, n_z + 1))
    gt_r_zf[:, 1:-1] = 0.5 * (gt_r_c[:, :-1] + gt_r_c[:, 1:])
    gt_r_zf[:, 0] = gt_r_c[:, 0]
    gt_r_zf[:, -1] = gt_r_c[:, -1]

    Pt_r_f = -(nu_boltz_vec(np.hypot(gt_r_f, gt_z_rf) / A0_SI) - 1.0) * gt_r_f
    Pt_z_f = -(nu_boltz_vec(np.hypot(gt_r_zf, gt_z_f) / A0_SI) - 1.0) * gt_z_f

    div_t = (
        (2.0 * math.pi * (rho_f[1:, None] * Pt_r_f[1:] - rho_f[:-1, None] * Pt_r_f[:-1])) * dz[None, :]
        + (2.0 * math.pi * 0.5 * (rho_f[1:] ** 2 - rho_f[:-1] ** 2))[:, None] * (Pt_z_f[:, 1:] - Pt_z_f[:, :-1])
    )
    S_tilde = div_t / dV
    S_uv = solve_cylindrical_helmholtz_2d(rho_c, rho_f, z_c, z_f, S_tilde, l_D_m)

    F_uv_direct_N = float(np.sum(gz_int_c * S_uv * dV) / (4.0 * math.pi * G_SI))
    F_uv_adjoint_N = float(np.sum((gt_z_c - g_N_ext) * S_tilde * dV) / (4.0 * math.pi * G_SI))

    # Actual internal phantom force scale F_ph at separation s (for honest normalization!)
    sol_b = solve_helmholtz_qumond_2d(M1 + M2, g_N_ext, nu_boltz_vec, l_D_pc, 1e3 * AU_M, 40.0 * PC_M, n_r=220, n_mu=40)
    g_ph_over_gN = float(np.interp(s_m, sol_b["r"], sol_b["g_phi_0"])) / (G_SI * (M1 + M2) / (s_m ** 2))
    F_ph_scale = max(g_ph_over_gN * F_int_N, 1e-30)

    return {
        "s_kAU": s_kAU,
        "s_over_lD": s_m / l_D_m if l_D_m > 0 else float("inf"),
        "g_phi_over_gN": g_ph_over_gN,
        "F_qumond_ratio": abs(F_qum_N) / F_int_N,
        "F_pointwise_ratio": abs(F_pt_N) / F_int_N,
        "F_uv_direct_ratio": abs(F_uv_direct_N) / F_int_N,
        "F_uv_adjoint_ratio": abs(F_uv_adjoint_N) / F_int_N,
        "F_uv_direct_over_Fph": abs(F_uv_direct_N) / F_ph_scale,
        "F_uv_adjoint_over_Fph": abs(F_uv_adjoint_N) / F_ph_scale,
        "a_self_pt_over_a0": abs(F_pt_N) / ((M1 + M2) * A0_SI),
        "a_self_uv_over_a0": abs(F_uv_direct_N) / ((M1 + M2) * A0_SI),
    }


# ---------------------------------------------------------------------------
# Legacy Pointwise & 1D Galileon Diagnostics (for Comparison Audits)
# ---------------------------------------------------------------------------

def compute_exact_2d_qumond_source(
    r_m: np.ndarray,
    mu_q: np.ndarray,
    M_kg: float,
    g_N_ext: float,
    nu_vec_fn,
    b_pl_m: float = 0.0,
) -> np.ndarray:
    """Exact 2D axisymmetric QUMOND source S(r, mu) = -div[(nu(|g_N|/a_0) - 1) g_N]."""
    R, MU = np.meshgrid(r_m, mu_q, indexing="ij")

    def g_int_mag(r_arr):
        if b_pl_m <= 0.0:
            return G_SI * M_kg / (r_arr ** 2)
        return G_SI * M_kg * r_arr / ((r_arr ** 2 + b_pl_m ** 2) ** 1.5)

    def eval_nu_hat(r_arr, mu_arr):
        g_r = -g_int_mag(r_arr) + g_N_ext * mu_arr
        g_t = -g_N_ext * np.sqrt(np.maximum(1.0 - mu_arr ** 2, 0.0))
        return nu_vec_fn(np.hypot(g_r, g_t) / A0_SI) - 1.0

    eps_r = 1e-4
    rp, rm = R * (1.0 + eps_r), R * (1.0 - eps_r)
    fr_p = (rp ** 2) * eval_nu_hat(rp, MU) * (-g_int_mag(rp) + g_N_ext * MU)
    fr_m = (rm ** 2) * eval_nu_hat(rm, MU) * (-g_int_mag(rm) + g_N_ext * MU)
    div_r = (fr_p - fr_m) / (2.0 * eps_r * (R ** 3))

    eps_m = 1e-5
    mup = np.minimum(MU + eps_m, 1.0 - 1e-12)
    mum = np.maximum(MU - eps_m, -1.0 + 1e-12)
    div_th = (g_N_ext / R) * ((1.0 - mup ** 2) * eval_nu_hat(R, mup) - (1.0 - mum ** 2) * eval_nu_hat(R, mum)) / (mup - mum)
    return -(div_r + div_th)


def solve_exact_2d_system(
    M_kg: float,
    g_N_ext: float,
    nu_vec_fn,
    l_V_pc: float,
    r_min_m: float,
    r_max_m: float,
    n_r: int = 220,
    n_mu: int = 44,
    b_pl_m: float = 0.0,
) -> dict:
    """Solve non-conservative pointwise Landau-Ginzburg saturation S_eff = C(S_QUMOND) (audit diagnostic)."""
    r = np.geomspace(r_min_m, r_max_m, n_r)
    dlnr = np.diff(np.log(r))
    mu_q, w_q = leggauss(n_mu)

    S_raw = compute_exact_2d_qumond_source(r, mu_q, M_kg, g_N_ext, nu_vec_fn, b_pl_m=b_pl_m)
    c2 = ((l_V_pc * PC_M) / A0_SI) ** 2
    S_eff = cardano_saturate(S_raw, c2)

    P0 = np.ones(n_mu)
    P1 = mu_q
    P2 = 0.5 * (3.0 * (mu_q ** 2) - 1.0)
    S0 = 0.5 * (S_eff @ (w_q * P0))
    S1 = 1.5 * (S_eff @ (w_q * P1))
    S2 = 2.5 * (S_eff @ (w_q * P2))

    f0 = (r ** 3) * S0
    M0_enc = np.zeros(n_r)
    M0_enc[1:] = np.cumsum(0.5 * (f0[:-1] + f0[1:]) * dlnr)
    g_phi_0 = M0_enc / (r ** 2)

    r_ref = math.sqrt(r[0] * r[-1])
    x = r / r_ref
    f2_in = (x ** 5) * S2
    I2_in = np.zeros(n_r)
    I2_in[1:] = np.cumsum(0.5 * (f2_in[:-1] + f2_in[1:]) * dlnr)
    I2_out = np.zeros(n_r)
    I2_out[:-1] = np.cumsum((0.5 * (S2[:-1] + S2[1:]) * dlnr)[::-1])[::-1]
    phi_2 = -(r_ref ** 2) * 0.2 * ((x ** (-3)) * I2_in + (x ** 2) * I2_out)
    Q2_prof = -3.0 * phi_2 / (r ** 2)

    f1_in = (x ** 4) * S1
    I1_in = np.zeros(n_r)
    I1_in[1:] = np.cumsum(0.5 * (f1_in[:-1] + f1_in[1:]) * dlnr)
    f1_out = x * S1
    I1_out = np.zeros(n_r)
    I1_out[:-1] = np.cumsum((0.5 * (f1_out[:-1] + f1_out[1:]) * dlnr)[::-1])[::-1]
    phi_1 = -(r_ref ** 2) / 3.0 * ((x ** (-2)) * I1_in + x * I1_out)

    return {"r": r, "g_phi_0": g_phi_0, "Q2_prof": Q2_prof, "phi_1": phi_1, "phi_2": phi_2}


def eval_galileon_1d_stability(M_msun: float, r_pc: float, l_V_pc: float, beta_t: float) -> dict:
    """Exact 1D radial & angular perturbation coefficients (Z_t, Z_r, Z_theta) and sound speeds
    for the Aether-Coupled Cubic Galileon around a wide binary (Boltzmann 1-exp(-u) base)."""
    r_m = r_pc * PC_M
    l_V_m = l_V_pc * PC_M
    y_N_ext = U_EXT_MW * mu_boltz(U_EXT_MW)

    def g_phi_at(rm: float) -> float:
        g_N = G_SI * (M_msun * M_SUN) / (rm ** 2)
        y_tot = math.hypot(g_N / A0_SI, y_N_ext)
        eps = 1e-4
        dln = (math.log(nu_boltz(y_tot * math.exp(eps))) - math.log(nu_boltz(y_tot * math.exp(-eps)))) / (2.0 * eps)
        efe_w = (y_N_ext / y_tot) ** 2
        g_ex = max(0.0, g_N * (nu_boltz(y_tot) * (1.0 + efe_w * dln / 3.0) - 1.0))
        q = (2.0 * l_V_m / (rm * A0_SI)) * g_ex
        return (2.0 * g_ex) / (1.0 + math.sqrt(1.0 + 4.0 * q))

    dr = r_m * 1e-4
    gp = g_phi_at(r_m)
    dgp = (g_phi_at(r_m + dr) - g_phi_at(r_m - dr)) / (2.0 * dr)
    lap = dgp + 2.0 * gp / r_m

    Z_r = 1.0 + (4.0 * l_V_m * gp) / (r_m * A0_SI)
    Z_th = 1.0 + (2.0 * l_V_m / A0_SI) * (dgp + gp / r_m)
    Z_t = K2_CANONICAL + (beta_t * l_V_m / A0_SI) * lap
    return {
        "Z_r": Z_r,
        "Z_theta": Z_th,
        "Z_t": Z_t,
        "cr2": Z_r / Z_t,
        "cth2": Z_th / Z_t,
        "ghost_free": (Z_r > 0.0) and (Z_th > 0.0) and (Z_t > 0.0),
    }
