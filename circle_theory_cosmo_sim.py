import numpy as np
from scipy.integrate import solve_ivp

PI_4 = np.pi / 4.0
OMEGA_CRIT = 0.9999
ETA_0 = 2.8
ZETA = 0.65
KAPPA_INT = 0.02
EPS = 1e-5

def eta_strip(omega_c2):
    if omega_c2 > PI_4:
        return ETA_0 * ((omega_c2 - PI_4) ** 1.2)
    return 0.0

def gamma_even(N):
    return 0.12 * np.exp(-0.3 * max(0.0, -N))

def gamma_odd(N):
    return 0.04 * np.exp(0.2 * min(0.0, N))

def dydN(N, y):
    om_c2, om_c3, om_m = y
    om_c2 = np.clip(om_c2, 1e-6, OMEGA_CRIT)
    om_c3 = max(0.0, om_c3)
    om_m = max(0.0, om_m)

    eta = eta_strip(om_c2)
    g_ev = gamma_even(N)
    g_od = gamma_odd(N)

    d_c2 = 3.0 * om_c2 * (1.0 - om_c2) * np.cos(2.0 * (om_c2 - PI_4)) + g_ev + eta * om_c3
    d_c3 = -3.0 * om_c3 + g_od * (om_c3 / (om_c2 + EPS)) - eta * om_c3
    d_m  = -3.0 * om_m + KAPPA_INT * g_od * om_c3 * om_c2 - ZETA * eta * om_m

    total = om_c2 + om_c3 + om_m
    norm_corr = (1.0 - total) * 5.0
    return [d_c2 + norm_corr * om_c2, d_c3 + norm_corr * om_c3, d_m + norm_corr * om_m]

def hit_balloon_rupture(N, y):
    return y[0] - OMEGA_CRIT

hit_balloon_rupture.terminal = True
hit_balloon_rupture.direction = 1

if __name__ == "__main__":
    y0 = [0.683, 0.268, 0.049]
    sol = solve_ivp(dydN, [0.0, 2.5], y0, events=hit_balloon_rupture, dense_output=True, max_step=0.005)

    print("=== The Circle Theory Late-Time Cosmological Simulation (N=0 to Big Bounce) ===")
    print(f"{'N=ln(a)':<10} | {'a (Scale)':<10} | {'Omega_c2 (DE)':<16} | {'Omega_c3 (DM)':<16} | {'Omega_m (Matter)':<16} | {'H/H0 Ratio'}")
    print("-" * 98)

    for i in range(0, len(sol.t), max(1, len(sol.t)//12)):
        N_val = sol.t[i]
        a_val = np.exp(N_val)
        c2, c3, m = sol.y[:, i]
        eta = eta_strip(c2)
        H_ratio = np.sqrt(max(0.0, (m * a_val**(-3 + ZETA*eta) + c3 * a_val**(-3 + eta) + c2) * (1.0 - (c2 / OMEGA_CRIT)**4)))
        status = " [>78.54% Super-Accel]" if c2 > PI_4 else ""
        print(f"{N_val:<10.3f} | {a_val:<10.3f} | {c2*100:>14.2f}% | {c3*100:>14.2f}% | {m*100:>14.2f}% | {H_ratio:.4f}{status}")

    N_end = sol.t[-1]
    c2_end, c3_end, m_end = sol.y[:, -1]
    print("-" * 98)
    print(f"T-Duality Schwarzschild Bounce Triggered: N = {N_end:.4f} (a = {np.exp(N_end):.3f}), Omega_c2 = {c2_end*100:.2f}%, H/H0 -> 0 (Big Bounce)")
