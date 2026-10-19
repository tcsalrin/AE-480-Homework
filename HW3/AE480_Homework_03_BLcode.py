# -*- coding: utf-8 -*-
"""Starter code for AE 480 Homework 3: compressible boundary layers."""

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp


def main():
    # Input parameters
    Ma_e = 5
    Pr = 0.72
    sigma = 0.75      # mu/mu_e = (T/T_e)**sigma
    gamma = 1.4
    flag_ad = 0       # 1: adiabatic; 0: isothermal
    g_w = 6           # T_w/T_e; unused for an adiabatic wall
    eta_max = 15
    dt = 0.01         # Output spacing; internal integration steps are adaptive
    n_iter = 30
    tolerance = 1e-5  # Norm of the two edge residuals

    # Choose the two shooting guesses explicitly.
    # q0[0] is f''(0).
    # q0[1] is g(0) for an adiabatic wall, or g'(0) otherwise.
    if flag_ad:
        q0 = np.array([0.60, 5.3])
    else:
        q0 = np.array([0.60, -0.40])
    # These guesses are for Ma_e=5. Adjust them for other cases, or reuse
    # wall values from a nearby converged solution (continuation).

    params = [Ma_e, Pr, gamma, sigma]
    sol_params = [flag_ad, g_w, eta_max, dt, n_iter, tolerance, q0]
    eta, F = solve_compressible_BL(sol_params, params)

    """
    INSERT YOUR CODE HERE
    """


def solve_compressible_BL(sol_params, params, *, verbose=True):
    """Newton shooting with two unknowns and two edge boundary conditions.

    sol_params = [flag_ad, g_w, eta_max, dt, n_iter, tolerance, q0]
    params = [Ma_e, Pr, gamma, sigma]
    Returns eta and F, with columns [f, f', f'', g, g'].
    """
    flag_ad, g_w, eta_max, dt, n_iter, tolerance, q0 = sol_params
    q = np.array(q0, dtype=float, copy=True)
    if q.shape != (2,) or not np.all(np.isfinite(q)):
        raise ValueError("Supply two finite shooting guesses in q0.")
    if tolerance <= 0 or n_iter < 1:
        raise ValueError("Use a positive tolerance and iteration limit.")

    # Integrate more accurately than the requested shooting tolerance.
    rtol = min(1e-8, 0.01 * tolerance)
    atol = min(1e-10, 0.001 * tolerance)

    for i in range(n_iter + 1):
        # 1. Integrate with the current wall guesses.
        eta, F = solve_ode(q, flag_ad, g_w, params, eta_max, dt,
                           rtol=rtol, atol=atol)

        # 2. Measure the errors in f'(eta_max)=1 and g(eta_max)=1.
        residual = F[-1, [1, 3]] - 1
        error = np.linalg.norm(residual)
        if verbose:
            label = "g(0)" if flag_ad else "g'(0)"
            print(f"Iteration {i}: error = {error:.6e}")
            print(f"  f''(0) = {q[0]:.10g}, {label} = {q[1]:.10g}")
            print(f"  f'(eta_max) = {F[-1, 1]:.10g}, g(eta_max) = {F[-1, 3]:.10g}")
        if error < tolerance:
            return eta, F
        if i == n_iter:
            break

        # 3. Estimate the 2-by-2 Jacobian by changing one guess at a time.
        # Column j contains the changes in BOTH residuals per change in q[j].
        J = np.zeros((2, 2))
        for j in range(2):
            dq = 1e-5 * max(1.0, abs(q[j]))
            q_perturbed = q.copy()
            q_perturbed[j] += dq
            _, F_perturbed = solve_ode(q_perturbed, flag_ad, g_w, params,
                                      eta_max, dt, rtol=rtol, atol=atol)
            residual_perturbed = F_perturbed[-1, [1, 3]] - 1
            J[:, j] = (residual_perturbed - residual) / dq

        # 4. Solve J * delta_q = -residual and update both wall guesses.
        q += np.linalg.solve(J, -residual)

    raise RuntimeError(f"Shooting did not converge: error {error:.6e} "
                       f">= tolerance {tolerance:.6e}. "
                       "Try better guesses or increase n_iter.")


def RHS(eta, F, params):
    """Right-hand side for F = [f, f', f'', g, g']."""
    Ma_e, Pr, gamma, sigma = params
    if not np.all(np.isfinite(F)) or F[3] <= 0:
        raise RuntimeError("Invalid temperature or state. Change the shooting guesses.")
    f, fp, fpp, g, gp = F
    C = g**(sigma - 1)
    C_prime = (sigma - 1) * g**(sigma - 2) * gp
    fppp = -(C_prime + f) * fpp / C
    gpp = -(C_prime * gp + Pr * f * gp) / C
    gpp -= Pr * (gamma - 1) * Ma_e**2 * fpp**2
    return np.array([fp, fpp, fppp, gp, gpp])


def solve_ode(q0, flag_ad, g_w, params, eta_max, dt, *,
              rtol=1e-8, atol=1e-10):
    """Integrate one shooting trial from the wall to eta_max."""
    if eta_max <= 0 or dt <= 0:
        raise ValueError("eta_max and dt must be positive.")
    if flag_ad:
        F0 = np.array([0, 0, q0[0], q0[1], 0], dtype=float)
    else:
        F0 = np.array([0, 0, q0[0], g_w, q0[1]], dtype=float)
    eta = np.linspace(0, eta_max, int(np.ceil(eta_max / dt)) + 1)
    sol = solve_ivp(RHS, (0, eta_max), F0, args=(params,),
                    t_eval=eta, rtol=rtol, atol=atol)
    if not sol.success:
        raise RuntimeError(f"Integration failed: {sol.message}")
    F = sol.y.T
    if not np.all(np.isfinite(F)) or np.any(F[:, 3] <= 0):
        raise RuntimeError("Integration returned an invalid state.")
    return sol.t, F


if __name__ == "__main__":
    main()
