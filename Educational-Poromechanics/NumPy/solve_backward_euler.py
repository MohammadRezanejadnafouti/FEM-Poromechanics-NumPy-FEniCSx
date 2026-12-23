# -------------------------------------------------------------------- #
# Mohammad Rezanejadnafouti (mxr861@case.edu)                            #
# Dept. of Civil Engineering                                           #
# Case Western Reserve University                                      #
# -------------------------------------------------------------------- #
#
# Finite element utility: solve_backward_euler.
# Educational poromechanics implementation; see repository README.

import numpy as np
from apply_dirichlet_bc import apply_dirichlet_bc
def solve_backward_euler(Cmat, Kstar, rhs_func, t_grid, x0, bc_values, bc_flags):
    x_hist = np.zeros((len(t_grid), len(x0)))
    x_hist[0] = x0

    for n in range(len(t_grid) - 1):
        dt = t_grid[n + 1] - t_grid[n]

        A = Kstar + Cmat / dt
        rhs = rhs_func(t_grid[n + 1]) + (Cmat @ x_hist[n]) / dt

        A_bc, rhs_bc = apply_dirichlet_bc(A, rhs, bc_values, bc_flags)

        x_hist[n + 1] = np.linalg.solve(A_bc, rhs_bc)

    return x_hist
