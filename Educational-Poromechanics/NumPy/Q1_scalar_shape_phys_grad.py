# -------------------------------------------------------------------- #
# Mohammad Rezanejadnafouti (mxr861@case.edu)                            #
# Dept. of Civil Engineering                                           #
# Case Western Reserve University                                      #
# -------------------------------------------------------------------- #
#
# Finite element utility: Q1_scalar_shape_phys_grad.
# Educational poromechanics implementation; see repository README.

import numpy as np
from Q1_scalar_shape_nat_grad import Q1_scalar_shape_nat_grad
def Q1_scalar_shape_phys_grad(psi, eta, C):
    GN = Q1_scalar_shape_nat_grad(psi, eta)
    J = GN @ C
    detJ = np.linalg.det(J)
    Bp = np.linalg.solve(J, GN)
    return Bp, detJ
