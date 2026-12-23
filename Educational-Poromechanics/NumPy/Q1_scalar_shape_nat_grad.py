# -------------------------------------------------------------------- #
# Mohammad Rezanejadnafouti (mxr861@case.edu)                            #
# Dept. of Civil Engineering                                           #
# Case Western Reserve University                                      #
# -------------------------------------------------------------------- #
#
# Finite element utility: Q1_scalar_shape_nat_grad.
# Educational poromechanics implementation; see repository README.

import numpy as np
def Q1_scalar_shape_nat_grad(psi, eta):
    GN = 0.25 * np.array([
        [eta - 1.0, 1.0 - eta, 1.0 + eta, -eta - 1.0],
        [psi - 1.0, -psi - 1.0, 1.0 + psi, 1.0 - psi]
    ])
    return GN