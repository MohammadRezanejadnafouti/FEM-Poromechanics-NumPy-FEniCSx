# -------------------------------------------------------------------- #
# Mohammad Rezanejadnafouti (mxr861@case.edu)                            #
# Dept. of Civil Engineering                                           #
# Case Western Reserve University                                      #
# -------------------------------------------------------------------- #
#
# Finite element utility: Q1_scalar_shape_value.
# Educational poromechanics implementation; see repository README.

import numpy as np
def Q1_scalar_shape_value(psi, eta):
    N = np.zeros(4)
    N[0] = 0.25 * (1.0 - psi) * (1.0 - eta)
    N[1] = 0.25 * (1.0 + psi) * (1.0 - eta)
    N[2] = 0.25 * (1.0 + psi) * (1.0 + eta)
    N[3] = 0.25 * (1.0 - psi) * (1.0 + eta)
    return N

