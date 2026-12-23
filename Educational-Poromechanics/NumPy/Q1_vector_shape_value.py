# -------------------------------------------------------------------- #
# Mohammad Rezanejadnafouti (mxr861@case.edu)                            #
# Dept. of Civil Engineering                                           #
# Case Western Reserve University                                      #
# -------------------------------------------------------------------- #
#
# Finite element utility: Q1_vector_shape_value.
# Educational poromechanics implementation; see repository README.

import numpy as np
from Q1_scalar_shape_value import Q1_scalar_shape_value
def Q1_vector_shape_value(psi, eta):
    Np = Q1_scalar_shape_value(psi, eta)
    Nu = np.zeros((2, 8))

    for a in range(4):
        Nu[0, 2 * a] = Np[a]
        Nu[1, 2 * a + 1] = Np[a]

    return Nu
