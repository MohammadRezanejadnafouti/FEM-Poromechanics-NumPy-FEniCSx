# -------------------------------------------------------------------- #
# Mohammad Rezanejadnafouti (mxr861@case.edu)                            #
# Dept. of Civil Engineering                                           #
# Case Western Reserve University                                      #
# -------------------------------------------------------------------- #
#
# Finite element utility: apply_dirichlet_bc.
# Educational poromechanics implementation; see repository README.

import numpy as np
def apply_dirichlet_bc(A, rhs, bc_values, bc_flags):
    A_mod = A.copy()
    rhs_mod = rhs.copy()

    for i in np.where(bc_flags == 1)[0]:
        rhs_mod -= A_mod[:, i] * bc_values[i]

        A_mod[i, :] = 0.0
        A_mod[:, i] = 0.0
        A_mod[i, i] = 1.0

        rhs_mod[i] = bc_values[i]

    return A_mod, rhs_mod

