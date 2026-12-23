# -------------------------------------------------------------------- #
# Mohammad Rezanejadnafouti (mxr861@case.edu)                            #
# Dept. of Civil Engineering                                           #
# Case Western Reserve University                                      #
# -------------------------------------------------------------------- #
#
# Finite element utility: face_jacobian.
# Educational poromechanics implementation; see repository README.

import numpy as np
from Q1_scalar_shape_nat_grad import Q1_scalar_shape_nat_grad


def face_jacobian(boundary_id, psi, eta, C):
    GN = Q1_scalar_shape_nat_grad(psi, eta)

    if boundary_id in ["S", "N"]:
        tangent = GN[0, :] @ C
    else:
        tangent = GN[1, :] @ C

    return np.linalg.norm(tangent)
