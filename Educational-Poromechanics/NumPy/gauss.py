# -------------------------------------------------------------------- #
# Mohammad Rezanejadnafouti (mxr861@case.edu)                            #
# Dept. of Civil Engineering                                           #
# Case Western Reserve University                                      #
# -------------------------------------------------------------------- #
#
# Finite element utility: gauss.
# Educational poromechanics implementation; see repository README.

import numpy as np
def gauss(num_gauss_points):
    if num_gauss_points == 1:
        gp = np.array([0.0])
        w = np.array([2.0])
    elif num_gauss_points == 2:
        gp = np.array([-0.5773502692, 0.5773502692])
        w = np.array([1.0, 1.0])
    else:
        raise ValueError('Quadrature rule not implemented for number of gauss points greater than 2')
    return w, gp

