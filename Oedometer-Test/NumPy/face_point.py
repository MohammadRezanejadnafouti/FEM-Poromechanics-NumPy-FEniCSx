# -------------------------------------------------------------------- #
# Mohammad Rezanejadnafouti (mxr861@case.edu)                            #
# Dept. of Civil Engineering                                           #
# Case Western Reserve University                                      #
# -------------------------------------------------------------------- #
#
# Finite element utility: face_point.
# Educational poromechanics implementation; see repository README.

import numpy as np

def face_point(boundary_id, s):
    if boundary_id == "S":
        return s, -1.0
    if boundary_id == "N":
        return s, 1.0
    if boundary_id == "W":
        return -1.0, s
    if boundary_id == "E":
        return 1.0, s

    raise ValueError("Unknown boundary id")
