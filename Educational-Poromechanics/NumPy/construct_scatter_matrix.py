# -------------------------------------------------------------------- #
# Mohammad Rezanejadnafouti (mxr861@case.edu)                            #
# Dept. of Civil Engineering                                           #
# Case Western Reserve University                                      #
# -------------------------------------------------------------------- #
#
# Finite element utility: construct_scatter_matrix.
# Educational poromechanics implementation; see repository README.

import numpy as np
# Function to create scatter matrix for each element
def construct_scatter_matrix(element_nodes, dofs_per_node, Nnode):
    element_dof = []
    for n in element_nodes:
        for d in range(dofs_per_node):
            element_dof.append(n * dofs_per_node + d)
    total_dofs = Nnode * dofs_per_node
    L = np.zeros((len(element_dof), total_dofs))
    for local, global_idx in enumerate(element_dof):
        L[local, global_idx] = 1.0
    return L