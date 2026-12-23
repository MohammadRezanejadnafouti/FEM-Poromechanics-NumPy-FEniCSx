# -------------------------------------------------------------------- #
# Mohammad Rezanejadnafouti (mxr861@case.edu)                            #
# Dept. of Civil Engineering                                           #
# Case Western Reserve University                                      #
# -------------------------------------------------------------------- #
#
# Finite element utility: generate_Q1_2d_mesh.
# Educational poromechanics implementation; see repository README.

import numpy as np
def generate_Q1_2d_mesh(L, Nel):
    dofs_per_cell = 4
    n=int(np.sqrt(Nel))
    x_space=np.linspace(0,L,n+1)
    y_space=np.linspace(0,L,n+1)
    #print('x is',x_space)
    #print('y is',y_space)
    node_position=[]
    for ix in range(n+1):
        for iy in range(n+1):
            x=x_space[ix]
            y=y_space[n-iy]
            node_position.append([x, y])
    #print('node_position is 1',node_position)
    node_position=np.array(node_position)
    #print('node_position is 2',node_position)
    node_idx= np.arange((n+1)*(n+1)).reshape(n+1, n+1, order='F')
    #print('node idx is:::::',node_idx)
    elemental_node_idx=np.zeros((Nel,4),dtype=int)
    kk = 0
    for j in range(n):
        for i in range(n):
            tmp_node_idx=node_idx[i:i+2,j:j+2]
            #print('**********')
            #print(node_idx)
            # MATLAB connectivity: [tmp(2,1), tmp(2,2), tmp(1,2), tmp(1,1)]
            elemental_node_idx[kk, :] = [tmp_node_idx[1,0], tmp_node_idx[1,1], tmp_node_idx[0,1], tmp_node_idx[0,0]]
            kk += 1
    tol=1e-10
    boundary_node_idx={
        'W':np.where(np.abs(node_position[:,0])<tol)[0], #Make topel to list
        'E': np.where(np.abs(node_position[:,0] - L) < tol)[0],
        'S': np.where(np.abs(node_position[:,1]) < tol)[0],
        'N': np.where(np.abs(node_position[:,1] - L) < tol)[0]
    }
    #print('boundary node idx',boundary_node_idx)
    boundary_element_idx = {k: [] for k in ['W', 'E', 'S', 'N']}
    for i in range(Nel):
        elem_nodes = elemental_node_idx[i, :]
        for b in ['W','E','S','N']:
            if np.any(np.isin(elem_nodes, boundary_node_idx[b])):
                boundary_element_idx[b].append(i)
    for k in boundary_element_idx:
        boundary_element_idx[k] = np.unique(boundary_element_idx[k])
    return dofs_per_cell, node_position, elemental_node_idx, boundary_node_idx, boundary_element_idx