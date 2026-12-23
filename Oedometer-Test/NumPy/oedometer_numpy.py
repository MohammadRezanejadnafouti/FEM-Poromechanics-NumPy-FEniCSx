# -------------------------------------------------------------------- #
# Mohammad Rezanejadnafouti (mxr861@case.edu)                            #
# Dept. of Civil Engineering                                           #
# Case Western Reserve University                                      #
# -------------------------------------------------------------------- #
#
# Oedometer-inspired coupled displacement-pressure example using NumPy.
# Educational poromechanics implementation; see repository README.

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.tri as mtri

from generate_Q1_2d_mesh import generate_Q1_2d_mesh
from gauss import gauss
from Q1_2d_shapefun_sym_grad import Q1_2d_shapefun_sym_grad
from construct_scatter_matrix import construct_scatter_matrix
from generate_Q1_2d_mesh import generate_Q1_2d_mesh
from gauss import gauss
from Q1_2d_shapefun_sym_grad import Q1_2d_shapefun_sym_grad
from construct_scatter_matrix import construct_scatter_matrix
from Q1_scalar_shape_value import Q1_scalar_shape_value
from Q1_scalar_shape_nat_grad import Q1_scalar_shape_nat_grad
from Q1_scalar_shape_phys_grad import Q1_scalar_shape_phys_grad
from Q1_vector_shape_value import Q1_vector_shape_value
from face_point import face_point
from face_jacobian import face_jacobian
from apply_dirichlet_bc import apply_dirichlet_bc
from solve_backward_euler import solve_backward_euler

# --------------------- Input --------------------- #
L_domain = 2.0
Nel = 4
el = "Q1"

dofs_per_node_u = 2
dofs_per_node_p = 1

Ngp = 2

E = 3.0e7
nu = 0.30
alpha = 1.0

k = 1.0e-6
mu_f = 1.0
k_over_mu_f = k / mu_f

D = E / ((1.0 + nu) * (1.0 - 2.0 * nu)) * np.array([
    [1.0 - nu, nu, 0.0],
    [nu, 1.0 - nu, 0.0],
    [0.0, 0.0, 0.5 * (1.0 - 2.0 * nu)]
])

m = np.array([[1.0], [1.0], [0.0]])

b = np.array([0.0, 0.0])
source = 0.0

Ddx = [0.0, 0.0]
Did_x = ["W", "E"]

Ddy = [0.0]
Did_y = ["S"]

Pbc_value = [0.0,0.0]
Pid = ["N","S"]

Ntx = [0.0]
Nty = [-20.0]
Nid = ["N"]

Qn_value = []
Qid = []

t0 = 0.0
t1 = 1.0
num_steps = 10


# --------------------- Mesh generation --------------------- #
if el == "Q1":
    dofs_per_cell_p, node_position, elemental_node_idx, boundary_node_idx, boundary_element_idx = generate_Q1_2d_mesh(
        L_domain, Nel
    )
    dofs_per_cell_u = dofs_per_cell_p * dofs_per_node_u
else:
    raise ValueError("Unknown element type")

Nnode = node_position.shape[0]
ndof_u = Nnode * dofs_per_node_u
ndof_p = Nnode * dofs_per_node_p
ndof_total = ndof_u + ndof_p

node_position[:, 1] = 0.5 * node_position[:, 1]
node_position[:, 1] = (
    ((L_domain / 4.0) + (L_domain - node_position[:, 0]) / 4.0)
    * node_position[:, 1]
    + node_position[:, 0] / 4.0
)


# --------------------- Gauss quadrature --------------------- #
w, gp = gauss(Ngp)


# --------------------- Essential BC --------------------- #
Ubc = np.zeros(ndof_u)
Ubc_flags = np.zeros(ndof_u, dtype=int)

for i, did in enumerate(Did_x):
    idx = boundary_node_idx[did]
    Ubc[2 * idx] = Ddx[i]
    Ubc_flags[2 * idx] = 1

for i, did in enumerate(Did_y):
    idx = boundary_node_idx[did]
    Ubc[2 * idx + 1] = Ddy[i]
    Ubc_flags[2 * idx + 1] = 1



Pbc = np.zeros(ndof_p)
Pbc_flags = np.zeros(ndof_p, dtype=int)

for i, pid in enumerate(Pid):
    idx = boundary_node_idx[pid]

    Pbc[idx] = Pbc_value[i]
    Pbc_flags[idx] = 1

Xbc = np.concatenate([Ubc, Pbc])
Xbc_flags = np.concatenate([Ubc_flags, Pbc_flags])


# --------------------- Assembly of K, Q, Phi, f, g --------------------- #
K = np.zeros((ndof_u, ndof_u))
Q = np.zeros((ndof_u, ndof_p))
Phi = np.zeros((ndof_p, ndof_p))

f_ext = np.zeros(ndof_u)
g_ext = np.zeros(ndof_p)

for cell in range(Nel):
    element_nodes = elemental_node_idx[cell]
    C = node_position[element_nodes, :]

    Lu = construct_scatter_matrix(element_nodes, dofs_per_node_u, Nnode)
    Lp = construct_scatter_matrix(element_nodes, dofs_per_node_p, Nnode)

    K_cell = np.zeros((dofs_per_cell_u, dofs_per_cell_u))
    Q_cell = np.zeros((dofs_per_cell_u, dofs_per_cell_p))
    Phi_cell = np.zeros((dofs_per_cell_p, dofs_per_cell_p))

    f_cell = np.zeros(dofs_per_cell_u)
    g_cell = np.zeros(dofs_per_cell_p)

    for q1 in range(Ngp):
        for q2 in range(Ngp):
            psi = gp[q1]
            eta = gp[q2]

            Np = Q1_scalar_shape_value(psi, eta).reshape(1, 4)
            Nu = Q1_vector_shape_value(psi, eta)

            B, detJ = Q1_2d_shapefun_sym_grad(psi, eta, C)
            Bp, detJ_check = Q1_scalar_shape_phys_grad(psi, eta, C)

            JxW = detJ * w[q1] * w[q2]

            K_cell += JxW * (B.T @ D @ B)
            Q_cell += JxW * (B.T @ (alpha * m) @ Np)
            Phi_cell += JxW * (Bp.T @ (k_over_mu_f * np.eye(2)) @ Bp)

            f_cell += JxW * (Nu.T @ b)
            g_cell += JxW * (Np.ravel() * source)

    K += Lu.T @ K_cell @ Lu
    Q += Lu.T @ Q_cell @ Lp
    Phi += Lp.T @ Phi_cell @ Lp

    f_ext += Lu.T @ f_cell
    g_ext += Lp.T @ g_cell


# --------------------- Mechanical Neumann BC --------------------- #
for i, nid in enumerate(Nid):
    traction = np.array([Ntx[i], Nty[i]])
    belem_idx = boundary_element_idx[nid]

    for current_element in belem_idx:
        element_nodes = elemental_node_idx[current_element]
        C = node_position[element_nodes, :]

        Lu = construct_scatter_matrix(element_nodes, dofs_per_node_u, Nnode)
        f_face = np.zeros(dofs_per_cell_u)

        for q in range(Ngp):
            psi, eta = face_point(nid, gp[q])
            Nu = Q1_vector_shape_value(psi, eta)
            J_face = face_jacobian(nid, psi, eta, C)

            f_face += w[q] * J_face * (Nu.T @ traction)

        f_ext += Lu.T @ f_face


# --------------------- Flow Neumann BC --------------------- #
for i, qid in enumerate(Qid):
    qbar = Qn_value[i]
    belem_idx = boundary_element_idx[qid]

    for current_element in belem_idx:
        element_nodes = elemental_node_idx[current_element]
        C = node_position[element_nodes, :]

        Lp = construct_scatter_matrix(element_nodes, dofs_per_node_p, Nnode)
        g_face = np.zeros(dofs_per_cell_p)

        for q in range(Ngp):
            psi, eta = face_point(qid, gp[q])
            Np = Q1_scalar_shape_value(psi, eta)
            J_face = face_jacobian(qid, psi, eta, C)

            g_face += w[q] * J_face * Np * qbar

        g_ext += Lp.T @ g_face


# --------------------- Build Poromechanics Block System --------------------- #
# Correct form:
#
# [0  0] [d_dot]   [K  -Q  ] [d]   [f_ext]
# [Q' 0] [p_dot] + [0  Phi] [p] = [g_ext]

Cmat = np.block([
    [np.zeros((ndof_u, ndof_u)), np.zeros((ndof_u, ndof_p))],
    [Q.T, np.zeros((ndof_p, ndof_p))]
])

Kstar = np.block([
    [K, -Q],
    [np.zeros((ndof_p, ndof_u)), Phi]
])


# --------------------- Solve Transient System --------------------- #
t_grid = np.linspace(t0, t1, num_steps + 1)
x0 = np.zeros(ndof_total)


def load_factor(t):
    return min(t / t1, 1.0)


def rhs_func(t):
    lf = load_factor(t)
    return np.concatenate([lf * f_ext, lf * g_ext])


x_hist = solve_backward_euler(
    Cmat,
    Kstar,
    rhs_func,
    t_grid,
    x0,
    Xbc,
    Xbc_flags
)

x = x_hist[-1]

d = x[:ndof_u]
p = x[ndof_u:]


# --------------------- Output --------------------- #
print("************************************ Final Displacement and Pressure ************************************")
print("Node |      x [m]     |      y [m]     |    u_x [m]   |    u_y [m]   |      p")
print("---------------------------------------------------------------------------------------------------------")

for i in range(Nnode):
    ux = d[2 * i]
    uy = d[2 * i + 1]

    print(
        f"{i:4d} | {node_position[i, 0]:12.4f} | {node_position[i, 1]:12.4f} | "
        f"{ux:12.4e} | {uy:12.4e} | {p[i]:12.4e}"
    )


# --------------------- Residual Check --------------------- #
dt_last = t_grid[-1] - t_grid[-2]

R = (
    Cmat @ ((x_hist[-1] - x_hist[-2]) / dt_last)
    + Kstar @ x_hist[-1]
    - rhs_func(t_grid[-1])
)

free_dofs = Xbc_flags == 0
fixed_dofs = Xbc_flags == 1

print("\nMaximum residual on free DOFs:")
print(np.max(np.abs(R[free_dofs])))

print("\nReaction/residual on fixed DOFs:")
print(R[fixed_dofs])


# --------------------- Time History --------------------- #
print("\nTime history:")
print(" t        ||d||          ||p||")
print("--------------------------------")

for t, x in zip(t_grid, x_hist):
    d_t = x[:ndof_u]
    p_t = x[ndof_u:]

    print(f"{t:5.2f}   {np.linalg.norm(d_t):12.5e}   {np.linalg.norm(p_t):12.5e}")


# --------------------- Plot Original and Deformed Mesh --------------------- #

scale = 250000.0
u_nodes = d.reshape(Nnode, 2)

plt.figure(figsize=(7, 4))

for elem in elemental_node_idx:
    xy0 = node_position[elem]
    u_elem = u_nodes[elem]   # displacement per node

    xy1 = xy0 + scale * u_elem

    plt.plot(
        np.r_[xy0[:,0], xy0[0,0]],
        np.r_[xy0[:,1], xy0[0,1]],
        "k-", lw=0.6
    )

    plt.plot(
        np.r_[xy1[:,0], xy1[0,0]],
        np.r_[xy1[:,1], xy1[0,1]],
        "r-", lw=1.0
    )

plt.plot([], [], "k-", label="Original")
plt.plot([], [], "r-", label="Deformed")
plt.xlabel("x [m]")
plt.ylabel("y [m]")
plt.title("Original and Deformed Mesh")
plt.axis("equal")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()

# --------------------- Plot Pore Pressure Distribution --------------------- #
triangles = []

for elem in elemental_node_idx:
    triangles.append([elem[0], elem[1], elem[2]])
    triangles.append([elem[0], elem[2], elem[3]])

triangulation = mtri.Triangulation(
    node_position[:, 0],
    node_position[:, 1],
    triangles
)

plt.figure(figsize=(7, 4))

contour = plt.tricontourf(
    triangulation,
    p,
    levels=30,
    cmap="jet"
)

for elem in elemental_node_idx:
    px = node_position[elem, 0]
    py = node_position[elem, 1]

    plt.plot(
        np.r_[px, px[0]],
        np.r_[py, py[0]],
        "k-",
        linewidth=0.5
    )

plt.colorbar(contour, label="Pore Pressure")
plt.xlabel("x [m]")
plt.ylabel("y [m]")
plt.title("Pore Pressure Distribution")
plt.axis("equal")
plt.tight_layout()
plt.show()
