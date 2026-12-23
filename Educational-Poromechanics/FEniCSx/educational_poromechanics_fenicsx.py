# -------------------------------------------------------------------- #
# Mohammad Rezanejadnafouti (mxr861@case.edu)                            #
# Dept. of Civil Engineering                                           #
# Case Western Reserve University                                      #
# -------------------------------------------------------------------- #
#
# Educational coupled displacement-pressure example using FEniCSx.
# Educational poromechanics implementation; see repository README.

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.tri as mtri

from mpi4py import MPI
from petsc4py import PETSc
import basix.ufl
import ufl
from dolfinx import fem, mesh
from dolfinx.fem import petsc as fem_petsc


# ---------------- User inputs ----------------
L_domain = 2.0
Nel = 1                 # Must be a perfect square: 1, 4, 9, 16, ...

E = 3.0e7
nu = 0.30
alpha = 1.0
k_over_mu = 1.0e-6

t0 = 0.0
t1 = 1.0
num_steps = 10

traction_value = np.array([0.0, -20.0], dtype=np.float64)


# ---------------- Mesh generation ----------------
def generate_q1_trapezoid_mesh(L, Nel):
    n = int(np.sqrt(Nel))
    if n * n != Nel:
        raise ValueError("Nel must be a perfect square: 1, 4, 9, 16, ...")

    x_space = np.linspace(0.0, L, n + 1)
    y_space = np.linspace(0.0, L, n + 1)

    coords = []
    for ix in range(n + 1):
        for iy in range(n + 1):
            coords.append([x_space[ix], y_space[n - iy]])
    coords = np.array(coords, dtype=np.float64)

    node_idx = np.arange((n + 1) * (n + 1)).reshape(n + 1, n + 1, order="F")

    # Manual/local order used by your NumPy code:
    # [bottom-left, bottom-right, top-right, top-left]
    elements_manual = np.zeros((Nel, 4), dtype=np.int64)
    e = 0
    for j in range(n):
        for i in range(n):
            tmp = node_idx[i:i + 2, j:j + 2]
            elements_manual[e, :] = [tmp[1, 0], tmp[1, 1], tmp[0, 1], tmp[0, 0]]
            e += 1

    # Same geometry transformation as the NumPy code.
    coords[:, 1] = 0.5 * coords[:, 1]
    coords[:, 1] = (
        ((L / 4.0) + (L - coords[:, 0]) / 4.0) * coords[:, 1]
        + coords[:, 0] / 4.0
    )

    # FEniCSx quadrilateral order in this environment:
    # [bottom-left, bottom-right, top-left, top-right]
    cells = elements_manual[:, [0, 1, 3, 2]]

    return coords, cells, elements_manual, n


coords, cells, elements_manual, n_per_side = generate_q1_trapezoid_mesh(
    L_domain, Nel
)
Nnode = coords.shape[0]

coord_el = basix.ufl.element("Lagrange", "quadrilateral", 1, shape=(2,))
domain = mesh.create_mesh(MPI.COMM_WORLD, cells, ufl.Mesh(coord_el), coords)

north_y = np.max(coords[:, 1])


# ---------------- Function space ----------------
Ve = basix.ufl.element("Lagrange", domain.basix_cell(), 1, shape=(2,))
Qe = basix.ufl.element("Lagrange", domain.basix_cell(), 1)

W = fem.functionspace(domain, basix.ufl.mixed_element([Ve, Qe]))

w = fem.Function(W)
w_old = fem.Function(W)

u, p = ufl.TrialFunctions(W)
v, q = ufl.TestFunctions(W)
u_old, p_old = ufl.split(w_old)


# ---------------- Parameters ----------------
mu = E / (2.0 * (1.0 + nu))
lmbda = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))

dt = (t1 - t0) / num_steps

load = fem.Constant(domain, PETSc.ScalarType(0.0))
traction = fem.Constant(domain, traction_value.astype(PETSc.ScalarType))


def eps(a):
    return ufl.sym(ufl.grad(a))


def sigma(a):
    return 2.0 * mu * eps(a) + lmbda * ufl.tr(eps(a)) * ufl.Identity(2)


# ---------------- Boundary and measures ----------------
fdim = domain.topology.dim - 1

north_facets = mesh.locate_entities_boundary(
    domain, fdim, lambda x: np.isclose(x[1], north_y)
)

facet_tags = mesh.meshtags(
    domain,
    fdim,
    np.sort(north_facets),
    np.ones(len(north_facets), dtype=np.int32),
)

dx = ufl.Measure("dx", domain=domain, metadata={"quadrature_degree": 2})
ds = ufl.Measure(
    "ds",
    domain=domain,
    subdomain_data=facet_tags,
    metadata={"quadrature_degree": 2},
)


# ---------------- Dirichlet BCs ----------------
def west(x):
    return np.isclose(x[0], 0.0)


def north(x):
    return np.isclose(x[1], north_y)


Vu, _ = W.sub(0).collapse()
Qp, _ = W.sub(1).collapse()

zero_u = fem.Function(Vu)
zero_p = fem.Function(Qp)

bc_u = fem.dirichletbc(
    zero_u,
    fem.locate_dofs_geometrical((W.sub(0), Vu), west),
    W.sub(0),
)

bc_p = fem.dirichletbc(
    zero_p,
    fem.locate_dofs_geometrical((W.sub(1), Qp), north),
    W.sub(1),
)

bcs = [bc_u, bc_p]


# ---------------- Weak form ----------------
F = (
    ufl.inner(sigma(u), eps(v)) * dx
    - alpha * p * ufl.div(v) * dx
    + alpha * ufl.div((u - u_old) / dt) * q * dx
    + k_over_mu * ufl.inner(ufl.grad(p), ufl.grad(q)) * dx
    - load * ufl.inner(traction, v) * ds(1)
)

a = ufl.lhs(F)
L = ufl.rhs(F)

problem = fem_petsc.LinearProblem(
    a,
    L,
    bcs=bcs,
    u=w,
    petsc_options_prefix="poro_",
    petsc_options={"ksp_type": "preonly", "pc_type": "lu"},
)


# ---------------- DOF helpers ----------------
def parent_dofs_at_nodes(subspace, node_coords):
    Vc, sub_to_parent = subspace.collapse()
    dof_coords = Vc.tabulate_dof_coordinates()[:, :2]

    parent = np.zeros(len(node_coords), dtype=np.int32)
    for i, X in enumerate(node_coords):
        j = np.argmin(np.linalg.norm(dof_coords - X, axis=1))
        if not np.allclose(dof_coords[j], X):
            raise RuntimeError(f"Could not match node {i} to a DOF.")
        parent[i] = int(sub_to_parent[j])

    return parent


ux_dof = parent_dofs_at_nodes(W.sub(0).sub(0), coords)
uy_dof = parent_dofs_at_nodes(W.sub(0).sub(1), coords)
pp_dof = parent_dofs_at_nodes(W.sub(1), coords)

west_nodes = np.where(np.isclose(coords[:, 0], 0.0))[0]
north_nodes = np.where(np.isclose(coords[:, 1], north_y))[0]

fixed_dofs = []
reaction_dofs = []

for node in west_nodes:
    fixed_dofs.extend([ux_dof[node], uy_dof[node]])
    reaction_dofs.extend([ux_dof[node], uy_dof[node]])

for node in north_nodes:
    fixed_dofs.append(pp_dof[node])
    reaction_dofs.append(pp_dof[node])

fixed_dofs = np.array(fixed_dofs, dtype=np.int32)
reaction_dofs = np.array(reaction_dofs, dtype=np.int32)


def nodal_values():
    arr = w.x.array
    u_nodes = np.column_stack([arr[ux_dof], arr[uy_dof]])
    p_nodes = arr[pp_dof].copy()
    return u_nodes, p_nodes


# ---------------- Time stepping ----------------
time_hist = [t0]
d_norm_hist = [0.0]
p_norm_hist = [0.0]

for step in range(num_steps):
    t = t0 + (step + 1) * dt
    load.value = PETSc.ScalarType(min(t / t1, 1.0))

    problem.solve()
    w.x.scatter_forward()

    u_nodes, p_nodes = nodal_values()
    time_hist.append(t)
    d_norm_hist.append(np.linalg.norm(u_nodes.reshape(-1)))
    p_norm_hist.append(np.linalg.norm(p_nodes))

    if step != num_steps - 1:
        w_old.x.array[:] = w.x.array
        w_old.x.scatter_forward()


# ---------------- Final results ----------------
u_nodes, p_nodes = nodal_values()

print("************************************ Final Displacement and Pressure ************************************")
print(f"Nel = {Nel}, nodes = {Nnode}, elements per side = {n_per_side}")
print("Node |      x [m]     |      y [m]     |    u_x [m]   |    u_y [m]   |      p")
print("---------------------------------------------------------------------------------------------------------")

for i in range(Nnode):
    print(
        f"{i:4d} | {coords[i, 0]:12.4f} | {coords[i, 1]:12.4f} | "
        f"{u_nodes[i, 0]:12.4e} | {u_nodes[i, 1]:12.4e} | {p_nodes[i]:12.4e}"
    )


# ---------------- Residual and reactions ----------------
R_vec = fem_petsc.assemble_vector(fem.form(ufl.action(a, w) - L))
R_vec.assemble()
R = R_vec.array.copy()

free_dofs = np.setdiff1d(np.arange(len(R)), fixed_dofs)

print("\nMaximum residual on free DOFs:")
print(np.max(np.abs(R[free_dofs])))

print("\nReaction/residual on constrained DOFs:")
print(R[reaction_dofs])


# ---------------- Time history ----------------
print("\nTime history:")
print(" t        ||d||          ||p||")
print("--------------------------------")

for t, dn, pn in zip(time_hist, d_norm_hist, p_norm_hist):
    print(f"{t:5.2f}   {dn:12.5e}   {pn:12.5e}")


# ---------------- Plots ----------------
scale = 2000.0

plt.figure(figsize=(7, 4))

for elem in elements_manual:
    xy0 = coords[elem]
    xy1 = coords[elem] + scale * u_nodes[elem]

    plt.plot(
        np.r_[xy0[:, 0], xy0[0, 0]],
        np.r_[xy0[:, 1], xy0[0, 1]],
        "k-",
        linewidth=0.6,
    )
    plt.plot(
        np.r_[xy1[:, 0], xy1[0, 0]],
        np.r_[xy1[:, 1], xy1[0, 1]],
        "r-",
        linewidth=1.0,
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
plt.savefig("fenicsx_deformed_mesh.png", dpi=200)

triangles = []
for elem in elements_manual:
    triangles.append([elem[0], elem[1], elem[2]])
    triangles.append([elem[0], elem[2], elem[3]])
triangles = np.array(triangles, dtype=np.int32)

triangulation = mtri.Triangulation(coords[:, 0], coords[:, 1], triangles)

plt.figure(figsize=(7, 4))
contour = plt.tricontourf(triangulation, p_nodes, levels=30, cmap="jet")

for elem in elements_manual:
    xy0 = coords[elem]
    plt.plot(
        np.r_[xy0[:, 0], xy0[0, 0]],
        np.r_[xy0[:, 1], xy0[0, 1]],
        "k-",
        linewidth=0.4,
    )

plt.colorbar(contour, label="Pore Pressure")
plt.xlabel("x [m]")
plt.ylabel("y [m]")
plt.title("Pore Pressure Distribution")
plt.axis("equal")
plt.tight_layout()
plt.savefig("fenicsx_pressure.png", dpi=200)

plt.show()
