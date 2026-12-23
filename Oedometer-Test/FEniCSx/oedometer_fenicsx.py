# -------------------------------------------------------------------- #
# Mohammad Rezanejadnafouti (mxr861@case.edu)                            #
# Dept. of Civil Engineering                                           #
# Case Western Reserve University                                      #
# -------------------------------------------------------------------- #
#
# Oedometer-inspired coupled example using FEniCSx.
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


L_domain = 2.0
Nel = 4

E = 3.0e7
nu = 0.30
alpha = 1.0
k_over_mu = 1.0e-6

t0 = 0.0
t1 = 1.0
num_steps = 10

traction_value = np.array([0.0, -20.0], dtype=np.float64)


def make_mesh(L, Nel):
    n = int(np.sqrt(Nel))
    if n * n != Nel:
        raise ValueError("Nel must be a perfect square: 1, 4, 9, 16, ...")

    xs = np.linspace(0.0, L, n + 1)
    ys = np.linspace(0.0, L, n + 1)

    coords = []
    for ix in range(n + 1):
        for iy in range(n + 1):
            coords.append([xs[ix], ys[n - iy]])
    coords = np.array(coords, dtype=np.float64)

    tol = 1e-10
    bnodes = {
        "W": np.where(np.abs(coords[:, 0]) < tol)[0],
        "E": np.where(np.abs(coords[:, 0] - L) < tol)[0],
        "S": np.where(np.abs(coords[:, 1]) < tol)[0],
        "N": np.where(np.abs(coords[:, 1] - L) < tol)[0],
    }

    node_idx = np.arange((n + 1) * (n + 1)).reshape(n + 1, n + 1, order="F")
    elems = np.zeros((Nel, 4), dtype=np.int64)

    e = 0
    for j in range(n):
        for i in range(n):
            tmp = node_idx[i:i + 2, j:j + 2]
            elems[e] = [tmp[1, 0], tmp[1, 1], tmp[0, 1], tmp[0, 0]]
            e += 1

    coords[:, 1] = 0.5 * coords[:, 1]
    coords[:, 1] = ((L / 4.0) + (L - coords[:, 0]) / 4.0) * coords[:, 1] + coords[:, 0] / 4.0

    cells = elems[:, [0, 1, 3, 2]]
    return coords, cells, elems, bnodes, n


coords, cells, elems, bnodes, n_side = make_mesh(L_domain, Nel)
Nnode = coords.shape[0]

coord_el = basix.ufl.element("Lagrange", "quadrilateral", 1, shape=(2,))
domain = mesh.create_mesh(MPI.COMM_WORLD, cells, ufl.Mesh(coord_el), coords)

Ve = basix.ufl.element("Lagrange", domain.basix_cell(), 1, shape=(2,))
Qe = basix.ufl.element("Lagrange", domain.basix_cell(), 1)
W = fem.functionspace(domain, basix.ufl.mixed_element([Ve, Qe]))

w = fem.Function(W)
w_old = fem.Function(W)

u, p = ufl.TrialFunctions(W)
v, q = ufl.TestFunctions(W)
u_old, p_old = ufl.split(w_old)

mu = E / (2.0 * (1.0 + nu))
lmbda = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
dt = (t1 - t0) / num_steps

load = fem.Constant(domain, PETSc.ScalarType(0.0))
traction = fem.Constant(domain, traction_value.astype(PETSc.ScalarType))


def eps(a):
    return ufl.sym(ufl.grad(a))


def sigma(a):
    return 2.0 * mu * eps(a) + lmbda * ufl.tr(eps(a)) * ufl.Identity(2)


def left(x):
    return np.isclose(x[0], 0.0)


def right(x):
    return np.isclose(x[0], L_domain)


def bottom(x):
    return np.isclose(x[1], x[0] / 4.0)


def top(x):
    top_y = ((L_domain / 4.0) + (L_domain - x[0]) / 4.0) * (0.5 * L_domain)
    top_y += x[0] / 4.0
    return np.isclose(x[1], top_y)


fdim = domain.topology.dim - 1
top_facets = mesh.locate_entities_boundary(domain, fdim, top)

facet_tags = mesh.meshtags(
    domain,
    fdim,
    np.sort(top_facets),
    np.ones(len(top_facets), dtype=np.int32),
)

dx = ufl.Measure("dx", domain=domain, metadata={"quadrature_degree": 2})
ds = ufl.Measure(
    "ds",
    domain=domain,
    subdomain_data=facet_tags,
    metadata={"quadrature_degree": 2},
)

Vx, _ = W.sub(0).sub(0).collapse()
Vy, _ = W.sub(0).sub(1).collapse()
Qp, _ = W.sub(1).collapse()

zero_x = fem.Function(Vx)
zero_y = fem.Function(Vy)
zero_p = fem.Function(Qp)

bc_left_x = fem.dirichletbc(
    zero_x,
    fem.locate_dofs_geometrical((W.sub(0).sub(0), Vx), left),
    W.sub(0).sub(0),
)

bc_right_x = fem.dirichletbc(
    zero_x,
    fem.locate_dofs_geometrical((W.sub(0).sub(0), Vx), right),
    W.sub(0).sub(0),
)

bc_bottom_y = fem.dirichletbc(
    zero_y,
    fem.locate_dofs_geometrical((W.sub(0).sub(1), Vy), bottom),
    W.sub(0).sub(1),
)

bc_top_p = fem.dirichletbc(
    zero_p,
    fem.locate_dofs_geometrical((W.sub(1), Qp), top),
    W.sub(1),
)

bc_bottom_p = fem.dirichletbc(
    zero_p,
    fem.locate_dofs_geometrical((W.sub(1), Qp), bottom),
    W.sub(1),
)

bcs = [bc_left_x, bc_right_x, bc_bottom_y, bc_top_p, bc_bottom_p]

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
    petsc_options_prefix="oedometer_",
    petsc_options={"ksp_type": "preonly", "pc_type": "lu"},
)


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

side_nodes = np.union1d(bnodes["W"], bnodes["E"])
bottom_nodes = bnodes["S"]
drained_nodes = np.union1d(bnodes["N"], bnodes["S"])

fixed_dofs = np.r_[
    ux_dof[side_nodes],
    uy_dof[bottom_nodes],
    pp_dof[drained_nodes],
]


def nodal_values():
    arr = w.x.array
    u_nodes = np.column_stack([arr[ux_dof], arr[uy_dof]])
    p_nodes = arr[pp_dof].copy()
    return u_nodes, p_nodes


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

u_nodes, p_nodes = nodal_values()

print("************************************ FEniCSx Oedometer Result ************************************")
print(f"Nel = {Nel}, nodes = {Nnode}, elements per side = {n_side}")
print("Node |      x [m]     |      y [m]     |    u_x [m]   |    u_y [m]   |      p")
print("-------------------------------------------------------------------------------------------------")

for i in range(Nnode):
    print(f"{i:4d} | {coords[i,0]:12.4f} | {coords[i,1]:12.4f} | "
          f"{u_nodes[i,0]:12.4e} | {u_nodes[i,1]:12.4e} | {p_nodes[i]:12.4e}")

R_vec = fem_petsc.assemble_vector(fem.form(ufl.action(a, w) - L))
R_vec.assemble()
R = R_vec.array.copy()

free_dofs = np.setdiff1d(np.arange(len(R)), fixed_dofs)

print("\nMaximum residual on free DOFs:")
print(np.max(np.abs(R[free_dofs])))

print("\nReaction/residual on constrained DOFs:")
print(R[fixed_dofs])

print("\nTime history:")
print(" t        ||d||          ||p||")
print("--------------------------------")
for t, dn, pn in zip(time_hist, d_norm_hist, p_norm_hist):
    print(f"{t:5.2f}   {dn:12.5e}   {pn:12.5e}")

scale = 250000.0

plt.figure(figsize=(7, 4))
for elem in elems:
    xy0 = coords[elem]
    xy1 = coords[elem] + scale * u_nodes[elem]
    plt.plot(np.r_[xy0[:,0], xy0[0,0]], np.r_[xy0[:,1], xy0[0,1]], "k-", lw=0.6)
    plt.plot(np.r_[xy1[:,0], xy1[0,0]], np.r_[xy1[:,1], xy1[0,1]], "r-", lw=1.0)

plt.plot([], [], "k-", label="Original")
plt.plot([], [], "r-", label="Deformed")
plt.xlabel("x [m]")
plt.ylabel("y [m]")
plt.title("FEniCSx: Original and Deformed Mesh")
plt.axis("equal")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig("fenicsx_oedometer_deformed_mesh.png", dpi=200)

triangles = []
for elem in elems:
    triangles.append([elem[0], elem[1], elem[2]])
    triangles.append([elem[0], elem[2], elem[3]])

plt.figure(figsize=(7, 4))
triangulation = mtri.Triangulation(coords[:, 0], coords[:, 1], np.array(triangles))
contour = plt.tricontourf(triangulation, p_nodes, levels=30, cmap="jet")

for elem in elems:
    xy0 = coords[elem]
    plt.plot(np.r_[xy0[:,0], xy0[0,0]], np.r_[xy0[:,1], xy0[0,1]], "k-", lw=0.4)

plt.colorbar(contour, label="Pore Pressure")
plt.xlabel("x [m]")
plt.ylabel("y [m]")
plt.title("FEniCSx: Pore Pressure Distribution")
plt.axis("equal")
plt.tight_layout()
plt.savefig("fenicsx_oedometer_pressure.png", dpi=200)

plt.show()
