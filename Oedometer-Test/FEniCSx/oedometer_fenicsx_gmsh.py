# -------------------------------------------------------------------- #
# Mohammad Rezanejadnafouti (mxr861@case.edu)                            #
# Dept. of Civil Engineering                                           #
# Case Western Reserve University                                      #
# -------------------------------------------------------------------- #
#
# Oedometer-inspired coupled example with Gmsh, Meshio and FEniCSx.
# Educational poromechanics implementation; see repository README.

import os
os.environ["GMSH_SKIP_FINALIZE"] = "1"

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.tri as mtri

from mpi4py import MPI
from petsc4py import PETSc

import gmsh
import meshio
import basix.ufl
import ufl

from dolfinx import fem
from dolfinx.fem import petsc as fem_petsc
from dolfinx.io import XDMFFile


# ---------------- Physical tags ----------------
LEFT_TAG = 1
RIGHT_TAG = 2
BOTTOM_TAG = 3
TOP_TAG = 4
DOMAIN_TAG = 5


# ---------------- User inputs ----------------
L_domain = 2.0
H_domain = 1.0
Nel = 81                 # Must be a perfect square: 1, 4, 9, 16, ...

E = 3.0e7
nu = 0.30
alpha = 1.0
k_over_mu = 1.0e-6

t0 = 0.0
t1 = 1.0
num_steps = 10

traction_value = np.array([0.0, -20.0], dtype=np.float64)
scale = 250000.0


# ---------------- Gmsh mesh ----------------
def create_geometry(Lx, Ly, nx, ny):
    """
    Trapezoid:
        bottom: y = x/4
        top   : y = Ly
        left  : x = 0
        right : x = Lx
    """
    gmsh.initialize()
    try:
        gmsh.model.add("poro_oedometer_trapezoid")

        lc = 0.1

        p1 = gmsh.model.geo.addPoint(0.0, 0.0, 0.0, lc)
        p2 = gmsh.model.geo.addPoint(Lx, Lx / 4.0, 0.0, lc)
        p3 = gmsh.model.geo.addPoint(Lx, Ly, 0.0, lc)
        p4 = gmsh.model.geo.addPoint(0.0, Ly, 0.0, lc)

        bottom = gmsh.model.geo.addLine(p1, p2)
        right = gmsh.model.geo.addLine(p2, p3)
        top = gmsh.model.geo.addLine(p3, p4)
        left = gmsh.model.geo.addLine(p4, p1)

        loop = gmsh.model.geo.addCurveLoop([bottom, right, top, left])
        surface = gmsh.model.geo.addPlaneSurface([loop])

        gmsh.model.geo.synchronize()

        gmsh.model.addPhysicalGroup(1, [left], LEFT_TAG)
        gmsh.model.setPhysicalName(1, LEFT_TAG, "left")

        gmsh.model.addPhysicalGroup(1, [right], RIGHT_TAG)
        gmsh.model.setPhysicalName(1, RIGHT_TAG, "right")

        gmsh.model.addPhysicalGroup(1, [bottom], BOTTOM_TAG)
        gmsh.model.setPhysicalName(1, BOTTOM_TAG, "bottom")

        gmsh.model.addPhysicalGroup(1, [top], TOP_TAG)
        gmsh.model.setPhysicalName(1, TOP_TAG, "top")

        gmsh.model.addPhysicalGroup(2, [surface], DOMAIN_TAG)
        gmsh.model.setPhysicalName(2, DOMAIN_TAG, "domain")

        gmsh.model.mesh.setTransfiniteCurve(bottom, nx + 1)
        gmsh.model.mesh.setTransfiniteCurve(top, nx + 1)
        gmsh.model.mesh.setTransfiniteCurve(left, ny + 1)
        gmsh.model.mesh.setTransfiniteCurve(right, ny + 1)

        gmsh.model.mesh.setTransfiniteSurface(surface)
        gmsh.model.mesh.setRecombine(2, surface)

        gmsh.model.mesh.generate(2)

        mesh_file = "oedometer_mesh.msh"
        gmsh.write(mesh_file)

    finally:
        gmsh.finalize()

    return mesh_file


def build_dolfinx_mesh_from_msh(mesh_file):
    msh = meshio.read(mesh_file)

    if "quad" in msh.cells_dict:
        cell_type = "quad"
    elif "triangle" in msh.cells_dict:
        cell_type = "triangle"
    else:
        raise ValueError("No quad or triangle cells found in mesh.")

    cells_2d = msh.cells_dict[cell_type]
    domain_data = msh.cell_data_dict["gmsh:physical"][cell_type]

    meshio.write(
        "oedometer_mesh.xdmf",
        meshio.Mesh(
            points=msh.points[:, :2],
            cells=[(cell_type, cells_2d)],
            cell_data={"name_to_read": [domain_data]},
        ),
    )

    if "line" not in msh.cells_dict:
        raise ValueError("No line cells found for boundary facet tags.")

    facet_cells = msh.cells_dict["line"]
    facet_data = msh.cell_data_dict["gmsh:physical"]["line"]

    meshio.write(
        "oedometer_facets.xdmf",
        meshio.Mesh(
            points=msh.points[:, :2],
            cells=[("line", facet_cells)],
            cell_data={"name_to_read": [facet_data]},
        ),
    )

    with XDMFFile(MPI.COMM_WORLD, "oedometer_mesh.xdmf", "r") as xdmf:
        domain = xdmf.read_mesh(name="Grid")
        cell_tags = xdmf.read_meshtags(domain, name="Grid")

    domain.topology.create_connectivity(
        domain.topology.dim - 1,
        domain.topology.dim,
    )

    with XDMFFile(MPI.COMM_WORLD, "oedometer_facets.xdmf", "r") as xdmf:
        facet_tags = xdmf.read_meshtags(domain, name="Grid")

    return domain, cell_tags, facet_tags


n_side = int(np.sqrt(Nel))
if n_side * n_side != Nel:
    raise ValueError("Nel must be a perfect square: 1, 4, 9, 16, ...")

mesh_file = create_geometry(L_domain, H_domain, n_side, n_side)
domain, cell_tags, facet_tags = build_dolfinx_mesh_from_msh(mesh_file)

coords = domain.geometry.x[:, :2].copy()
Nnode = coords.shape[0]


# ---------------- Function space ----------------
Ve = basix.ufl.element("Lagrange", domain.basix_cell(), 1, shape=(2,))
Qe = basix.ufl.element("Lagrange", domain.basix_cell(), 1)

W = fem.functionspace(domain, basix.ufl.mixed_element([Ve, Qe]))

w = fem.Function(W)
w_old = fem.Function(W)

u, p = ufl.TrialFunctions(W)
v, q = ufl.TestFunctions(W)
u_old, p_old = ufl.split(w_old)


# ---------------- Material parameters ----------------
mu = E / (2.0 * (1.0 + nu))
lmbda = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))

dt = (t1 - t0) / num_steps

load = fem.Constant(domain, PETSc.ScalarType(0.0))
traction = fem.Constant(domain, traction_value.astype(PETSc.ScalarType))


def eps(a):
    return ufl.sym(ufl.grad(a))


def sigma(a):
    return 2.0 * mu * eps(a) + lmbda * ufl.tr(eps(a)) * ufl.Identity(2)


# ---------------- Measures ----------------
tdim = domain.topology.dim
fdim = tdim - 1

dx = ufl.Measure("dx", domain=domain, metadata={"quadrature_degree": 2})
ds = ufl.Measure(
    "ds",
    domain=domain,
    subdomain_data=facet_tags,
    metadata={"quadrature_degree": 2},
)


# ---------------- Boundary conditions: oedometer ----------------
left_facets = facet_tags.find(LEFT_TAG)
right_facets = facet_tags.find(RIGHT_TAG)
bottom_facets = facet_tags.find(BOTTOM_TAG)
top_facets = facet_tags.find(TOP_TAG)

Vx, _ = W.sub(0).sub(0).collapse()
Vy, _ = W.sub(0).sub(1).collapse()
Qp, _ = W.sub(1).collapse()

zero_x = fem.Function(Vx)
zero_y = fem.Function(Vy)
zero_p = fem.Function(Qp)

bc_left_x = fem.dirichletbc(
    zero_x,
    fem.locate_dofs_topological((W.sub(0).sub(0), Vx), fdim, left_facets),
    W.sub(0).sub(0),
)

bc_right_x = fem.dirichletbc(
    zero_x,
    fem.locate_dofs_topological((W.sub(0).sub(0), Vx), fdim, right_facets),
    W.sub(0).sub(0),
)

bc_bottom_y = fem.dirichletbc(
    zero_y,
    fem.locate_dofs_topological((W.sub(0).sub(1), Vy), fdim, bottom_facets),
    W.sub(0).sub(1),
)

bc_top_p = fem.dirichletbc(
    zero_p,
    fem.locate_dofs_topological((W.sub(1), Qp), fdim, top_facets),
    W.sub(1),
)

bc_bottom_p = fem.dirichletbc(
    zero_p,
    fem.locate_dofs_topological((W.sub(1), Qp), fdim, bottom_facets),
    W.sub(1),
)

bcs = [bc_left_x, bc_right_x, bc_bottom_y, bc_top_p, bc_bottom_p]


# ---------------- Weak form ----------------
F = (
    ufl.inner(sigma(u), eps(v)) * dx
    - alpha * p * ufl.div(v) * dx
    + alpha * ufl.div((u - u_old) / dt) * q * dx
    + k_over_mu * ufl.inner(ufl.grad(p), ufl.grad(q)) * dx
    - load * ufl.inner(traction, v) * ds(TOP_TAG)
)

a = ufl.lhs(F)
L = ufl.rhs(F)

problem = fem_petsc.LinearProblem(
    a,
    L,
    bcs=bcs,
    u=w,
    petsc_options_prefix="oedometer_poro_",
    petsc_options={"ksp_type": "preonly", "pc_type": "lu"},
)


# ---------------- DOF helpers ----------------
def parent_dofs_at_nodes(subspace, node_coords):
    Vc, sub_to_parent = subspace.collapse()
    dof_coords = Vc.tabulate_dof_coordinates()[:, :2]

    parent = np.zeros(len(node_coords), dtype=np.int32)
    for i, X in enumerate(node_coords):
        j = np.argmin(np.linalg.norm(dof_coords - X, axis=1))
        parent[i] = int(sub_to_parent[j])

    return parent


ux_dof = parent_dofs_at_nodes(W.sub(0).sub(0), coords)
uy_dof = parent_dofs_at_nodes(W.sub(0).sub(1), coords)
pp_dof = parent_dofs_at_nodes(W.sub(1), coords)


def nodal_values():
    arr = w.x.array
    u_nodes = np.column_stack([arr[ux_dof], arr[uy_dof]])
    p_nodes = arr[pp_dof].copy()
    return u_nodes, p_nodes


left_nodes = np.where(np.isclose(coords[:, 0], 0.0))[0]
right_nodes = np.where(np.isclose(coords[:, 0], L_domain))[0]
bottom_nodes = np.where(np.isclose(coords[:, 1], coords[:, 0] / 4.0))[0]
top_nodes = np.where(np.isclose(coords[:, 1], H_domain))[0]

side_nodes = np.union1d(left_nodes, right_nodes)
drained_nodes = np.union1d(top_nodes, bottom_nodes)

fixed_dofs = np.r_[
    ux_dof[side_nodes],
    uy_dof[bottom_nodes],
    pp_dof[drained_nodes],
]


# ---------------- ParaView output helpers ----------------
Vu_out, Vu_to_W = W.sub(0).collapse()
Qp_out, Qp_to_W = W.sub(1).collapse()

u_out = fem.Function(Vu_out)
u_out.name = "displacement"

p_out = fem.Function(Qp_out)
p_out.name = "pore_pressure"


def update_output_functions():
    u_out.x.array[:] = w.x.array[Vu_to_W]
    p_out.x.array[:] = w.x.array[Qp_to_W]
    u_out.x.scatter_forward()
    p_out.x.scatter_forward()


# ---------------- Time stepping ----------------
time_hist = [t0]
d_norm_hist = [0.0]
p_norm_hist = [0.0]

with XDMFFile(MPI.COMM_WORLD, "oedometer_poro_results.xdmf", "w") as xdmf:
    xdmf.write_mesh(domain)

    update_output_functions()
    xdmf.write_function(u_out, t0)
    xdmf.write_function(p_out, t0)

    for step in range(num_steps):
        t = t0 + (step + 1) * dt
        load.value = PETSc.ScalarType(min(t / t1, 1.0))

        problem.solve()
        w.x.scatter_forward()

        u_nodes, p_nodes = nodal_values()

        time_hist.append(t)
        d_norm_hist.append(np.linalg.norm(u_nodes.reshape(-1)))
        p_norm_hist.append(np.linalg.norm(p_nodes))

        update_output_functions()
        xdmf.write_function(u_out, t)
        xdmf.write_function(p_out, t)

        if step != num_steps - 1:
            w_old.x.array[:] = w.x.array
            w_old.x.scatter_forward()


# ---------------- Final results ----------------
u_nodes, p_nodes = nodal_values()

if MPI.COMM_WORLD.rank == 0:
    order = np.lexsort((-coords[:, 1], coords[:, 0]))

    print("************************************ FEniCSx Oedometer Result ************************************")
    print(f"Nel = {Nel}, nodes = {Nnode}, elements per side = {n_side}")
    print("Node |      x [m]     |      y [m]     |    u_x [m]   |    u_y [m]   |      p")
    print("-------------------------------------------------------------------------------------------------")

    for new_i, old_i in enumerate(order):
        print(
            f"{new_i:4d} | {coords[old_i, 0]:12.4f} | {coords[old_i, 1]:12.4f} | "
            f"{u_nodes[old_i, 0]:12.4e} | {u_nodes[old_i, 1]:12.4e} | "
            f"{p_nodes[old_i]:12.4e}"
        )


# ---------------- Residual and reactions ----------------
R_vec = fem_petsc.assemble_vector(fem.form(ufl.action(a, w) - L))
R_vec.assemble()
R = R_vec.array.copy()

free_dofs = np.setdiff1d(np.arange(len(R)), fixed_dofs)

if MPI.COMM_WORLD.rank == 0:
    print("\nMaximum residual on free DOFs:")
    print(np.max(np.abs(R[free_dofs])))

    print("\nReaction/residual on constrained DOFs:")
    print(R[fixed_dofs])

    print("\nTime history:")
    print(" t        ||d||          ||p||")
    print("--------------------------------")

    for t, dn, pn in zip(time_hist, d_norm_hist, p_norm_hist):
        print(f"{t:5.2f}   {dn:12.5e}   {pn:12.5e}")


# ---------------- Plots ----------------
def ordered_cell_indices(cell_indices, xy):
    pts = xy[cell_indices]
    center = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    return cell_indices[np.argsort(angles)]


if MPI.COMM_WORLD.rank == 0:
    domain.topology.create_connectivity(tdim, 0)

    dofmap = domain.geometry.dofmap
    num_cells = domain.topology.index_map(tdim).size_local

    plt.figure(figsize=(7, 4))

    for c in range(num_cells):
        elem = ordered_cell_indices(dofmap[c], coords)

        xy0 = coords[elem]
        xy1 = coords[elem] + scale * u_nodes[elem]

        plt.plot(
            np.r_[xy0[:, 0], xy0[0, 0]],
            np.r_[xy0[:, 1], xy0[0, 1]],
            "k-",
            lw=0.6,
        )

        plt.plot(
            np.r_[xy1[:, 0], xy1[0, 0]],
            np.r_[xy1[:, 1], xy1[0, 1]],
            "r-",
            lw=1.0,
        )

    plt.plot([], [], "k-", label="Original")
    plt.plot([], [], "r-", label="Deformed")
    plt.xlabel("x [m]")
    plt.ylabel("y [m]")
    plt.title("FEniCSx + Gmsh: Original and Deformed Mesh")
    plt.axis("equal")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig("gmsh_fenicsx_oedometer_deformed_mesh.png", dpi=200)

    triangles = []

    for c in range(num_cells):
        elem = ordered_cell_indices(dofmap[c], coords)
        triangles.append([elem[0], elem[1], elem[2]])
        triangles.append([elem[0], elem[2], elem[3]])

    triangulation = mtri.Triangulation(
        coords[:, 0],
        coords[:, 1],
        np.array(triangles, dtype=np.int32),
    )

    plt.figure(figsize=(7, 4))

    contour = plt.tricontourf(
        triangulation,
        p_nodes,
        levels=30,
        cmap="jet",
    )

    for c in range(num_cells):
        elem = ordered_cell_indices(dofmap[c], coords)
        xy0 = coords[elem]

        plt.plot(
            np.r_[xy0[:, 0], xy0[0, 0]],
            np.r_[xy0[:, 1], xy0[0, 1]],
            "k-",
            lw=0.4,
        )

    plt.colorbar(contour, label="Pore Pressure")
    plt.xlabel("x [m]")
    plt.ylabel("y [m]")
    plt.title("FEniCSx + Gmsh: Pore Pressure Distribution")
    plt.axis("equal")
    plt.tight_layout()
    plt.savefig("gmsh_fenicsx_oedometer_pressure.png", dpi=200)

    plt.show()
