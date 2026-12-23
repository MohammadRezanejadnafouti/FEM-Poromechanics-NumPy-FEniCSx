# -------------------------------------------------------------------- #
# Mohammad Rezanejadnafouti (mxr861@case.edu)                            #
# Dept. of Civil Engineering                                           #
# Case Western Reserve University                                      #
# -------------------------------------------------------------------- #
#
# Educational coupled example with Gmsh, Meshio and FEniCSx.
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


# --------------------- Physical tags in Gmsh --------------------- #
LEFT_TAG = 1
TOP_TAG = 2
DOMAIN_TAG = 3
RIGHT_TAG = 4
BOTTOM_TAG = 5


# --------------------- User inputs --------------------- #
L_domain = 2.0
H_domain = 1.0
Nel = 4                 # Must be a perfect square: 1, 4, 9, 16, ...

E = 3.0e7
nu = 0.30
alpha = 1.0
k_over_mu = 1.0e-6

t0 = 0.0
t1 = 1.0
num_steps = 10

traction_value = np.array([0.0, -20.0], dtype=np.float64)
scale = 2000.0


# --------------------- Gmsh mesh generation --------------------- #
def create_geometry(Lx, Ly, nx, ny):
    gmsh.initialize()

    try:
        gmsh.model.add("poro_trapezoid")

        p1 = gmsh.model.geo.addPoint(0.0, 0.0, 0.0, 0.1)
        p2 = gmsh.model.geo.addPoint(Lx, 0.5, 0.0, 0.1)
        p3 = gmsh.model.geo.addPoint(Lx, Ly, 0.0, 0.1)
        p4 = gmsh.model.geo.addPoint(0.0, Ly, 0.0, 0.1)

        l1 = gmsh.model.geo.addLine(p1, p2)  # bottom
        l2 = gmsh.model.geo.addLine(p2, p3)  # right
        l3 = gmsh.model.geo.addLine(p3, p4)  # top
        l4 = gmsh.model.geo.addLine(p4, p1)  # left

        loop = gmsh.model.geo.addCurveLoop([l1, l2, l3, l4])
        surface = gmsh.model.geo.addPlaneSurface([loop])

        gmsh.model.geo.synchronize()

        gmsh.model.addPhysicalGroup(1, [l4], LEFT_TAG)
        gmsh.model.setPhysicalName(1, LEFT_TAG, "left")

        gmsh.model.addPhysicalGroup(1, [l3], TOP_TAG)
        gmsh.model.setPhysicalName(1, TOP_TAG, "top")

        gmsh.model.addPhysicalGroup(1, [l2], RIGHT_TAG)
        gmsh.model.setPhysicalName(1, RIGHT_TAG, "right")

        gmsh.model.addPhysicalGroup(1, [l1], BOTTOM_TAG)
        gmsh.model.setPhysicalName(1, BOTTOM_TAG, "bottom")

        gmsh.model.addPhysicalGroup(2, [surface], DOMAIN_TAG)
        gmsh.model.setPhysicalName(2, DOMAIN_TAG, "domain")

        gmsh.model.mesh.setTransfiniteCurve(l1, nx + 1)
        gmsh.model.mesh.setTransfiniteCurve(l2, ny + 1)
        gmsh.model.mesh.setTransfiniteCurve(l3, nx + 1)
        gmsh.model.mesh.setTransfiniteCurve(l4, ny + 1)
        gmsh.model.mesh.setTransfiniteSurface(surface)
        gmsh.model.mesh.setRecombine(2, surface)

        gmsh.model.mesh.generate(2)

        mesh_file = "poro_mesh.msh"
        gmsh.write(mesh_file)

    finally:
        gmsh.finalize()

    return mesh_file


def build_dolfinx_mesh_from_msh(mesh_file):
    msh = meshio.read(mesh_file)

    if MPI.COMM_WORLD.rank == 0:
        print("Cell types in msh:", list(msh.cells_dict.keys()))

    if "quad" in msh.cells_dict:
        cell_type = "quad"
    elif "triangle" in msh.cells_dict:
        cell_type = "triangle"
    else:
        raise ValueError("No supported 2D cell type found in mesh.")

    if MPI.COMM_WORLD.rank == 0:
        print("Selected meshio cell type:", cell_type)

    cells_2d = msh.cells_dict[cell_type]
    domain_data = msh.cell_data_dict["gmsh:physical"][cell_type]

    meshio.write(
        "poro_mesh.xdmf",
        meshio.Mesh(
            points=msh.points[:, :2],
            cells=[(cell_type, cells_2d)],
            cell_data={"name_to_read": [domain_data]},
        ),
    )

    if "line" not in msh.cells_dict:
        raise ValueError("No line cells found for facet tags in mesh.")

    facet_cells = msh.cells_dict["line"]
    facet_data = msh.cell_data_dict["gmsh:physical"]["line"]

    meshio.write(
        "poro_facets.xdmf",
        meshio.Mesh(
            points=msh.points[:, :2],
            cells=[("line", facet_cells)],
            cell_data={"name_to_read": [facet_data]},
        ),
    )

    with XDMFFile(MPI.COMM_WORLD, "poro_mesh.xdmf", "r") as xdmf:
        domain = xdmf.read_mesh(name="Grid")
        cell_tags = xdmf.read_meshtags(domain, name="Grid")

    domain.topology.create_connectivity(domain.topology.dim - 1, domain.topology.dim)

    with XDMFFile(MPI.COMM_WORLD, "poro_facets.xdmf", "r") as xdmf:
        facet_tags = xdmf.read_meshtags(domain, name="Grid")

    if MPI.COMM_WORLD.rank == 0:
        print("DOLFINx cell type:", domain.topology.cell_name())

    return domain, cell_tags, facet_tags, cells_2d


def eps(a):
    return ufl.sym(ufl.grad(a))


def sigma(a, lmbda, mu):
    return 2.0 * mu * eps(a) + lmbda * ufl.tr(eps(a)) * ufl.Identity(2)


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


def order_cell_points(points):
    center = points.mean(axis=0)
    angle = np.arctan2(points[:, 1] - center[1], points[:, 0] - center[0])
    return points[np.argsort(angle)]


# --------------------- Mesh generation and import --------------------- #
nx = int(np.sqrt(Nel))
ny = int(np.sqrt(Nel))

if nx * ny != Nel:
    raise ValueError("Nel must be a perfect square: 1, 4, 9, 16, ...")

mesh_file = create_geometry(L_domain, H_domain, nx, ny)

domain, cell_tags, facet_tags, meshio_cells = build_dolfinx_mesh_from_msh(mesh_file)

gdim = domain.geometry.dim
tdim = domain.topology.dim
fdim = tdim - 1

coords = domain.geometry.x[:, :gdim].copy()
Nnode = coords.shape[0]


# --------------------- Function space --------------------- #
Ve = basix.ufl.element("Lagrange", domain.basix_cell(), 1, shape=(gdim,))
Qe = basix.ufl.element("Lagrange", domain.basix_cell(), 1)

W = fem.functionspace(domain, basix.ufl.mixed_element([Ve, Qe]))

w = fem.Function(W)
w_old = fem.Function(W)

u, p = ufl.TrialFunctions(W)
v, q = ufl.TestFunctions(W)

u_old, p_old = ufl.split(w_old)


# --------------------- Material and time parameters --------------------- #
mu = E / (2.0 * (1.0 + nu))
lmbda = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))

dt = (t1 - t0) / num_steps

load = fem.Constant(domain, PETSc.ScalarType(0.0))
traction = fem.Constant(domain, traction_value.astype(PETSc.ScalarType))


# --------------------- Measures and boundary conditions --------------------- #
dx = ufl.Measure(
    "dx",
    domain=domain,
    metadata={"quadrature_degree": 2},
)

ds = ufl.Measure(
    "ds",
    domain=domain,
    subdomain_data=facet_tags,
    metadata={"quadrature_degree": 2},
)

# Code 1 original BCs:
# mechanical: u = 0 on left
# hydraulic: p = 0 on top
# mechanical load: traction on top
left_facets = facet_tags.find(LEFT_TAG)
top_facets = facet_tags.find(TOP_TAG)

Vu, _ = W.sub(0).collapse()
Qp, _ = W.sub(1).collapse()

zero_u = fem.Function(Vu)
zero_p = fem.Function(Qp)

bc_u = fem.dirichletbc(
    zero_u,
    fem.locate_dofs_topological((W.sub(0), Vu), fdim, left_facets),
    W.sub(0),
)

bc_p = fem.dirichletbc(
    zero_p,
    fem.locate_dofs_topological((W.sub(1), Qp), fdim, top_facets),
    W.sub(1),
)

bcs = [bc_u, bc_p]


# --------------------- Weak form --------------------- #
F = (
    ufl.inner(sigma(u, lmbda, mu), eps(v)) * dx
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
    petsc_options_prefix="poro_",
    petsc_options={"ksp_type": "preonly", "pc_type": "lu"},
)


# --------------------- Output helpers --------------------- #
ux_dof = parent_dofs_at_nodes(W.sub(0).sub(0), coords)
uy_dof = parent_dofs_at_nodes(W.sub(0).sub(1), coords)
pp_dof = parent_dofs_at_nodes(W.sub(1), coords)

left_nodes = np.where(np.isclose(coords[:, 0], 0.0))[0]
top_nodes = np.where(np.isclose(coords[:, 1], H_domain))[0]

fixed_dofs = []
reaction_dofs = []

for node in left_nodes:
    fixed_dofs.extend([ux_dof[node], uy_dof[node]])
    reaction_dofs.extend([ux_dof[node], uy_dof[node]])

for node in top_nodes:
    fixed_dofs.append(pp_dof[node])
    reaction_dofs.append(pp_dof[node])

fixed_dofs = np.array(fixed_dofs, dtype=np.int32)
reaction_dofs = np.array(reaction_dofs, dtype=np.int32)


def nodal_values():
    arr = w.x.array

    u_nodes = np.column_stack(
        [
            arr[ux_dof],
            arr[uy_dof],
        ]
    )

    p_nodes = arr[pp_dof].copy()

    return u_nodes, p_nodes


Vu_out, Vu_to_W = W.sub(0).collapse()
Qp_out, Qp_to_W = W.sub(1).collapse()

u_out = fem.Function(Vu_out)
p_out = fem.Function(Qp_out)

u_out.name = "displacement"
p_out.name = "pore_pressure"


def update_output_functions():
    u_out.x.array[:] = w.x.array[Vu_to_W]
    p_out.x.array[:] = w.x.array[Qp_to_W]

    u_out.x.scatter_forward()
    p_out.x.scatter_forward()


# --------------------- Time stepping and ParaView output --------------------- #
time_hist = [t0]
d_norm_hist = [0.0]
p_norm_hist = [0.0]

t_grid = np.linspace(t0, t1, num_steps + 1)

with XDMFFile(MPI.COMM_WORLD, "poro_results.xdmf", "w") as xdmf:
    xdmf.write_mesh(domain)

    update_output_functions()
    xdmf.write_function(u_out, t0)
    xdmf.write_function(p_out, t0)

    for step in range(num_steps):
        t = t_grid[step + 1]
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


# --------------------- Final printed results --------------------- #
u_nodes, p_nodes = nodal_values()

report_order = np.lexsort((-coords[:, 1], coords[:, 0]))

if MPI.COMM_WORLD.rank == 0:
    print("\n" + "=" * 95)
    print("FINAL DISPLACEMENT AND PORE PRESSURE")
    print("=" * 95)
    print(f"Nel = {Nel}, nodes = {Nnode}, elements per side = {nx}")
    print(
        f"{'Node':<6} "
        f"{'x [m]':<15} "
        f"{'y [m]':<15} "
        f"{'u_x [m]':<15} "
        f"{'u_y [m]':<15} "
        f"{'p':<15}"
    )
    print("-" * 95)

    for local_i, node in enumerate(report_order):
        print(
            f"{local_i:<6} "
            f"{coords[node, 0]:<15.4f} "
            f"{coords[node, 1]:<15.4f} "
            f"{u_nodes[node, 0]:<15.6e} "
            f"{u_nodes[node, 1]:<15.6e} "
            f"{p_nodes[node]:<15.6e}"
        )


# --------------------- Residual and reactions --------------------- #
R_vec = fem_petsc.assemble_vector(
    fem.form(ufl.action(a, w) - L)
)

R_vec.assemble()
R = R_vec.array.copy()

free_dofs = np.setdiff1d(
    np.arange(len(R)),
    fixed_dofs,
)

if MPI.COMM_WORLD.rank == 0:
    print("\nMaximum residual on free DOFs:")
    print(np.max(np.abs(R[free_dofs])))

    print("\nReaction/residual on constrained DOFs:")
    print(R[reaction_dofs])

    print("\nTime history:")
    print(" t        ||d||          ||p||")
    print("--------------------------------")

    for t, dn, pn in zip(time_hist, d_norm_hist, p_norm_hist):
        print(f"{t:5.2f}   {dn:12.5e}   {pn:12.5e}")

    print("\nParaView output written to:")
    print("  poro_results.xdmf")


# --------------------- Matplotlib plots --------------------- #
if MPI.COMM_WORLD.rank == 0:
    domain.topology.create_connectivity(tdim, 0)

    dofmap = domain.geometry.dofmap
    num_cells = domain.topology.index_map(tdim).size_local

    deformed = coords + scale * u_nodes

    plt.figure(figsize=(7, 4))

    for c in range(num_cells):
        pts = order_cell_points(coords[dofmap[c]])
        pts = np.vstack([pts, pts[0]])

        plt.plot(
            pts[:, 0],
            pts[:, 1],
            "k-",
            linewidth=0.8,
        )

    for c in range(num_cells):
        pts = order_cell_points(deformed[dofmap[c]])
        pts = np.vstack([pts, pts[0]])

        plt.plot(
            pts[:, 0],
            pts[:, 1],
            "r-",
            linewidth=1.2,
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
    plt.savefig("fenicsx_gmsh_deformed_mesh.png", dpi=200)

    triangles = []

    for c in range(num_cells):
        cell_nodes = dofmap[c]
        pts = coords[cell_nodes]
        ordered_pts = order_cell_points(pts)

        ordered_nodes = []

        for X in ordered_pts:
            j = np.argmin(np.linalg.norm(coords - X, axis=1))
            ordered_nodes.append(j)

        triangles.append([ordered_nodes[0], ordered_nodes[1], ordered_nodes[2]])
        triangles.append([ordered_nodes[0], ordered_nodes[2], ordered_nodes[3]])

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
        pts = order_cell_points(coords[dofmap[c]])
        pts = np.vstack([pts, pts[0]])

        plt.plot(
            pts[:, 0],
            pts[:, 1],
            "k-",
            linewidth=0.5,
        )

    plt.colorbar(contour, label="Pore Pressure")
    plt.xlabel("x [m]")
    plt.ylabel("y [m]")
    plt.title("Pore Pressure Distribution")
    plt.axis("equal")
    plt.tight_layout()
    plt.savefig("fenicsx_gmsh_pressure.png", dpi=200)

    plt.show()
