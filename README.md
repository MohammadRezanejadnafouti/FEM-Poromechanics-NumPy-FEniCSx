# FEM Poromechanics with NumPy and FEniCSx

**Mohammad Rezanejadnafouti** | Department of Civil Engineering, Case Western Reserve University

This educational project implements small-strain coupled hydro-mechanical finite element models in two dimensions, using both manual NumPy assembly and FEniCSx variational forms. Two trapezoidal examples demonstrate the effect of mechanical constraints and hydraulic drainage on the displacement and pore-water pressure fields.

## Method

- Linear elastic skeleton under plane-strain conditions.
- Coupled displacement–pore pressure formulation with equal-order Q1–Q1 quadrilateral interpolation.
- Monolithic solution, backward Euler time integration, and Darcy flow.
- Manual element matrices, quadrature, scatter/assembly, and essential boundary conditions in NumPy.
- Mixed function spaces, UFL weak forms and PETSc linear solves in FEniCSx.
- Optional Gmsh transfinite quadrilateral mesh generation and Meshio/XDMF transfer for visualization in ParaView.

The model assumes incompressible constituents (no separate compressibility/storage term in these examples). All six runs use a final time of 1 s, 10 time steps, a top traction ramp from zero to (0, −20) Pa, Young's modulus of 30 MPa, Poisson's ratio of 0.30, Biot coefficient 1, and hydraulic mobility of 10⁻⁶ m²/(Pa·s).

## Model definitions

| Example | Geometry | Mechanical constraints | Hydraulic conditions |
|---|---|---|---|
| Educational poromechanics | Trapezoid: vertices (0,0), (2,0.5), (2,1), (0,1) m | Both displacement components fixed at the left boundary; vertical traction on top | Zero pressure at top; zero normal flux elsewhere |
| Oedometer-inspired test | Same trapezoid | Horizontal displacement fixed on both sides; vertical displacement fixed at bottom; vertical traction on top | Zero pressure at top and bottom; zero normal flux on sides |

The second model is an educational oedometric boundary-condition example, not a simulated laboratory test with a measured experimental response.

## Repository structure

```text
Educational-Poromechanics/
    NumPy/              # Driver and local FEM utilities
    FEniCSx/            # Built-in mesh and Gmsh/Meshio drivers
    Results/           # Six original output plots
Oedometer-Test/
    NumPy/
    FEniCSx/
    Results/
results_summary.csv
requirements-numpy.txt
README.md
```

Both NumPy folders intentionally include the small supporting modules so that each example can be executed independently without changing its original imports.

## Running the examples

For the NumPy examples, Python with NumPy and Matplotlib is required. Install these in a suitable environment using:

```bash
python -m pip install -r requirements-numpy.txt
```

Run each driver from its own directory, for example:

```bash
cd Educational-Poromechanics/NumPy
python educational_poromechanics_numpy.py
```

For the four FEniCSx drivers, use an existing compatible FEniCSx environment with UFL, Basix, MPI (mpi4py) and PETSc (petsc4py). Gmsh drivers also require Gmsh, Meshio and the XDMF/HDF5 I/O dependencies.

| Example | Driver (relative to its example directory) | Elements |
|---|---|---:|
| Educational poromechanics | `NumPy/educational_poromechanics_numpy.py` | 1 |
| Educational poromechanics | `FEniCSx/educational_poromechanics_fenicsx.py` | 1 |
| Educational poromechanics | `FEniCSx/educational_poromechanics_fenicsx_gmsh.py` | 4 |
| Oedometer-inspired | `NumPy/oedometer_numpy.py` | 4 |
| Oedometer-inspired | `FEniCSx/oedometer_fenicsx.py` | 4 |
| Oedometer-inspired | `FEniCSx/oedometer_fenicsx_gmsh.py` | 81 |

The original scripts print the nodal results, free-DOF residuals and time histories. NumPy plots are shown interactively; FEniCSx scripts also write PNG figures. Gmsh variants generate mesh and XDMF result files in the working directory; keep paired XDMF/HDF5 files together if opening them in ParaView. Run each example in its own working directory to avoid replacing generated files with the same name.

## Numerical results

Results below are transcribed from the recorded executions, to the precision reported by the scripts. The full summary is available in [results_summary.csv](results_summary.csv).

| Example | Implementation | Elements | Maximum nodal pressure (Pa) | Minimum vertical displacement (m) | Maximum free-DOF residual |
|---|---|---:|---:|---:|---:|
| Educational | NumPy | 1 | 0.17426 | −9.5564e−6 | 3.20e−14 |
| Educational | FEniCSx | 1 | 0.17426 | −9.5564e−6 | 1.00e−13 |
| Educational | FEniCSx + Gmsh | 4 | 0.398468 | −1.726765e−5 | 2.88e−13 |
| Oedometer | NumPy | 4 | 0.049826 | −4.9968e−7 | 4.66e−15 |
| Oedometer | FEniCSx | 4 | 0.049826 | −4.9968e−7 | 7.11e−15 |
| Oedometer | FEniCSx + Gmsh | 81 | 0.046862 | −4.9952e−7 | 3.51e−14 |

For the matching one-element educational and four-element oedometric meshes, the two implementations agree to the displayed precision in the reported nodal displacements, pressures, and time histories. The 81-element oedometric mesh gives a similar maximum vertical displacement to the four-element case. Comparisons between different element counts are illustrative, not a mesh-convergence study. Discrete residuals indicate satisfaction of the assembled equations; they do not establish physical or experimental validation. Equal-order mixed interpolation is used here for learning; its stability under near-undrained conditions requires a separate study.

### Educational poromechanics

The deformed meshes are magnified by a factor of 2,000.

| Run | Original and deformed mesh | Pore-water pressure |
|---|---|---|
| NumPy — 1 element | ![NumPy displacement](Educational-Poromechanics/Results/numpy_deformed_mesh.png) | ![NumPy pressure](Educational-Poromechanics/Results/numpy_pore_pressure.png) |
| FEniCSx — 1 element | ![FEniCSx displacement](Educational-Poromechanics/Results/fenicsx_deformed_mesh.png) | ![FEniCSx pressure](Educational-Poromechanics/Results/fenicsx_pore_pressure.png) |
| FEniCSx + Gmsh — 4 elements | ![Gmsh displacement](Educational-Poromechanics/Results/fenicsx_gmsh_deformed_mesh.png) | ![Gmsh pressure](Educational-Poromechanics/Results/fenicsx_gmsh_pore_pressure.png) |

### Oedometer-inspired test

The deformed meshes are magnified by a factor of 250,000.

| Run | Original and deformed mesh | Pore-water pressure |
|---|---|---|
| NumPy — 4 elements | ![NumPy displacement](Oedometer-Test/Results/numpy_deformed_mesh.png) | ![NumPy pressure](Oedometer-Test/Results/numpy_pore_pressure.png) |
| FEniCSx — 4 elements | ![FEniCSx displacement](Oedometer-Test/Results/fenicsx_deformed_mesh.png) | ![FEniCSx pressure](Oedometer-Test/Results/fenicsx_pore_pressure.png) |
| FEniCSx + Gmsh — 81 elements | ![Gmsh displacement](Oedometer-Test/Results/fenicsx_gmsh_deformed_mesh.png) | ![Gmsh pressure](Oedometer-Test/Results/fenicsx_gmsh_pore_pressure.png) |

## Background and attribution

The two custom examples are documented in the author's May 2026 educational progress report. The report credits Jacob Fish (2007) for the poromechanics background and a seventh-edition textbook by Braja M. Das for the oedometric-test background; complete bibliographic details are not available in the supplied report. The descriptions and boundary conditions above follow the executable scripts rather than reproducing textbook figures. This repository contains the example implementations and their generated figures, not third-party textbook excerpts or code from the separate Kim, Yun and Suh (2025) benchmark study.

Software documentation: [NumPy](https://numpy.org/doc/), [FEniCSx](https://fenicsproject.org/), [Gmsh](https://gmsh.info/), and [Meshio](https://github.com/nschloe/meshio).

**Contact:** mxr861@case.edu
