# Boundary elements

{py:meth}`~pbsolve.Solver.bem_solvation` solves the same linearized
Poisson–Boltzmann equation as {py:meth}`~pbsolve.Solver.polar_solvation`,
but with unknowns only on the dielectric boundary: a closed triangulated
surface around the charges. There is no grid, no focusing and no boundary
condition to choose; the far field is exact. It is the first stage of a
boundary-element solver (ROADMAP 4.22): you bring the surface. For molecules,
the grid solver remains the tool until pbsolve triangulates molecular
surfaces itself.

## A charged sphere

{py:func}`pbsolve.icosphere` triangulates a sphere (20·4^level triangles,
counter-clockwise seen from outside). Three charges in a sphere of radius
3 Å, compared with Kirkwood's series:

```python
import numpy as np
import pbsolve
from pbsolve.analytic import kirkwood_energy

x = np.array([[0.9, -0.4, 0.3], [-0.7, 0.8, -0.5], [0.2, 0.3, 1.1]])
q = np.array([0.8, -0.6, 0.5])
solver = pbsolve.Solver(pdie=2.0, ionic_strength=0.15)
exact = kirkwood_energy(x, q, 3.0, pdie=2.0, ionic_strength=0.15, ion_radius=0.0)
for level in (3, 4):
    vertices, triangles = pbsolve.icosphere((0.0, 0.0, 0.0), 3.0, level)
    r = solver.bem_solvation(x, q, vertices, triangles)
    print(f"{len(triangles):5d} triangles: {r.energy:.3f} kcal/mol (Kirkwood {exact:.3f}), {r.iterations} iterations")
```

The result holds the energy, the GMRES iterations and residual, and the
potential and its normal derivative at every triangle's centroid
(`r.potential`, `r.normal_derivative`). The solver's `pdie`, `sdie`, ions,
`temperature`, `tol` and `max_iter` apply; `platform`, the grid and the
surface settings do not.

## Method

The potential inside (Coulomb's law in `pdie` plus a reaction field) and
outside (screened by the salt, which reaches the surface: no ion-exclusion
layer, so `ion_radius=0` in the comparison above) are joined by continuity
of φ and of ε∂φ/∂n. Green's theorem turns this into two equations on the
surface for f = φ and h = ∂φ/∂n on the inside, the derivative boundary
integral equation of Juffer et al. (1991), whose kernels are differences
of the free-space and screened Green's functions and stay integrable:

```text
½(1 + ε) f(x) + ∫ (∂G_0/∂n_y − ε ∂G_κ/∂n_y) f − ∫ (G_0 − G_κ) h = φ_coul(x)
½(1 + 1/ε) h(x) + ∫ (∂²G_0 − ∂²G_κ)/∂n_x∂n_y f + ∫ (∂G_κ/∂n_x /ε − ∂G_0/∂n_x) h = ∂φ_coul/∂n(x)
```

with x and y on the surface, n the outward normals, ε = sdie/pdie,
G_κ = e^{−κ|x−y|}/(4π|x−y|) and κ the Debye constant in the solvent.
f and h are constant on each triangle and the equations are imposed at the
centroids; the triangle's own contribution is integrated in
polar coordinates around the centroid (closed form in the radius,
Gauss–Legendre in the angle), the others with 7 points within four triangle
sizes and the centroid beyond. GMRES (restart 60, Jacobi preconditioner)
needs 9 iterations for the sphere above. ΔG_polar = ½ Σ q_i φ_reac(r_i),
with the reaction field from Green's representation formula.

## Accuracy and cost

Flat triangles inscribed in a curved surface miss its curvature inside each
triangle: the energy converges to first order in the triangle size, its
error halving when the number of triangles quadruples (Kirkwood above: 3.7 %
with 1280 triangles, 1.6 % with 5120, 0.7 % with 20480; a Born ion 2.8,
1.3 %). Because the order is known, 2E(4K) − E(K) cancels most of it
(0.1 % from 5120 and 20480 triangles). The matrix is applied directly, so
the cost grows as the square of the number of triangles: 0.3 s for 5120,
4 s for 20480 on 18 CPU threads; a treecode is planned for protein-sized
surfaces.
