"""Boundary-element solver (`Solver.bem_solvation`, `pbsolve.icosphere`; ROADMAP 4.22)."""

import numpy as np
import pytest

import pbsolve
from pbsolve.analytic import kirkwood_energy


def test_icosphere_and_the_result():
    v, t = pbsolve.icosphere((1.0, -2.0, 0.5), 3.0, 2)
    assert v.shape == (162, 3) and t.shape == (320, 3) and t.dtype == np.int64
    assert np.allclose(np.linalg.norm(v - [1.0, -2.0, 0.5], axis=1), 3.0)
    s = pbsolve.Solver(platform="CPU")
    r = s.bem_solvation(np.array([[1.0, -2.0, 0.5]]), np.array([1.0]), v, t)
    assert isinstance(r, pbsolve.BemResult) and "BemResult(energy=" in repr(r)
    assert r.potential.shape == r.normal_derivative.shape == (320,)
    assert r.energy < 0 and r.energy == pytest.approx(r.energy_kt * pbsolve.kt_kcal_per_mol(298.15), rel=1e-12)
    assert 0 < r.iterations < 20 and r.residual < 1e-8


@pytest.mark.parametrize("ionic_strength", [0.0, 0.15])
def test_charges_in_a_sphere_converge_to_kirkwood(ionic_strength):
    """Off-centre charges: Kirkwood's series, the salt from the sphere's surface on (no Stern layer)."""
    x = np.array([[0.9, -0.4, 0.3], [-0.7, 0.8, -0.5], [0.2, 0.3, 1.1]])
    q = np.array([0.8, -0.6, 0.5])
    a = 3.0
    s = pbsolve.Solver(platform="CPU", pdie=2.0, ionic_strength=ionic_strength, tol=1e-10)
    exact = kirkwood_energy(x, q, a, pdie=2.0, ionic_strength=ionic_strength, ion_radius=0.0)
    errors = []
    for level in (2, 3, 4):
        v, t = pbsolve.icosphere((0.0, 0.0, 0.0), a, level)
        errors.append(abs(s.bem_solvation(x, q, v, t).energy / exact - 1.0))
    assert errors[1] < errors[0] / 2 and errors[2] < errors[1] / 2, errors
    assert errors[2] < 0.02, errors  # first order: 8.7, 3.7, 1.6 % (charges near the surface)


def test_bad_surfaces_are_refused():
    v, t = pbsolve.icosphere((0.0, 0.0, 0.0), 2.0, 1)
    s = pbsolve.Solver(platform="CPU")
    one = (np.zeros((1, 3)), np.array([1.0]))
    with pytest.raises(ValueError, match="not inside"):
        s.bem_solvation(np.array([[3.0, 0.0, 0.0]]), np.array([1.0]), v, t)
    with pytest.raises(ValueError, match="not inside"):
        s.bem_solvation(*one, v, t[:, ::-1].copy())  # inward triangles
    with pytest.raises(ValueError, match="shape"):
        s.bem_solvation(*one, v, t[:, :2].copy())
    with pytest.raises(ValueError, match="negative"):
        s.bem_solvation(*one, v, -t)
    with pytest.raises(ValueError, match="does not exist"):
        s.bem_solvation(*one, v, t + len(v))
    with pytest.raises(ValueError, match="degenerate"):
        bad = t.copy()
        bad[0] = [0, 0, 1]
        s.bem_solvation(*one, v, bad)
