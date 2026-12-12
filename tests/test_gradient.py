"""Exact gradients of ΔG_polar (`Solver.polar_gradient`, ROADMAP 4.20)."""

import numpy as np
import pytest

import pbsolve

from conftest import synthetic_molecule

KW = dict(platform="CPU", grid_spacing=0.6, fadd=10.0, ionic_strength=0.15, pdie=2.0, tol=1e-12)


def test_polar_gradient_api():
    x, q, r = synthetic_molecule()
    s = pbsolve.Solver(**KW)
    g = s.polar_gradient(x, q, r)
    assert isinstance(g, pbsolve.PolarGradient) and isinstance(g.result, pbsolve.PolarResult)
    assert g.charges.shape == q.shape and np.isfinite(g.charges).all()
    assert g.pdie is None and g.sdie is None and g.positions is None and g.radii is None
    # The same energy as polar_solvation, bit for bit.
    e = s.polar_solvation(x, q, r)
    assert g.energy == e.energy == g.result.energy
    assert np.array_equal(g.result.atom_energies, e.atom_energies)
    assert "PolarGradient(energy=" in repr(g)
    d = s.polar_gradient(x, q, r, wrt=["dielectric_constants"])
    assert np.array_equal(d.charges, g.charges)
    assert d.pdie > 0 and d.sdie < 0  # a weaker contrast costs solvation energy
    with pytest.raises(ValueError, match="unknown wrt"):
        s.polar_gradient(x, q, r, wrt=["coords"])


def test_charge_derivatives_equal_central_differences():
    x, q, r = synthetic_molecule()
    for extra in (dict(), dict(bcfl="sdh", chgm="spl4", surface="spl2")):
        s = pbsolve.Solver(**KW, **extra)
        grid = s.make_grid(x, r)
        g = s.polar_gradient(x, q, r, grid=grid)
        for i in (0, 5, 11):  # 5 has radius 0
            h = 1e-3
            qp, qm = q.copy(), q.copy()
            qp[i] += h
            qm[i] -= h
            fd = (s.polar_solvation(x, qp, r, grid=grid).energy - s.polar_solvation(x, qm, r, grid=grid).energy) / (2 * h)
            assert g.charges[i] == pytest.approx(fd, abs=1e-7 * np.abs(g.charges).max()), (extra, i)
        # ΔG is quadratic in the charges.
        assert np.dot(q, g.charges) == pytest.approx(2 * g.energy, rel=1e-9)


def test_dielectric_derivatives_equal_central_differences():
    x, q, r = synthetic_molecule()
    for extra in (dict(), dict(interface="fractional", bcfl="mdh-fast"), dict(surface="spl4")):
        kw = {**KW, **extra}
        s = pbsolve.Solver(**kw)
        grid = s.make_grid(x, r)
        g = s.polar_gradient(x, q, r, grid=grid, wrt=("dielectric_constants",))
        for name in ("pdie", "sdie"):
            v = kw.get(name, 78.54)
            h = 1e-4 * v
            up = pbsolve.Solver(**{**kw, name: v + h}).polar_solvation(x, q, r, grid=grid).energy
            down = pbsolve.Solver(**{**kw, name: v - h}).polar_solvation(x, q, r, grid=grid).energy
            assert getattr(g, name) == pytest.approx((up - down) / (2 * h), rel=1e-6), (extra, name)


def test_map_derivatives_obey_euler_and_give_the_sdie_derivative():
    # Scaling every ε and κ̄² by s scales the solvated energy by 1/s (bcfl "zero",
    # through every level): Σ ε ∂G/∂ε + Σ κ̄² ∂G/∂κ̄² = −G_solvated. The layout is Solver.maps'.
    x, q, r = synthetic_molecule()
    for extra in (dict(), dict(surface="spl2"), dict(interface="fractional")):
        kw = {**KW, "bcfl": "zero", **extra}
        s = pbsolve.Solver(**kw)
        grid = s.make_grid(x, r)
        harmonic = "interface" in extra  # ε is not linear in sdie there
        wrt = ("maps",) if harmonic else ("maps", "dielectric_constants")
        g = s.polar_gradient(x, q, r, grid=grid, wrt=wrt)
        assert g.energy == s.polar_solvation(x, q, r, grid=grid).energy
        assert len(g.maps) == len(grid.levels)
        euler = dsdie = 0.0
        for level, m in enumerate(g.maps):
            ref = s.maps(x, q, r, grid=grid, level=level)
            for key in ("dims", "spacing", "origin"):
                assert m[key] == ref[key]
            for key in ("eps_x", "eps_y", "eps_z", "kappa_sq"):
                assert m[key].shape == ref[key].shape
                euler += np.sum(m[key] * ref[key])
            for key in ("eps_x", "eps_y", "eps_z"):  # ε = pdie + (sdie − pdie) H on these surfaces
                dsdie += np.sum(m[key] * (ref[key] - kw["pdie"]) / (78.54 - kw["pdie"]))
        kt = g.result.energy / g.result.energy_kt
        assert euler == pytest.approx(-g.result.solvated_kt * kt, rel=1e-11), extra
        if g.sdie is not None:
            assert dsdie == pytest.approx(g.sdie, rel=1e-11), extra
    # Any boundary condition and per-atom dielectrics; an unknown name lists "maps".
    s = pbsolve.Solver(**{**KW, "bcfl": "sdh"})
    m = s.polar_gradient(x, q, r, dielectrics=np.full(len(q), 3.0), wrt=["maps"]).maps
    assert np.isfinite(m[-1]["eps_x"]).all() and np.abs(m[-1]["kappa_sq"]).max() > 0
    with pytest.raises(ValueError, match="'radii' or 'maps'"):
        s.polar_gradient(x, q, r, wrt=["eps"])


def test_per_atom_dielectrics_give_charge_derivatives():
    x, q, r = synthetic_molecule()
    s = pbsolve.Solver(**{**KW, "ionic_strength": 0.0})
    eps = np.where(np.arange(len(q)) < 15, 2.0, 4.0)
    g = s.polar_gradient(x, q, r, dielectrics=eps)
    assert g.energy == s.polar_solvation(x, q, r, dielectrics=eps).energy
    assert np.dot(q, g.charges) == pytest.approx(2 * g.energy, rel=1e-9)
    with pytest.raises(ValueError, match="per-atom dielectrics"):
        s.polar_gradient(x, q, r, dielectrics=eps, wrt=("dielectric_constants",))


def test_unsupported_options_are_refused():
    x, q, r = synthetic_molecule()
    for bad, match in (
        (dict(equation="npbe"), "linearized"),
        (dict(coulomb="analytic"), "coulomb"),
        (dict(zmem=0.0), "membrane"),
    ):
        with pytest.raises(ValueError, match=match):
            pbsolve.Solver(**{**KW, **bad}).polar_gradient(x, q, r)
    r = np.where(r > 0, r, 1.1)  # gauss refuses charges of radius 0 outside its contour
    for bad, match in ((dict(surface="gauss"), "surface"), (dict(surface="harmonic"), "surface"), (dict(bcfl="sdh"), "sdh")):
        s = pbsolve.Solver(**{**KW, **bad})
        assert np.isfinite(s.polar_gradient(x, q, r).charges).all()
        with pytest.raises(ValueError, match=match):
            s.polar_gradient(x, q, r, wrt=("dielectric_constants",))


def test_position_and_radius_derivatives_equal_central_differences():
    x, q, r = synthetic_molecule()
    s = pbsolve.Solver(**KW, surface="spl2", chgm="spl2")
    grid = s.make_grid(x, r)
    g = s.polar_gradient(x, q, r, grid=grid, wrt=("positions", "radii"))
    assert g.positions.shape == (len(q), 3) and g.radii.shape == q.shape
    scale = np.abs(g.positions).max()

    def richardson(shifted, h=1e-4):
        central = lambda d: (shifted(d) - shifted(-d)) / (2 * d)  # noqa: E731
        return (4 * central(h / 2) - central(h)) / 3

    for i in (0, 5, 11):  # 5 has radius 0
        for axis in range(3):
            def moved(d):
                y = x.copy()
                y[i, axis] += d
                return s.polar_solvation(y, q, r, grid=grid).energy

            assert g.positions[i, axis] == pytest.approx(richardson(moved), abs=1e-7 * scale), (i, axis)

        def grown(d):
            rr = r.copy()
            rr[i] += d
            return s.polar_solvation(x, q, rr, grid=grid).energy

        if r[i] > 0:
            assert g.radii[i] == pytest.approx(richardson(grown), abs=1e-7 * scale), i


def test_on_one_grid_the_position_derivative_is_minus_the_force():
    x, q, r = synthetic_molecule()
    s = pbsolve.Solver(**{**KW, "bcfl": "zero"}, surface="spl2", chgm="spl2")
    g0 = s.make_grid(x, r)
    one = pbsolve.GridSpec(g0.center, g0.dims, g0.fine_length)
    g = s.polar_gradient(x, q, r, grid=one, wrt=("positions",))
    f = s.polar_forces(x, q, r, grid=one)
    assert np.abs(g.positions + f.forces).max() < 1e-9 * np.abs(f.forces).max()


def test_positions_and_radii_need_a_spline_surface():
    x, q, r = synthetic_molecule()
    for bad, match in ((dict(surface="mol"), "spl2"), (dict(surface="spl2", bcfl="sdh"), "mdh")):
        with pytest.raises(ValueError, match=match):
            pbsolve.Solver(**{**KW, **bad}).polar_gradient(x, q, r, wrt=("radii",))
