"""Type stubs for the compiled extension ``pbsolve._core``.

The docstrings here are the documentation of the compiled module: the
documentation site and editors read them from this file, ``help()`` reads the
same text from the extension (the ``///`` comments in
``crates/pbsolve-py/src/lib.rs``). ``tests/test_docstrings.py`` keeps the two
identical.
"""

from os import PathLike
from typing import Optional, Sequence

import numpy as np
import numpy.typing as npt

__version__: str
_CUDA_MAJOR: int

class ConvergenceError(RuntimeError):
    """The linear solver did not converge.

    Raised when a linear solve does not reach the relative residual ``tol``
    within ``max_iter`` iterations (see :class:`Solver`).
    """

class GridSpec:
    """Focusing grid, the equivalent of APBS ``mg-auto``.

    A coarse box solved with the analytic boundary condition and a fine box
    with the same centre and node counts; intermediate levels are added as
    APBS does when the spacing shrinks by more than a factor of 4 (see
    :attr:`levels`). :meth:`Solver.make_grid` builds one automatically; in
    MM-PBSA, build it once from the complex and reuse it for receptor and
    ligand.

    Parameters
    ----------
    center : sequence of 3 float
        Common centre of all levels in Å (APBS ``cgcent`` = ``fgcent``).
    dims : sequence of 3 int
        Nodes per axis, the same on every level (APBS ``dime``). ``8k+1``
        values suit the multigrid preconditioner.
    coarse_length : sequence of 3 float
        Edge lengths of the coarse box in Å (APBS ``cglen``).
    fine_length : sequence of 3 float, optional
        Edge lengths of the fine box in Å (APBS ``fglen``). Defaults to
        ``coarse_length``: a single grid without focusing.

    Raises
    ------
    ValueError
        If the lengths or node counts do not define valid grids.
    """

    def __init__(
        self,
        center: Sequence[float],
        dims: Sequence[int],
        coarse_length: Sequence[float],
        fine_length: Optional[Sequence[float]] = None,
    ) -> None: ...
    @property
    def center(self) -> list[float]:
        """Common centre of all levels in Å."""
    @property
    def dims(self) -> list[int]:
        """Nodes per axis on every level."""
    @property
    def coarse_length(self) -> list[float]:
        """Edge lengths of the coarse box in Å."""
    @property
    def fine_length(self) -> list[float]:
        """Edge lengths of the fine box in Å."""
    @property
    def fine_spacing(self) -> list[float]:
        """Node spacing of the fine grid in Å."""
    @property
    def is_focused(self) -> bool:
        """Whether the fine box is smaller than the coarse box."""
    @property
    def apbs_dims(self) -> Optional[list[int]]:
        """Node counts APBS would actually use.

        APBS silently resets a ``dime`` above 65 that is not ``32c+1`` to a
        smaller value. ``None`` if APBS would reject the grid.
        """
    @property
    def levels(self) -> list[dict[str, list[float] | list[int]]]:
        """Focusing levels, coarse first, exactly as APBS ``mg-auto`` sets them up.

        A list of dicts with ``dims``, ``spacing``, ``origin``, ``lengths``
        and ``center``.
        """
    def to_apbs(self) -> str:
        """Equivalent APBS ``mg-auto`` keywords, numbers in full precision.

        Raises
        ------
        ValueError
            If APBS would run a different grid (see :attr:`apbs_dims`).
        """

class PolarResult:
    """Result of a polar solvation calculation (:meth:`Solver.polar_solvation`).

    The per-solve lists (:attr:`iterations`, :attr:`residuals`,
    :attr:`preconditioners`, :attr:`levels`) hold the solvated state's levels
    (coarse first), with a membrane potential then those of its field, then
    the reference state's; with ``coulomb="analytic"`` there is no reference solve.
    """

    energy: float
    """Polar solvation free energy ΔG_polar in kcal/mol."""
    energy_kt: float
    """ΔG_polar in kT."""
    solvated_kt: float
    """Electrostatic energy ½Σqu of the solvated state in kT (with
    ``coulomb="analytic"``: :attr:`reference_kt` + :attr:`energy_kt`)."""
    reference_kt: float
    """Electrostatic energy ½Σqu of the reference state in kT (with
    ``coulomb="analytic"``: the Coulomb energy of the charges in ``pdie``,
    without self-energies)."""
    iterations: list[int]
    """CG iterations of each linear solve."""
    residuals: list[float]
    """Final relative residual of each linear solve."""
    preconditioners: list[str]
    """Preconditioner used by each linear solve ("multigrid-f32", "multigrid" or "jacobi")."""
    levels: list[int]
    """Multigrid levels of each linear solve (1 for Jacobi)."""
    timings: dict[str, float]
    """Wall time per stage in seconds (maps, boundary, assembly, setup, solve, energy and total)."""
    grid: GridSpec
    """The grid of the calculation."""
    platform: str
    """Platform the calculation ran on, "CPU" or "CUDA"."""
    atom_energies: Optional[npt.NDArray[np.float64]]
    """ΔG_polar of every atom in kcal/mol, shape (N,), each ½ q_i times
    the reaction field at the atom (the energy's charge weights); they
    sum to :attr:`energy`. ``None`` for ``equation="npbe"`` and
    ``"smpbe"`` with ions, whose energy is not a sum over the charges."""
    membrane_potential_energy: float
    """The charges' energy in the field of the membrane potential, Σ q_i
    φ_mp(r_i) in kcal/mol, included in :attr:`energy` (0 without a
    ``membrane_potential``)."""

class PolarForces:
    """Polar solvation free energy and the forces on the atoms (:meth:`Solver.polar_forces`).

    The forces are −dΔG_polar/dr of every atom in kcal/mol/Å, split as APBS
    ``calcforce comps`` splits them. Each part is the solvated state's minus
    the reference state's on the finest grid level.
    """

    energy: float
    """Polar solvation free energy ΔG_polar in kcal/mol."""
    forces: npt.NDArray[np.float64]
    """Total force on every atom in kcal/mol/Å, shape (N, 3) (qf + db + ib)."""
    qf: npt.NDArray[np.float64]
    """Charge–field part, shape (N, 3), the reaction field acting on the charges."""
    db: npt.NDArray[np.float64]
    """Dielectric-boundary part, shape (N, 3), the field's pressure on the
    smoothed dielectric boundary."""
    ib: npt.NDArray[np.float64]
    """Ionic-boundary part, shape (N, 3), the ions' osmotic pressure on the
    ion-accessibility boundary."""
    result: PolarResult
    """The energy calculation (iterations, timings, grid)."""

class PolarGradient:
    """Polar solvation free energy and its gradient (:meth:`Solver.polar_gradient`).

    The derivatives are exact for the discrete energy, through every focusing
    level and the outer boundary condition (adjoint method).
    """

    energy: float
    """Polar solvation free energy ΔG_polar in kcal/mol."""
    charges: npt.NDArray[np.float64]
    """dΔG_polar/dq of every atom in kcal/mol/e, shape (N,), uncharged atoms included."""
    pdie: Optional[float]
    """dΔG_polar/d pdie in kcal/mol (None unless ``wrt`` has "dielectric_constants")."""
    sdie: Optional[float]
    """dΔG_polar/d sdie in kcal/mol (None unless ``wrt`` has "dielectric_constants")."""
    positions: Optional[npt.NDArray[np.float64]]
    """dΔG_polar/dr of every atom in kcal/mol/Å, shape (N, 3), minus the force (None unless ``wrt`` has "positions")."""
    radii: Optional[npt.NDArray[np.float64]]
    """dΔG_polar/d radius of every atom in kcal/mol/Å, shape (N,) (None unless ``wrt`` has "radii")."""
    maps: Optional[list[dict[str, object]]]
    """dΔG_polar with respect to the solvated state's coefficient maps, one dict per focusing level,
    coarsest first, laid out as :meth:`Solver.maps`: ``eps_x``, ``eps_y``, ``eps_z`` in kcal/mol,
    ``kappa_sq`` in kcal/mol·Å², and the level's grid (None unless ``wrt`` has "maps")."""
    result: PolarResult
    """The energy calculation (iterations, timings, grid)."""

class BemResult:
    """Polar solvation free energy by the boundary-element method (:meth:`Solver.bem_solvation`)."""

    energy: float
    """Polar solvation free energy ΔG_polar in kcal/mol."""
    energy_kt: float
    """Polar solvation free energy ΔG_polar in kT."""
    iterations: int
    """GMRES iterations."""
    residual: float
    """Final relative residual of GMRES."""
    potential: npt.NDArray[np.float64]
    """Potential inside the surface at every triangle's centroid in kT/e, shape (K,)."""
    normal_derivative: npt.NDArray[np.float64]
    """Its normal derivative (outward) at every centroid in kT/e/Å, shape (K,)."""

class Solver:
    """Linearized Poisson–Boltzmann solver with APBS ``mg-auto`` style focusing.

    Lengths are in Å, charges in e, concentrations in mol/L, potentials in
    kT/e and energies in kcal/mol (attributes ending in ``_kt`` in kT). The
    keyword names follow APBS where it has one.

    Parameters
    ----------
    platform : str
        "auto" (CUDA when available, otherwise the CPU), "CPU" or "CUDA";
        case-insensitive.
    device : int
        CUDA device index.
    grid_spacing : float
        Largest fine-grid spacing in Å of automatic grids
        (:meth:`make_grid`).
    pdie : float
        Solute dielectric constant (APBS ``pdie``).
    sdie : float
        Solvent dielectric constant (APBS ``sdie``).
    temperature : float
        Temperature in K.
    ionic_strength : float
        Ionic strength of a 1:1 salt in mol/L (ions of charge +1 and -1 at
        that concentration). Ignored when ``ions`` is given.
    ion_radius : float
        Radius of both salt ions in Å; it defines the ion-accessibility
        surface (with "gauss", the ions' Born radius).
    ions : sequence of tuple, optional
        Mobile ion species as in APBS ``ion``, each a tuple ``(charge,
        concentration, radius)``: valence in e, concentration in mol/L,
        radius in Å. They must be electroneutral. Replaces
        ``ionic_strength`` and ``ion_radius``.
    srad : float
        Solvent probe radius in Å (APBS ``srad``).
    sdens : float
        Surface sphere density in points per Å² (APBS ``sdens``).
    surface : str
        Dielectric boundary (APBS ``srfm``): "mol" (solvent-excluded
        surface, as APBS ``srfm mol``), "vdw" (union of the atomic spheres),
        "harmonic" (molecular surface on the nodes with harmonic-mean face
        values; not APBS ``smol``), "spl2" or "spl4" (atomic spheres smoothed
        over ±``swin`` by a cubic or septic switch, as APBS ``srfm spl2`` and
        ``spl4``; smooth in the atom positions, as forces need) or "gauss"
        (no surface: ε from atomic Gaussian densities of width
        ``gauss_sigma`` times the radius, ions kept out by their Born
        energy; the reference state keeps this ε inside the
        ``gauss_contour``; not an APBS option).
    swin : float
        Half-width in Å of the switching window of the "spl2" and "spl4"
        surfaces (APBS ``swin``).
    gauss_sigma : float
        Width of an atom's Gaussian density relative to its radius
        ("gauss" only; Li et al. 2013 use 0.93 with ``pdie=4``).
    gauss_contour : float
        "gauss" only: the reference state keeps the Gaussian ε where it
        is at most this value and puts ``pdie`` beyond (Li et al. 2014).
    bcfl : str
        Boundary condition of the coarsest grid (APBS ``bcfl``): "mdh" (one
        Debye–Hückel sphere per atom), "mdh-fast" (the same sum interpolated
        on the box faces, error at most 1e-10 of the summed terms; not an
        APBS option), "sdh" (one sphere carrying the total charge) or "zero".
    cfac : float
        Automatic grids: the coarse box is ``cfac`` times the molecular
        extent, and at least the fine box (APBS ``psize``).
    fadd : float
        Automatic grids: the fine box is the molecular extent plus ``fadd``
        Å.
    tol : float
        Relative residual ‖r‖/‖b‖ at which a linear solve stops, in (0, 1).
    max_iter : int
        Largest number of iterations of a linear solve.
    dime_policy : str
        Node counts of automatic grids: "pbsolve" (``8k+1``) or "apbs"
        (``8k+1`` up to 65, ``32c+1`` above, which APBS runs unchanged). Use
        "apbs" to compare with APBS.
    preconditioner : str
        "multigrid-f32" (single-precision multigrid V-cycle inside the f64
        conjugate gradients), "multigrid" (the V-cycle in f64) or "jacobi".
        Energies of the multigrid variants agree to 1e-12 relative.
    chgm : str
        Assignment of the charges to the grid (APBS ``chgm``): "spl0"
        (trilinear, 2 nodes per axis), "spl2" (B-spline of order 3, 3 nodes)
        or "spl4" (B-spline of order 5, 5 nodes). The energy uses the same
        weights with "spl2" and trilinear weights otherwise, as APBS does.
    interface : str
        Dielectric of the grid faces the surface cuts, with ``surface`` "mol"
        or "vdw": "sharp" (``pdie`` or ``sdie`` by the side of the face's
        midpoint, as APBS) or "fractional" (harmonic average of ``pdie`` and
        ``sdie`` weighted by the lengths of the face's grid edge inside and
        outside the solute; close to second order on the analytic references,
        not an APBS option).
    coulomb : str
        How ΔG_polar removes the Coulomb potential of the charges, and with it
        the grid's self-energy: "grid" (solve a reference state with ε =
        ``pdie`` and no ions on the same grid and subtract it, as APBS) or
        "analytic" (reaction-field decomposition: subtract the analytic
        Coulomb potential near the solute and solve only for the reaction
        field, one solve instead of two; not an APBS option). Affects
        :meth:`polar_solvation` and the functions built on it, not
        :meth:`potential`.
    equation : str
        The Poisson–Boltzmann equation of the solvated state (APBS keyword):
        "lpbe" (linearized) or "npbe" (nonlinear: Boltzmann-distributed ions,
        solved by Newton's method; its energy is APBS' free-energy
        functional) or "smpbe" (nonlinear with ions of finite size: lattice-gas
        ions that each fill a cube of edge ``ion_size``; not available in APBS
        3.4.1). Without ions all three are the same.
    ion_size : float
        With ``equation="smpbe"``: edge of the lattice cell one ion fills, in
        Å (APBS ``smpbe vol``); all ions have this size.
    zmem : float, optional
        Adds an implicit membrane to the solvated state (APBS ``draw_membrane2``,
        APBSmem; APBS itself has no keyword for it): a slab normal to z from
        ``zmem`` to ``zmem + lmem`` in Å without ions, where every grid face
        that is not solute gets ``mdie``. Default: no membrane.
    lmem : float
        Thickness of the membrane in Å (APBS ``Lmem``).
    mdie : float
        Dielectric of a uniform membrane.
    membrane_profile : str or sequence of (float, float), optional
        A dielectric that varies with depth instead of ``mdie``: points (depth
        below the nearer membrane surface in Å, ε), the first at depth 0,
        interpolated by PCHIP and constant beyond the last. "greene2019" is the
        profile of Greene et al. (2019), from 80 at the surface to 1 at 20 Å
        depth and below.
    membrane_exclusion : (float, float)
        Radii in Å, at the bottom and at the top of the membrane, of a cone
        around the vertical axis through the grid's centre (shifted by half a
        spacing in x and y, as ``draw_membrane2``) that the membrane leaves out,
        for channel pores (APBS ``R_bottom``, ``R_top``).
    membrane_fill : bool
        Leave the water and ions in every part of a membrane plane that is not
        connected to the sides of the box, such as a pore the solute encloses.
    membrane_potential : float
        Membrane potential in mV (APBSmem ``memv``; not in APBS itself): the
        bath below the membrane (z < ``zmem``) is held at this potential, the
        bath above at 0, so for a cytoplasm below it is the resting potential
        V_in − V_out. The solvated state then also counts Σ q_i φ_mp(r_i), the
        charges' energy in the field of the polarised membrane, which is solved
        without them (Roux 1997); the capacitive energy ½CV² is left out. Needs
        a membrane, ions and ``equation="lpbe"``. Default 0: none.
    period : (float, float), optional
        Lateral period in Å along x and y (not in APBS): the solvated state
        becomes a periodic array of the solute, as in a membrane simulation box.
        The outermost grid spans one period and is periodic in x and y; its z
        faces take the periodic Debye–Hückel sum of the charges (zero with
        ``bcfl="zero"``). Finer grids focus as usual, and the reference state
        stays a single molecule. Needs ions, ``equation="lpbe"``,
        ``coulomb="grid"`` and a surface other than "gauss"; every atom with its
        radius and probe must stay clear of the period's edges. Default: no period.

    Raises
    ------
    ValueError
        If a parameter is invalid.
    RuntimeError
        If ``platform="CUDA"`` and CUDA is not available
        (:func:`cuda_info` gives the reason).

    Examples
    --------
    >>> solver = pbsolve.Solver(ionic_strength=0.15)
    >>> result = solver.polar_solvation(coords, charges, radii)
    >>> result.energy  # kcal/mol
    """

    def __init__(
        self,
        platform: str = "auto",
        device: int = 0,
        grid_spacing: float = 0.5,
        pdie: float = 1.0,
        sdie: float = 78.54,
        temperature: float = 298.15,
        ionic_strength: float = 0.0,
        ion_radius: float = 2.0,
        ions: Optional[Sequence[tuple[float, float, float]]] = None,
        srad: float = 1.4,
        sdens: float = 10.0,
        surface: str = "mol",
        bcfl: str = "mdh",
        cfac: float = 1.7,
        fadd: float = 20.0,
        tol: float = 1e-8,
        max_iter: int = 20000,
        dime_policy: str = "pbsolve",
        preconditioner: str = "multigrid-f32",
        chgm: str = "spl0",
        interface: str = "sharp",
        coulomb: str = "grid",
        equation: str = "lpbe",
        ion_size: float = 0.0,
        swin: float = 0.3,
        gauss_sigma: float = 0.93,
        gauss_contour: float = 20.0,
        zmem: Optional[float] = None,
        lmem: float = 40.0,
        mdie: float = 2.0,
        membrane_profile: Optional[str | Sequence[tuple[float, float]]] = None,
        membrane_exclusion: tuple[float, float] = (0.0, 0.0),
        membrane_fill: bool = False,
        membrane_potential: float = 0.0,
        period: Optional[tuple[float, float]] = None,
    ) -> None: ...
    @property
    def params(self) -> dict[str, object]:
        """All solver settings as a dict (APBS keyword names where they exist)."""
    @property
    def platform(self) -> str:
        """Platform the solver runs on, "CPU" or "CUDA"."""
    @property
    def device_name(self) -> str:
        """Name of the device the solver runs on."""
    @property
    def device(self) -> int:
        """Index of the CUDA device the solver was created for (``device``)."""
    @property
    def ionic_strength(self) -> float:
        """Ionic strength ½Σcz² of the mobile ions in mol/L."""
    def make_grid(self, coords: npt.ArrayLike, radii: npt.ArrayLike) -> GridSpec:
        """Automatic focusing grid for the given atoms, as APBS ``psize`` sizes it.

        The fine box is the extent of the atoms (radii included) plus
        ``fadd``, the coarse box ``cfac`` times the extent, and the node
        counts give a fine spacing of at most ``grid_spacing``. In MM-PBSA,
        build it once from the complex and reuse it for receptor and ligand.

        Parameters
        ----------
        coords : array_like, shape (N, 3)
            Atom positions in Å.
        radii : array_like, shape (N,)
            Atomic radii in Å.

        Returns
        -------
        GridSpec
        """
    def polar_solvation(
        self,
        coords: npt.ArrayLike,
        charges: npt.ArrayLike,
        radii: npt.ArrayLike,
        grid: Optional[GridSpec] = None,
        dielectrics: Optional[npt.ArrayLike] = None,
    ) -> PolarResult:
        """Polar solvation free energy ΔG_polar.

        Solves the solvated state (``sdie``, ions) and the reference state
        (``pdie`` everywhere, no ions) on the same grid; ΔG_polar is
        ½Σq(u_solvated − u_reference). With ``coulomb="analytic"`` it solves
        only for the reaction field u − G (G the Coulomb potential in
        ``pdie``) and ΔG_polar is ½Σq(u − G).

        Parameters
        ----------
        coords : array_like, shape (N, 3)
            Atom positions in Å.
        charges : array_like, shape (N,)
            Atomic charges in e.
        radii : array_like, shape (N,)
            Atomic radii in Å.
        grid : GridSpec, optional
            Grid of the calculation; by default :meth:`make_grid` of the atoms.
        dielectrics : array_like, shape (N,), optional
            Interior dielectric of every atom in place of ``pdie`` (multiple
            dielectrics as in DelPhi; not an APBS option): a face inside the
            molecular surface takes the value of the atom whose power cell
            contains it (smallest squared distance minus squared radius), and
            ``pdie`` is the reference state's dielectric outside the surface.
            Needs ``surface`` "mol" or "vdw", ``interface="sharp"`` and
            ``coulomb="grid"``; see :func:`pbsolve.residue_dielectrics`.

        Returns
        -------
        PolarResult

        Raises
        ------
        ValueError
            If the arrays do not match or a charge lies outside the grid.
        ConvergenceError
            If a linear solve does not converge.
        """
    def polar_forces(
        self,
        coords: npt.ArrayLike,
        charges: npt.ArrayLike,
        radii: npt.ArrayLike,
        grid: Optional[GridSpec] = None,
    ) -> PolarForces:
        """Polar solvation free energy ΔG_polar and the forces on the atoms.

        Computes :meth:`polar_solvation` and, from each state's finest grid level,
        the forces −dΔG_polar/dr as APBS ``calcforce`` does: the explicit derivative
        of the free energy at the converged potential (charge–field,
        dielectric-boundary and ionic-boundary parts). Like APBS it needs a surface
        that is smooth in the atom positions, ``surface="spl2"`` or ``"spl4"``.
        The coarser focusing levels and the boundary values do not contribute; on a
        single grid with ``bcfl="zero"`` the forces are the exact gradient of the
        discrete energy.

        Parameters
        ----------
        coords : array_like, shape (N, 3)
            Atom positions in Å.
        charges : array_like, shape (N,)
            Atomic charges in e.
        radii : array_like, shape (N,)
            Atomic radii in Å.
        grid : GridSpec, optional
            Grid of the calculation; by default :meth:`make_grid` of the atoms.

        Returns
        -------
        PolarForces

        Raises
        ------
        ValueError
            If the surface is not "spl2" or "spl4", ``coulomb`` is not "grid", the
            arrays do not match, or an atom lies too close to the edge of the
            finest grid.
        ConvergenceError
            If a linear solve does not converge.
        """
    def polar_gradient(
        self,
        coords: npt.ArrayLike,
        charges: npt.ArrayLike,
        radii: npt.ArrayLike,
        grid: Optional[GridSpec] = None,
        dielectrics: Optional[npt.ArrayLike] = None,
        wrt: Sequence[str] = (),
    ) -> PolarGradient:
        """Polar solvation free energy ΔG_polar and its exact gradient.

        Computes :meth:`polar_solvation` (the same energy, bit for bit) and the
        derivatives of ΔG_polar with respect to every atom's charge and, on
        request, to ``pdie`` and ``sdie``, to the atoms' positions and to their
        radii. They are exact for the discrete energy, through every focusing
        level and the outer boundary condition (adjoint method: one extra linear
        solve per grid level and state, about twice the cost of the energy).
        ``bcfl="mdh-fast"`` is differentiated as ``"mdh"``, which it reproduces to
        1e-10. On a single grid with ``bcfl="zero"`` the charge derivative is the
        reaction potential at the atom and the position derivative is minus
        :meth:`polar_forces`.

        Parameters
        ----------
        coords : array_like, shape (N, 3)
            Atom positions in Å.
        charges : array_like, shape (N,)
            Atomic charges in e.
        radii : array_like, shape (N,)
            Atomic radii in Å.
        grid : GridSpec, optional
            Grid of the calculation; by default :meth:`make_grid` of the atoms.
        dielectrics : array_like, shape (N,), optional
            Interior dielectric of every atom in place of ``pdie``, as in
            :meth:`polar_solvation`.
        wrt : sequence of str, optional
            What to differentiate besides the charges:

            * "dielectric_constants": ``pdie`` and ``sdie``; needs ``surface``
              "mol", "vdw", "spl2" or "spl4", no ``dielectrics`` and ``bcfl``
              "zero", "mdh" or "mdh-fast".
            * "positions": every atom's position (minus the force); needs
              ``surface`` "spl2" or "spl4" and ``bcfl`` "zero", "mdh" or
              "mdh-fast", and every atom's surface window inside the finest grid.
            * "radii": every atom's radius, with the same needs. Atoms of radius
              0 do not shape the surface; only the boundary condition sees their
              radius.
            * "maps": every value of the solvated state's coefficient maps (ε on
              every face, κ̄² on every node) on every focusing level, for any
              ``surface``, ``bcfl`` and ``dielectrics``: the sensitivity of the
              energy to the dielectric model. Memory: four arrays per level.

        Returns
        -------
        PolarGradient

        Raises
        ------
        ValueError
            For ``equation`` "npbe" or "smpbe" with ions, ``coulomb="analytic"``, a
            membrane or a lateral period; for an unknown name in ``wrt`` or one
            whose needs are not met; if the arrays do not match or a charge lies
            outside the grid.
        ConvergenceError
            If a linear solve does not converge.
        """
    def bem_solvation(
        self,
        coords: npt.ArrayLike,
        charges: npt.ArrayLike,
        vertices: npt.ArrayLike,
        triangles: npt.ArrayLike,
    ) -> BemResult:
        """Polar solvation free energy ΔG_polar by the boundary-element method.

        Solves the linearized Poisson–Boltzmann equation with unknowns only on a
        closed triangulated surface (no grid, exact far field): the derivative
        boundary integral equation of Juffer et al. (1991), the potential and its
        normal derivative constant on each triangle, collocated at its centroid,
        solved by GMRES. Uses ``pdie``, ``sdie``, the ions, ``temperature``,
        ``tol`` and ``max_iter``; the salt fills everything outside the surface
        (no ion-exclusion layer). Flat triangles make the energy first order in
        the triangle size (a Born ion: 2.8 % off with 1280 triangles, 1.3 % with
        5120). The cost grows as the square of the number of triangles.

        Parameters
        ----------
        coords : array_like, shape (N, 3)
            Charge positions in Å, inside the surface.
        charges : array_like, shape (N,)
            Charges in e.
        vertices : array_like, shape (M, 3)
            Surface vertices in Å.
        triangles : array_like of int, shape (K, 3)
            Vertex indices of each triangle, counter-clockwise seen from outside.

        Returns
        -------
        BemResult

        Raises
        ------
        ValueError
            If the arrays do not match, a triangle is degenerate or refers to a
            missing vertex, or a charge is not inside the surface (the surface's
            solid angle seen from it is not 4π: not closed or not outward).
        ConvergenceError
            If GMRES does not converge.
        """
    def polar_solvation_batch(
        self,
        frames: npt.ArrayLike,
        charges: npt.ArrayLike,
        radii: npt.ArrayLike,
        grid: Optional[GridSpec | Sequence[GridSpec]] = None,
        workers: Optional[int] = None,
        dielectrics: Optional[npt.ArrayLike] = None,
    ) -> npt.NDArray[np.float64]:
        """ΔG_polar in kcal/mol for every frame of a trajectory.

        The energies do not depend on ``workers`` and equal those of
        :meth:`polar_solvation` bit for bit.

        Parameters
        ----------
        frames : array_like, shape (F, N, 3)
            Atom positions of every frame in Å.
        charges : array_like, shape (N,)
            Atomic charges in e.
        radii : array_like, shape (N,)
            Atomic radii in Å.
        grid : GridSpec or sequence of GridSpec, optional
            One grid for all frames or one per frame; by default an automatic
            grid per frame.
        workers : int, optional
            Frames solved concurrently. Default: 2 on the CPU, 3 on CUDA; on
            CUDA no more than fit in the free GPU memory (see
            :meth:`batch_workers`).
        dielectrics : array_like, shape (N,), optional
            Interior dielectric of every atom, as for :meth:`polar_solvation`.

        Returns
        -------
        numpy.ndarray, shape (F,)
        """
    def polar_solvation_many(
        self,
        systems: Sequence[tuple[npt.ArrayLike, npt.ArrayLike, npt.ArrayLike]],
        grid: Optional[GridSpec | Sequence[GridSpec]] = None,
        workers: Optional[int] = None,
        dielectrics: Optional[Sequence[Optional[npt.ArrayLike]]] = None,
    ) -> list[PolarResult]:
        """ΔG_polar for several systems, several of them solved at once.

        The results are in input order and equal, bit for bit, those of
        :meth:`polar_solvation` called on each system in turn.

        Parameters
        ----------
        systems : sequence of tuple
            The systems, each a tuple ``(coords, charges, radii)`` as the
            arguments of :meth:`polar_solvation`.
        grid : GridSpec or sequence of GridSpec, optional
            One grid for all systems or one per system; by default an
            automatic grid per system.
        workers : int, optional
            Systems solved concurrently. Default: 2 on the CPU, 3 on CUDA; on
            CUDA no more than fit in the free GPU memory (see
            :meth:`batch_workers`).
        dielectrics : sequence, optional
            Per system an array of atom dielectrics or None, as for
            :meth:`polar_solvation`.

        Returns
        -------
        list of PolarResult
        """
    def batch_workers(
        self,
        grid: GridSpec | Sequence[GridSpec],
        workers: Optional[int] = None,
    ) -> int:
        """Number of calculations the batch methods run at once on ``grid``.

        This is the number :meth:`polar_solvation_many` and
        :meth:`polar_solvation_batch` use for a batch of at least that many
        systems: ``workers`` (default 2 on the CPU, 3 on CUDA), on CUDA
        limited to the calculations that fit in the GPU memory free now while
        1/20 of the device stays free. At least 1.

        Parameters
        ----------
        grid : GridSpec or sequence of GridSpec
            The grid of every calculation, or one per system.
        workers : int, optional
            Upper limit; the default as above.

        Returns
        -------
        int
        """
    def potential(
        self,
        coords: npt.ArrayLike,
        charges: npt.ArrayLike,
        radii: npt.ArrayLike,
        grid: Optional[GridSpec] = None,
        reference: bool = False,
        dielectrics: Optional[npt.ArrayLike] = None,
    ) -> tuple[npt.NDArray[np.float64], list[float], list[float], float]:
        """Electrostatic potential on the finest grid.

        Parameters
        ----------
        coords : array_like, shape (N, 3)
            Atom positions in Å.
        charges : array_like, shape (N,)
            Atomic charges in e.
        radii : array_like, shape (N,)
            Atomic radii in Å.
        grid : GridSpec, optional
            Grid of the calculation; by default :meth:`make_grid` of the atoms.
        reference : bool
            Solve the reference state (``pdie`` everywhere, no ions) instead
            of the solvated state.
        dielectrics : array_like, shape (N,), optional
            Interior dielectric of every atom, as for :meth:`polar_solvation`.

        Returns
        -------
        potential : numpy.ndarray, shape (nx, ny, nz)
            Potential in kT/e, C order (x is the first index).
        origin : list of 3 float
            Position of node (0, 0, 0) in Å.
        spacing : list of 3 float
            Node spacing in Å.
        energy_kt : float
            Electrostatic energy ½Σqu of that state in kT; for the solvated
            state of ``equation="npbe"`` with ions, APBS' free-energy functional.
        """
    def maps(
        self,
        coords: npt.ArrayLike,
        charges: npt.ArrayLike,
        radii: npt.ArrayLike,
        grid: Optional[GridSpec] = None,
        reference: bool = False,
        level: int = -1,
        dielectrics: Optional[npt.ArrayLike] = None,
    ) -> dict[str, object]:
        """Coefficient maps of one focusing level.

        The maps compare one to one with APBS ``write dielx``, ``diely``,
        ``dielz``, ``kappa`` and ``charge`` (APBS writes kappa as 0/1
        accessibility and the charge as a density in e/Å³).

        Parameters
        ----------
        coords : array_like, shape (N, 3)
            Atom positions in Å.
        charges : array_like, shape (N,)
            Atomic charges in e.
        radii : array_like, shape (N,)
            Atomic radii in Å.
        grid : GridSpec, optional
            Grid of the calculation; by default :meth:`make_grid` of the atoms.
        reference : bool
            Maps of the reference state instead of the solvated state.
        level : int
            Focusing level, counted from the coarsest (0); negative values
            count from the finest (-1).
        dielectrics : array_like, shape (N,), optional
            Interior dielectric of every atom, as for :meth:`polar_solvation`.

        Returns
        -------
        dict
            ``eps_x``, ``eps_y``, ``eps_z`` (ε on the faces i+½, j+½, k+½),
            ``kappa_sq`` (κ̄² in Å⁻², 0 where ions are excluded) and
            ``charge`` (e per node, trilinear spreading) as C-order
            (nx, ny, nz) arrays; the level's ``origin``, ``spacing``,
            ``dims``, ``lengths`` and ``center``; and the bulk
            ``kappa_bar_sq``.
        """
    def solve_maps(
        self,
        eps_x: npt.NDArray[np.float64],
        eps_y: npt.NDArray[np.float64],
        eps_z: npt.NDArray[np.float64],
        kappa_sq: npt.NDArray[np.float64],
        charge: npt.NDArray[np.float64],
        boundary: npt.NDArray[np.float64],
        origin: Sequence[float],
        spacing: Sequence[float],
    ) -> tuple[npt.NDArray[np.float64], int, float]:
        """Solve the PB equation (``equation``: linearized or nonlinear) with given coefficient maps.

        Feeding APBS' own maps here tests pbsolve's discretisation and linear
        solver in isolation ("map injection"). Temperature, tolerance,
        preconditioner and platform come from this solver. The arrays are
        C-order (nx, ny, nz), as :meth:`maps` returns them.

        Parameters
        ----------
        eps_x, eps_y, eps_z : numpy.ndarray
            Dielectric constant on the faces i+½, j+½, k+½.
        kappa_sq : numpy.ndarray
            κ̄² in Å⁻².
        charge : numpy.ndarray
            Charge per node in e.
        boundary : numpy.ndarray
            Potential in kT/e; only the boundary nodes are read.
        origin : sequence of 3 float
            Position of node (0, 0, 0) in Å.
        spacing : sequence of 3 float
            Node spacing in Å.

        Returns
        -------
        potential : numpy.ndarray, shape (nx, ny, nz)
            Potential in kT/e.
        iterations : int
            CG iterations.
        residual : float
            Final relative residual.
        """

def available_platforms() -> list[str]:
    """Platforms usable in this process, fastest first (e.g. ``["CUDA", "CPU"]``)."""

def cuda_info() -> dict[str, object]:
    """Build and runtime information about CUDA support.

    Returns
    -------
    dict
        ``compiled`` (built with CUDA support), ``cuda_major`` (CUDA major
        version of the build, 0 without CUDA), ``available``,
        ``device_count``, ``reason`` (why CUDA is unavailable, or ``None``),
        ``driver`` and ``nvrtc`` (versions as "major.minor", or ``None``) and
        ``nvrtc_library`` (the NVRTC library loaded).
    """

def sasa(
    coords: npt.ArrayLike,
    radii: npt.ArrayLike,
    probe: float = 1.4,
    n_points: int = 960,
    zmem: Optional[float] = None,
    lmem: float = 40.0,
    membrane_switch: float = 0.3,
) -> npt.NDArray[np.float64]:
    """Solvent-accessible surface area of each atom (Shrake–Rupley).

    Parameters
    ----------
    coords : array_like, shape (N, 3)
        Atom positions in Å.
    radii : array_like, shape (N,)
        Atomic radii in Å.
    probe : float
        Solvent probe radius in Å.
    n_points : int
        Test points per atom sphere.
    zmem : float, optional
        z of the lower surface of a membrane (Å). Each exposed point's share
        of the area is then weighted by the switch of GBSW (Im, Feig & Brooks
        2003): 0 inside the membrane farther than ``membrane_switch`` from its
        surfaces, 1 in the water beyond that, a smooth cubic between. None: no
        membrane.
    lmem : float
        Membrane thickness in Å.
    membrane_switch : float
        Half-width w of the switch in Å (0: a step at the surfaces). 0.3 is the
        value of Im et al. and CHARMM's default; CHARMM's membrane examples use 2.5.

    Returns
    -------
    numpy.ndarray, shape (N,)
        Area of each atom in Å².

    Raises
    ------
    ValueError
        If ``lmem`` is not positive or ``membrane_switch`` is negative.
    """

def _apolar_terms(
    coords: npt.ArrayLike,
    radii: npt.ArrayLike,
    epsilons: npt.ArrayLike,
    srad: float,
    sdens: float,
    dpos: float,
    grid: Sequence[float],
    bconc: float,
    water_radius: float,
    water_epsilon: float,
    area: bool,
    volume: bool,
    dispersion: bool,
) -> tuple[Optional[npt.NDArray[np.float64]], Optional[float], Optional[npt.NDArray[np.float64]]]: ...
def kt_kj_per_mol(temperature: float = 298.15) -> float:
    """k_B·T in kJ/mol (the unit APBS reports energies in)."""

def kt_kcal_per_mol(temperature: float = 298.15) -> float:
    """k_B·T in kcal/mol."""

def apbs_effective_dime(dime: int) -> Optional[int]:
    """The ``dime`` APBS actually uses for a requested value.

    APBS resets a ``dime`` above 65 that is not ``32c+1`` to a smaller value
    (121 becomes 97). ``None`` if APBS rejects the value.
    """

def bjerrum_length(temperature: float = 298.15) -> float:
    """Vacuum Bjerrum length e²/(4πε₀k_BT) in Å."""

def read_structure(
    path: str | PathLike[str], format: Optional[str] = None, include_dirs: Optional[Sequence[str]] = None
) -> dict[str, object]:
    """Read a structure, topology or coordinate file.

    :func:`pbsolve.io.load` builds a molecule from this; use it unless you
    need the raw arrays.

    Parameters
    ----------
    path : str or path-like
        The file.
    format : str, optional
        File format ("pdb", "pqr", "cif", "gro", "mol2", "prmtop", "psf",
        "gmxtop", "inpcrd", "netcdf", "mdcrd", "dcd", "xtc", "trr");
        detected from the extension by default.
    include_dirs : sequence of str, optional
        Extra directories searched for GROMACS ``#include`` files.

    Returns
    -------
    dict
        Per-atom lists and arrays (``names``, ``resnames``, ``resids``,
        ``icodes``, ``chains``, ``segids``, ``elements``, ``atom_types``,
        ``hetero``, ``charges``, ``radii``, ``masses``; NaN where the format
        has no value), ``bonds`` (B, 2), ``coords`` (F, N, 3) in Å,
        ``cells`` (F, 6), ``times`` (F,), ``format``, ``periodic`` and
        ``notes``.

    Raises
    ------
    OSError
        If the file cannot be read.
    ValueError
        If the file is malformed or the format unknown.
    """

class TrajectoryReader:
    """Streams the frames of a trajectory.

    Reads DCD, XTC, TRR, Amber NetCDF and mdcrd, and multi-model PDB, GRO
    and mmCIF files. Iterating yields ``(coords, cell, time, step)``:
    positions (N, 3) in Å, the unit cell (a, b, c in Å, α, β, γ in degrees)
    or ``None``, the time or ``None`` and the step or ``None``.

    Parameters
    ----------
    path : str or path-like
        The trajectory file.
    format : str, optional
        File format; detected from the extension by default.
    n_atoms : int, optional
        Atoms per frame; required for ASCII mdcrd, checked otherwise.
    mdcrd_box : bool, optional
        Whether mdcrd frames carry a box line; detected by default.

    Raises
    ------
    OSError
        If the file cannot be opened.
    ValueError
        If the file is malformed or the format unknown.
    """

    def __init__(
        self,
        path: str | PathLike[str],
        format: Optional[str] = None,
        n_atoms: Optional[int] = None,
        mdcrd_box: Optional[bool] = None,
    ) -> None: ...
    @property
    def n_atoms(self) -> Optional[int]:
        """Atoms per frame, if known before reading a frame."""
    @property
    def n_frames(self) -> Optional[int]:
        """Number of frames if known without reading the file (DCD, NetCDF, multi-model files)."""
    def __iter__(self) -> "TrajectoryReader": ...
    def __next__(
        self,
    ) -> tuple[npt.NDArray[np.float64], Optional[list[float]], Optional[float], Optional[int]]: ...

def icosphere(
    center: Sequence[float],
    radius: float,
    level: int,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.int64]]:
    """A sphere triangulated from an icosahedron.

    Every level splits each triangle in four (20·4^level triangles); the
    vertices lie on the sphere and the triangles are counter-clockwise seen
    from outside, as :meth:`Solver.bem_solvation` expects.

    Parameters
    ----------
    center : array_like, shape (3,)
        Centre in Å.
    radius : float
        Radius in Å.
    level : int
        Number of subdivisions.

    Returns
    -------
    vertices : numpy.ndarray, shape (M, 3)
        Vertex positions in Å.
    triangles : numpy.ndarray of int64, shape (K, 3)
        Vertex indices of each triangle.
    """

def read_pqr(
    path: str | PathLike[str],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Read a PQR file.

    Returns
    -------
    coords : numpy.ndarray, shape (N, 3)
        Atom positions in Å.
    charges : numpy.ndarray, shape (N,)
        Atomic charges in e.
    radii : numpy.ndarray, shape (N,)
        Atomic radii in Å.
    """
