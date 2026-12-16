# Changelog

## Unreleased

## 0.2.5 — 2026-12-16

### Added

- `scripts/binding_benchmark.py` gains the `eps2-spl2` and `eps2-spl4`
  protocols: the interior dielectric of 2 on the spline surfaces, which are
  the smooth surfaces the radius gradient is defined on. On the Open Force
  Field set they rank below the molecular surface — mean Pearson R 0.481 and
  0.488 against 0.602 for `eps2` — so smoothing the surface costs accuracy
  in binding, and the gradient is paid for.

## 0.2.4 — 2026-12-15

The program's name is written PBsolve, as on its logo.

### Changed

- README, user guide, tutorial text, validation record, roadmap and notices
  say "PBsolve" in running text, as does the title of the documentation
  site. The package, module, command, crates and repository keep their
  lower-case name: `pip install pbsolve`, `import pbsolve`, `pbsolve test`.
  No code has changed.

## 0.2.3 — 2026-12-12

Derivatives of the polar solvation energy with respect to the coefficient
maps.

### Added

- `Solver.polar_gradient(..., wrt=("maps",))` (ROADMAP 4.20): dΔG_polar/dε
  of every face and dΔG_polar/dκ̄² of every node of the solvated state's
  maps, on every focusing level, in `PolarGradient.maps` (one dict per
  level, laid out as `Solver.maps`). Any parameter that shapes the maps gets
  its derivative by the chain rule; works with every surface, boundary
  condition and per-atom dielectric. Checked against central differences
  (1e-9 for faces, 2e-7 for κ̄²) and Euler's relation (3e-15 on 1YCR); about
  2 % more time than the gradient alone.

## 0.2.2 — 2026-12-06

A boundary-element solver: polar solvation on a triangulated surface,
without a grid (ROADMAP 4.22, first stage).

### Added

- `Solver.bem_solvation` (ROADMAP 4.22, stage A): ΔG_polar by the
  boundary-element method on a closed triangulated surface, with no grid
  and an exact far field. Juffer's derivative boundary integral equation,
  the potential and its normal derivative constant on each triangle,
  collocated at the centroids and solved by GMRES; the result
  (`BemResult`) also holds both at every centroid. `pbsolve.icosphere`
  triangulates spheres. First order with flat triangles: a Kirkwood sphere
  is 3.7, 1.6 and 0.7 % off with 1280, 5120 and 20480 triangles, the error
  halving with each refinement. The cost grows as the square of the number
  of triangles; molecular surfaces and a treecode come next.

## 0.2.1 — 2026-11-30

pKa values of proteins from Poisson–Boltzmann electrostatics (ROADMAP 4.21).

### Added

- `pbsolve.pka` (ROADMAP 4.21): pKa values by the method of Bashford &
  Karplus. `site_energies` gives the intrinsic pKa of every titratable site
  and the site–site interactions from Poisson–Boltzmann (the reaction field
  from `polar_gradient`, Coulomb's law analytically), `titrate` the
  protonation of every site over pH (exact sum up to 14 sites, Monte Carlo
  beyond). `protein_sites` finds the sites of a protein structure with the
  PARSE charges of both states and measured model pKa values (Thurlkill et
  al. 2006; arginine Fitch et al. 2015); `protein_pka` does all three
  steps. `scripts/pka_benchmark.py` compares them with experiment: on 186
  measured pKa values of ten proteins (PKAD-2) the RMSE is 1.39 at pdie 20
  (1.62 at 8, 2.59 at 4), against 1.16 for the model pKa values alone and
  0.82 for PROPKA; histidines 0.75. One rigid structure overstates the
  interactions between surface charges; tautomers and ensembles are not
  done yet.
- `pbsolve.prep.prepare(neutral_nterm=, neutral_cterm=)`: neutral termini as
  pdb2pqr's `--neutraln` and `--neutralc` (PARSE only; byte-identical to
  pdb2pqr 3.8.0 on five proteins); `scripts/validate_prep.py --neutraln
  --neutralc` checks them.

## 0.2.0 — 2026-11-26

The second minor release, checked by CI on Linux, macOS and Windows: exact
gradients of ΔG_polar with PyTorch and JAX interfaces (ROADMAP 4.20). Since
0.1.0: wheels for every platform (0.1.1–0.1.2), the conda-forge recipe
(0.1.3–0.1.4), the cross-check of the Gaussian dielectric with pyDelPhi
(0.1.5), residue pairs of the polar term (0.1.6), the MM-PBSA benchmark
against experiment and the logo (0.1.7), and the gradients (0.1.8–0.1.9).

### Added

- `pbsolve.torch.polar_energy` and `pbsolve.jax.polar_energy` (ROADMAP 4.20,
  last stage): ΔG_polar as a differentiable PyTorch or JAX function of the
  charges, positions, radii and dielectric constants, with the exact
  derivatives of `polar_gradient` (`torch.autograd.Function`;
  `jax.custom_vjp` with `jax.pure_callback`, so it works under `jax.jit`,
  `jax.grad` and `jax.vmap`). PyTorch and JAX stay optional; nothing changes
  without them.

### Changed

- The GitHub release step keeps a release that already exists, so that CI
  can run again on a released tag to upload it to PyPI later
  (`docs/PACKAGING.md`).

## 0.1.9 — 2026-11-24

Exact derivatives of ΔG_polar with respect to the atoms' positions and radii
on the spline surfaces (ROADMAP 4.20, second stage).

### Added

- `Solver.polar_gradient` also differentiates with respect to every atom's
  position and radius on the spline surfaces (`surface="spl2"`, `"spl4"`;
  ROADMAP 4.20, second stage): `PolarGradient.positions` (minus the force)
  and `PolarGradient.radii`, exact through every focusing level and the
  `mdh` boundary, where `polar_forces` (as APBS) takes the finest level only.

### Changed

- `polar_gradient` selects the derivatives besides the charges with
  `wrt=("dielectric_constants", "positions", "radii")`; this replaces the
  `dielectric_constants=True` of 0.1.8.
- The boundary sums of the force code take two fields and also return the
  radius derivative; `polar_forces` is unchanged bit for bit.

## 0.1.8 — 2026-11-23

Exact gradients of ΔG_polar with respect to the charges and the dielectric
constants (ROADMAP 4.20, first stage) and a clearer logo.

### Added

- `Solver.polar_gradient` (ROADMAP 4.20, first stage): ΔG_polar with its
  exact derivatives with respect to every atom's charge and, with
  `dielectric_constants=True`, to `pdie` and `sdie`. They are exact for the
  discrete energy, through every focusing level and the outer boundary
  condition (adjoint method: one more linear solve per level and state,
  about twice the cost of the energy); the energy equals `polar_solvation`'s
  bit for bit. Result class `PolarGradient`.

### Documentation

- The logo draws the protein's ribbon cartoon and the ligand's rings in
  white; drawn dark on the coloured discs (0.1.7), they did not read in the
  documentation site's header and in its icon.

## 0.1.7 — 2026-11-23

MM-PBSA against experiment on the Open Force Field protein–ligand benchmark
(ROADMAP 4.19) and the new logo (R5).

### Validation

- MM-PBSA against experiment (ROADMAP 4.19): `scripts/binding_benchmark.py`
  runs single-structure MM-PBSA on 14 targets (359 ligands) of the Open Force
  Field protein–ligand benchmark and reports Pearson, Spearman and Kendall
  correlations with bootstrap intervals per target. The mean R is 0.60 at an
  interior dielectric of 2 after a restrained minimisation (0.28 on the
  poses as given); per-residue dielectrics give 0.59, the fractional
  interface 0.59, the Gaussian dielectric 0.48, the dispersion term 0.37.
  APBS 3.4.1 gives the same ΔΔG_polar on mcl1.

### Documentation

- The user guide recommends minimising docked poses and one grid per
  receptor when ranking a series of ligands.

- A new logo (ROADMAP R5) in the README, the documentation site's header and
  its icon: the protein and the ligand in their shells of ions and water,
  with the tagline "MMPBSA Analysis Suite".

- ROADMAP 4.16 is closed. The formula-based entropy estimate and PB-fitted
  residue dielectrics are not implemented; the ROADMAP says why.

## 0.1.6 — 2026-11-22

Residue pairs of the polar term (ROADMAP 4.15).

### Added

- Pairwise residue decomposition of the polar term (ROADMAP 4.15):
  - `residue_pair_terms` for one structure and `pbsa_pair_terms` for binding,
    from the command line `pbsolve mmpbsa --pairwise FILE`;
  - E[a, b] = ½ Σ_{i∈a} q_i φ_b(r_i). Rows sum to the per-residue shares and
    all entries to ΔG_polar;
  - the cost is one extra PB calculation per charged residue (its charges
    reversed).
- `ApolarEnergy.residue_terms`: the surface and dispersion terms of
  `apolar_energy` per residue.

## 0.1.5 — 2026-11-22

The Gaussian dielectric cross-checked against pyDelPhi (ROADMAP R4); the conda
recipe declares its command.

### Validation

- Cross-check of the Gaussian dielectric with pyDelPhi 0.2.0 (ROADMAP R4).
  `scripts/compare_pydelphi.py` runs it as a separate program on shared
  grids, and `tests/test_pydelphi.py` runs the check when it is installed.
  - Maps: every face equals pyDelPhi's once its definitions are applied —
    the Gaussian cutoff, the density floor 0.02, the 2 % smoothing and the
    contour on the density.
  - Energies: with those definitions, plus its Debye constant, boundary
    formula and CODATA 2006 constants, pbsolve reproduces pyDelPhi's
    energies to its last digit. pyDelPhi uses the Born penalty with
    pbsolve's sign.

### Packaging

- The conda recipe declares the `pbsolve` command
  (`build.python.entry_points`). pip's Windows launcher holds the build
  machine's Python path and did not start on Windows. With this change the
  staged-recipes CI passes on Linux (CPU, CUDA 12.9, 13), macOS and Windows
  for Python 3.11–3.14.

## 0.1.4 — 2026-11-22

The conda recipe in the v1 format; v0.1.0 submitted to conda-forge (ROADMAP R2).

### Packaging

- The conda recipe uses the v1 format (`recipe/recipe.yaml`, built by
  rattler-build), which conda-forge's staged-recipes asks for. `bld.bat` is
  now `build.bat`, and `meta.yaml` is gone.
- The recipe's three Linux builds (CPU, CUDA 12.9, CUDA 13.4) pass locally
  with staged-recipes' configs. `docs/PACKAGING.md` shows how to run them.

## 0.1.3 — 2026-11-22

The conda recipe builds with conda-forge's tooling (ROADMAP R2).

### Packaging

- The conda recipe builds (checked locally with conda-forge's pinning and
  linter: CPU, CUDA 12.9 and CUDA 13.4 variants). The CUDA variants add
  `compiler('cxx')`, which the `cuda-nvcc` activation needs, and a
  linter-safe `cuda_major`.
- The recipe tests run `pip check` and a fast pytest subset that needs only
  `tests/`. The maintainer is `Bio-Otto`, and the recipe links the
  documentation.
- `recipe/conda-forge.yml`: the feedstock's version bot follows GitHub
  releases, so only vX.Y.0 releases reach conda-forge.

## 0.1.2 — 2026-11-21

Wheels for Linux aarch64, Windows and macOS (ROADMAP R2); the logo on the
documentation header.

### Packaging

- Wheels for Linux aarch64 and Windows x86_64 (CUDA 12 support, as on
  Linux x86_64) and for macOS arm64 and x86_64 (CPU), one per CPython
  3.10–3.14. CI builds each on its own runner, checks that there is exactly
  one wheel per Python version, and installs it on a GPU-less runner of the
  same platform.
- The `cuda12` extra installs nothing on macOS (pip has no macOS NVRTC).

### Documentation

- The site's header shows the logo without its light background, with the
  name in white (`docs/_static/pbsolve-logo-header.svg`).

## 0.1.1 — 2026-11-21

Linux wheels for PyPI (ROADMAP R2); the first upload comes with v0.2.0.

### Packaging

- Linux wheels for PyPI: one `pbsolve` wheel per CPython version (3.10–3.14,
  x86_64, manylinux2014), built with CUDA 12 support. It runs on the CPU
  without a driver and on the GPU with CUDA 12 or 13 drivers.
  `pip install "pbsolve[cuda12]"` adds pip's NVRTC; the sdist builds
  everywhere else.
- CI (vX.Y.0 tags and on demand) builds the wheels in the manylinux
  container and tests them on a runner without a GPU. A release attaches
  the wheels and the sdist to its GitHub release and uploads them to PyPI
  once trusted publishing is enabled (`docs/PACKAGING.md`).
- PyPI project links: documentation and changelog.

## 0.1.0 — 2026-11-21

The first minor release: everything since 0.0.1, checked by CI on Linux,
macOS and Windows.

### Documentation

- The documentation site (https://pbsolve.readthedocs.io) uses the Wagtail
  theme (`sphinx-wagtail-theme` 6.6.0) with the pbsolve logo; the README
  links it, and every release vX.Y.0 keeps its own version (`stable` is the
  latest release, `latest` the main branch).
- Install instructions for a release: `pip install` from its GitHub tag,
  CPU or CUDA build (`MATURIN_PEP517_ARGS="--features cuda-12"`).

## 0.0.9 — 2026-11-21

### Added

- A membrane potential: `Solver(membrane_potential=V)` (mV; CLI
  `--membrane-potential`) holds the bath below an implicit membrane at V
  against the bath above (Roux 1997, as APBSmem). The field of the
  polarised membrane is solved without the charges, with the exact
  one-dimensional solution on the outer faces, and ΔG gains the charges'
  energy in it, Σ q φ_mp: `PolarResult.membrane_potential_energy`, also
  part of `energy` and `atom_energies`; `potential()` includes the field.
  Divided by eV it is the charge the field moves (gating charges). Needs
  ions and `equation="lpbe"`; works with every membrane option and
  `period`. Matches the exact uniform slab (V/2 in the middle to 2e-9 V).
- A non-polar term that knows the membrane: `sasa` and `nonpolar_energy`
  take `zmem`, `lmem` and `membrane_switch` and weight every exposed point
  of the surface by the membrane switch of GBSW (Im, Feig & Brooks 2003): 0
  inside the membrane, 1 in the water, smooth over ±0.3 Å. MM-PBSA takes it
  with `pbsa_solvation_frame(s)(nonpolar_membrane=(zmem, lmem))` and
  `pbsolve solvation/mmpbsa --nonpolar-membrane [--membrane-switch W]`.
  The default term is unchanged.
- `pbsolve solvation` reports `membrane_potential_kcal_mol` with
  `--membrane-potential`.

## 0.0.8 — 2026-11-19

### Added

- Uncertainty over correlated frames: `pbsolve.series_statistics(values)`
  gives the mean with the statistical inefficiency g (Chodera et al. 2007;
  equal to pymbar's), the correlation time, the effective number of frames,
  the corrected standard error SD·√(g/N), a Student-t interval, a
  block-averaging check (Flyvbjerg & Petersen 1989), `enough` (at least 20
  effective frames) and `frames_for(sem)`; `pbsolve.timeseries` adds
  `statistical_inefficiency`, `block_averages` and a moving-block
  `block_bootstrap`. `pbsolve mmpbsa` prints all of it for every term
  (`--target-sem`, default 0.5 kcal/mol), warns below 20 effective frames,
  and `--per-residue` gains `sem_solvation_correlated`; the existing
  summary lines are unchanged. For the binding energy of a 5 ns MDM2–p53
  simulation the corrected error is 5.3 times SD/√N.

### Documentation

- The pbsolve logo heads the README and the documentation site
  (`docs/_static/pbsolve-logo.svg`; its mark is the site's icon).

## 0.0.7 — 2026-11-18

### Added

- Periodic lateral boundaries: `Solver(period=(Lx, Ly))` makes the solvated
  state a periodic array of the solute in x and y, as in the box of a
  membrane simulation (not in APBS). The outermost grid spans one period
  and is periodic in x and y; its z faces take the `mdh` terms of all
  lateral images, summed as a Fourier series; finer grids focus as usual and
  the reference state stays one molecule. Operator, multigrid and the CUDA
  kernels wrap around the seam (CUDA equals the CPU bit for bit). A cell
  equals the limit of explicit supercells and the exact lattice sum of a
  charge in a membrane slab. Needs ions, `equation="lpbe"`,
  `coulomb="grid"`, `bcfl` `mdh` or `mdh-fast` and a surface other than
  `gauss`; atoms must stay clear of the cell's edges; no forces;
  `pbsolve.apbs` refuses it. Command line: `--period LX LY`. Results without
  a period are unchanged bit for bit.

### Fixed

- The GPU memory and retention tests (`pbsolve-cuda` `tests/memory.rs`,
  `tests/retention.rs`) compile again (`Job::atom_pdie`, added in 0.0.5).

### Documentation

- The membrane guide measures the edge effect of the automatic grid (2 % of
  ΔG_polar for the APBS helix example) and recommends a coarse box of about
  100 Å in x and y or a period.

## 0.0.6 — 2026-11-18

### Added

- Implicit membrane: `Solver(zmem=, lmem=, mdie=)` adds a slab normal to z
  without ions to the solvated state, by the rule of APBS' `draw_membrane2`
  (APBSmem): non-solute faces get the membrane's dielectric, nodes lose their
  ions, `membrane_exclusion=(r_bottom, r_top)` leaves a cone for channel
  pores. pbsolve's maps equal `draw_membrane2`'s node for node.
  `membrane_profile="greene2019"` (Greene et al. 2019) or (depth, ε) points
  give a dielectric that varies with depth (PCHIP); `membrane_fill=True`
  keeps pores the protein encloses as water. Command line: `--zmem`,
  `--lmem`, `--mdie`, `--membrane-profile`, `--membrane-exclusion`,
  `--membrane-fill`. A charge in the membrane agrees with the exact layered
  solution to 0.2 %. Not available with `gauss`, atom dielectrics,
  `coulomb="analytic"` or forces; `pbsolve.apbs` refuses it.

## 0.0.5 — 2026-11-15

### Added

- Interior dielectric per atom: `dielectrics=` on `Solver.polar_solvation`,
  the batch methods, `potential`, `maps`, `pbsa_solvation_frame(s)`,
  `OpenMMPBSA` and `estimate_error` (DelPhi-style multiple dielectrics; not
  an APBS option). A face inside the molecular surface takes the dielectric
  of the atom whose power cell contains it; the reference state keeps the
  interior and has `pdie` outside. `pbsolve.residue_dielectrics` gives one
  value to charged residues and another to the rest, and
  `pbsolve solvation`/`mmpbsa --residue-dielectric CHARGED NEUTRAL` use it.
  Equal values reproduce `pdie` bit for bit; one and two spheres with their
  own interiors converge to the exact solutions.
- `SolvationTerms.reference` and `PBSAFrame.delta_reference`: the
  receptor–ligand interaction in the reference state (Coulomb/`pdie` to
  0.03 % for 1YCR; with atom dielectrics the screened interaction that
  replaces the force field's Coulomb term). `as_dict()` and the
  `pbsolve mmpbsa` CSV have a `delta_reference` column.
- `two_sphere_energy(sphere_pdie=...)`: a dielectric for each sphere.

## 0.0.4 — 2026-11-15

### Added

- Interaction entropy: `pbsolve.interaction_entropy(energies)` returns −TΔS
  of binding from the fluctuations of the receptor–ligand interaction energy
  over the frames, both as the exponential average (IE, Duan, Liu & Zhang
  2016) and its second-order cumulant (C2), with σ, standard errors over
  blocks of frames and a `reliable` flag (σ ≤ 15 kJ/mol, Ekberg & Ryde 2021).
  `pbsolve.interaction_energy(...)` computes that energy (Coulomb plus
  Lorentz–Berthelot Lennard-Jones, e.g. with the parameters from
  `pbsolve.openmm_bridge`); it equals OpenMM to 1.7e-12 on ff14SB peptides.

## 0.0.3 — 2026-11-15

### Added

- Per-atom and per-residue decomposition: `PolarResult.atom_energies` (every
  atom's ½ q_i φ_rf(r_i), which sum to ΔG_polar), `SolvationTerms.atom_polar`
  and `atom_nonpolar`, `PBSAFrame.atom_terms()` and `residue_terms(labels)`
  for the binding terms, and `pbsolve mmpbsa --per-residue FILE`. The shares
  superpose exactly (single and pair solves) and agree with APBS
  `calcenergy comps` to 3e-8 with `bcfl zero` on 1YCR;
  `pbsolve apbs compare --atom-energies` compares them.

## 0.0.2 — 2026-11-15

### Added

- Geometric multigrid preconditioner for CG (new module `multigrid` in
  `pbsolve-core`; CPU and CUDA): per-axis vertex coarsening for any grid size,
  trilinear transfers, Galerkin coarse operators, Chebyshev smoothing, banded
  Cholesky on the coarsest level. It is the new default; CG iterations drop
  from 300–700 to ~10–20 and stay constant under grid refinement.
- `Solver(preconditioner="multigrid" | "jacobi")`, `--preconditioner` on the
  CLI, `PolarResult.preconditioners` and `PolarResult.levels`; the JSON output
  of `pbsolve solvation` reports both.
- `cargo run --release -p pbsolve-core --example multigrid`: Jacobi versus
  multigrid study (iterations, setup and solve time).
- `cuda_info()` reports `driver`, `nvrtc` and `nvrtc_library`, and
  `pbsolve test` prints them. New environment variables `PBSOLVE_NVRTC` (choose
  the NVRTC library) and `PBSOLVE_CUDA_CODE=ptx|cubin` (diagnostics).
  `CudaBackend::with_code`, `nvrtc_info()` and `driver_version()` in
  `pbsolve-cuda`.

- Concurrent calculations (module `batch` in `pbsolve-core`):
  - `Solver.polar_solvation_many(systems, grid=None, workers=None)` returns
    results in input order;
  - `workers` on `Solver.polar_solvation_batch`;
  - `pbsolve.pbsa_solvation_frames(...)` for several frames at once;
  - `pbsolve mmpbsa --workers`.

  On 1YCR, MM-PBSA frames/s rise by up to 1.4× on the CPU and 2.2× on the GPU,
  and results are identical, bit for bit, to sequential calls.
- `preconditioner="multigrid-f32"` (CLI `--preconditioner multigrid-f32`)
  runs the multigrid V-cycle in single precision inside the f64 CG, which
  then uses the flexible Polak–Ribière update. Energies agree with
  `multigrid` to ≤ 1e-12 relative, and iteration counts are equal.
- Single-precision twin in the `Backend` trait (`type Single`, `single()`,
  `demote`, `promote`) and a fused `dot2`; CPU and CUDA kernels are generic
  over `Real` (f64/f32). `CpuSingle`, `CudaSingle`.
  `cargo run -p pbsolve-cuda --example precision` measures device throughput.
- `bcfl="mdh-fast"` (`--bcfl mdh-fast`): the `mdh` boundary sum evaluated
  exactly at Chebyshev points of patches of the box faces and interpolated in
  between; error ≤ 1e-10 of the summed term magnitudes per patch, checked up
  to κ = 0.6 Å⁻¹. Energies agree with `mdh` to ≤ 1.1e-13. The boundary of
  5DK3 (20 179 atoms) takes 3.4 → 0.55 s, and a CUDA calculation 1.36× less.
  `mdh` stays the default and still follows APBS; APBS inputs written from
  `mdh-fast` use `mdh`.
- `examples/pbsolve_tutorial.ipynb`: a tutorial from installation to MM-PBSA
  and the comparison with APBS, stored with its outputs. A changelog at its
  top and a date under every section show what changed;
  `tests/test_tutorial.py` checks its structure and saved results and runs it
  when Jupyter is installed.
- Multigrid setup on any backend: `multigrid::Levels` (a hierarchy held by a
  backend, built by `Levels::build`), `MultigridPreconditioner::from_levels`,
  `Stencil27::from_coef`, and the `Backend` methods `galerkin`,
  `gershgorin_lmax`, `coarse_to_host`, `demote_operator` and
  `demote_coarse`. `Hierarchy::build` stays the host reference.
- Assembly on any backend: `surface::maps_on`, `solver::pcg_on`,
  `charge::spread_charges_sparse`, `StencilOperator::from_parts`,
  `StencilOperator::face_coefficients`, `multigrid::coarsest_dims`,
  `multigrid::hierarchy_fits` and `real::zeros_touched`, and the `Backend` methods
  `mark_maps`, `scatter`, `assemble_operator`, `source_rhs`,
  `operator_to_host`, `upload_owned` and `synchronize`. `mark_map`,
  `StencilOperator::new`, `spread_charges` and `assemble_rhs` stay the host
  references. `Levels::build` and `MultigridPreconditioner::from_levels` take
  the fine grid size and inverse diagonal instead of a host operator.
- Device memory planning: `solver::solve_device_bytes` (the backend memory a
  calculation holds at its peak, equal to the CUDA memory pool's peak to the
  byte), `batch::worker_device_bytes`, `batch::device_workers`,
  `batch::POOL_SLACK_BYTES` and `multigrid::coarse_dims` in `pbsolve-core`;
  `CudaBackend::memory_info`, `pool_peak`, `reset_pool_peak` and `PoolPeak`
  in `pbsolve-cuda`; `Solver.batch_workers(grid, workers=None)` in Python.
- Reading values from the backend: `Backend::gather` (the values at a list
  of nodes; the default downloads the vector) and `backend::check_gather`,
  `grid::NodeSet`, `Grid::interpolate_with`, `Grid::boundary_position`, and
  `boundary::{analytic_boundary_values, focus_boundary_values, focus_nodes}`
  (boundary values on the boundary nodes only, in `boundary_indices` order).
- Memory retention on the backend: `Backend::retain_memory` and
  `release_memory` (no-ops by default) and `backend::MemoryHold`;
  `CudaBackend::pool_usage` and `pool_release_threshold` in `pbsolve-cuda`.
- `Backend::runs_on_device` (false by default, true for CUDA): whether the
  kernels leave the host's threads idle, so that the pipeline can do host
  work in the background.
- `PolarResult.timings` gives the seconds spent per stage: maps, boundary,
  assembly, setup, solve and energy. `SolveStats` gains `setup_seconds` and
  `solve_seconds`; `PolarSolvation` and `FieldSolution` gain `timings`.
- Documentation site (not published yet): Sphinx with MyST and furo, built
  from the existing pages (`docs/*.md`, `CHANGELOG.md`, the README), the
  tutorial notebook with its stored outputs, and an API reference read from
  the sources and `_core.pyi` (nothing is executed). Configuration for Read
  the Docs (`.readthedocs.yaml`) and a GitHub Actions workflow that builds it
  with warnings as errors and can publish it to GitHub Pages.
- Docstrings for every public class, function, property and attribute,
  with NumPy-style Parameters, Returns and Raises sections where there are
  any (units, defaults, APBS keyword equivalents). The stubs (`_core.pyi`,
  read by the documentation site and editors) and `help()` on the compiled
  module show the same text; `tests/test_docstrings.py` keeps them
  identical and the stubs complete.
- User guide on the documentation site (`docs/guide`): physical model, grids
  and focusing, linear solver, CPU and GPU, trajectories and MM-PBSA, input
  files and structure preparation, command line, comparison with APBS. Its
  Python examples run in the test suite (`tests/test_guide.py`), which also
  checks the command-line page against the options of every command.
- Comparison with APBS 3.4.1 on three larger proteins: 1HPV (3 137 atoms,
  three settings), 1TII (10 862) and 5DK3 (20 179 atoms, 193×321×321 grid).
  Maps are identical, ΔG_polar agrees to ≤ 4e-6 in APBS units and ΔΔG_polar
  of binding to ≤ 0.042 kcal/mol. With `bcfl zero` everything agrees to
  ~1e-10, so the remainder is APBS' boundary constants (`docs/VALIDATION.md`).
  The test suite now also compares the 1YCR complex with APBS.
- `pbsolve.analytic.kirkwood_energy`: the exact polar solvation energy of
  point charges anywhere inside a dielectric sphere, with or without salt
  beyond a Stern layer [Kirkwood 1934], in pbsolve's constants and model.
  `scripts/validate_analytic.py` reports the error against it and the Born
  ion at several spacings, averaged over grid placements, and the observed
  convergence order: 1.09–1.18, from about 2.3–2.9 % at 0.5 Å to 0.8–1.0 %
  at 0.2 Å (`docs/VALIDATION.md`).
- `pbsolve.estimate_error` and `pbsolve solvation --placements N
  [--extrapolate SPACING]`: ΔG_polar (or, with `parts`, the association
  energy) averaged over random placements of the grid. Reports the
  placements' standard deviation and the standard error of the mean, and
  with two spacings extrapolates to zero spacing. From 0.35 and 0.25 Å the
  extrapolation is within 0.3 % on the analytic references. For 1YCR it
  shows a spacing error of ~3 % in ΔG_polar and ~6 kcal/mol in ΔΔG_polar at
  0.25 Å (`docs/VALIDATION.md`).
- `Solver(interface="fractional")`, `--interface`: faces cut by the `mol` or
  `vdw` surface get the harmonic average of `pdie` and `sdie` weighted by the
  exact lengths of their grid edge inside and outside the solute. Energies
  become close to second order: errors on the analytic references fall from
  2.3–4.7 % to 0.1–0.7 % at 0.5 Å, and for 1YCR the placement spread shrinks
  5–10 times and the ΔΔG_polar bias at 0.5 Å from +13 to +2.7 kcal/mol.
  Opt-in: the default `"sharp"` (as APBS) is bit-identical to before
  (`docs/VALIDATION.md`).
- `Solver(equation="npbe")`, `--equation`: the nonlinear Poisson–Boltzmann
  equation, as APBS `npbe`. An inexact Newton iteration from the linearized
  solution reuses the linear multigrid solver. The energy is APBS'
  free-energy functional, including the coarser focusing levels' outer terms.
  The solvated energies agree with APBS 3.4.1 to ≤ 2.3e-9 in APBS units (1YCR,
  −8/−20/−30 e test systems, 1:1 and 2:1 salts). `pbsolve apbs compare/run`
  now handle `npbe`; `solve_maps` and `potential` follow the equation. A
  calculation costs 1.3–1.4× a linear one on the CPU and 1.7–1.9× on CUDA.
  The Newton iteration runs on the device (new backend operations
  `boltzmann_slope` and `boltzmann_residual`), from a start damped where
  |u| > 1. The default `"lpbe"` is bit-identical to before
  (`docs/VALIDATION.md`).
- `Solver(equation="smpbe", ion_size=a)`, `--equation smpbe --ion-size`:
  the size-modified (lattice-gas) PB equation, with ions that each fill a
  cube of edge a, all of one size. APBS 3.4.1 disables its `smpbe`. It
  matches the exact planar double layer (orders 2.6–3.8), the a³ law of the
  entropic cost [Silalahi et al. 2010], and saturates counterions at one per
  cell where point ions would reach 84 M. It costs about as much as `npbe`,
  which stays bit-identical (`docs/VALIDATION.md`).
- `Solver(surface="spl2" | "spl4", swin=0.3)`, `--surface spl2|spl4 --swin`:
  APBS' spline surfaces (`srfm spl2`, `spl4`), smooth in the atom positions;
  the maps equal APBS' to the 7 digits of its DX files. `pbsolve.apbs`
  writes and reads them.
- `Solver.polar_forces(coords, charges, radii)` and `pbsolve.PolarForces`:
  ΔG_polar and the force on every atom (kcal/mol/Å) with its charge–field,
  dielectric-boundary and ionic-boundary parts, as APBS `calcforce comps`
  (spline surfaces; `lpbe`, `npbe` and `smpbe`). On one grid with
  `bcfl="zero"` they are the exact gradient of the energy (to 4e-9); they
  agree with APBS 3.4.1 to ≤ 4e-7 of the largest force and with Kirkwood's
  force on a charge in a sphere to 0.08 %. `pbsolve apbs compare --forces`
  compares them with APBS (`docs/VALIDATION.md`).
- `Solver(surface="gauss", gauss_sigma=0.93, gauss_contour=20.0)`,
  `--surface gauss --gauss-sigma --gauss-contour`: the Gaussian dielectric
  (Li et al. 2013; not an APBS option). ε is graded from `pdie` to `sdie` by
  a molecular density of atomic Gaussians, and the ions pay a Born penalty
  (Jia et al. 2017). The reference state keeps the Gaussian ε up to the
  contour (Li et al. 2014); a homogeneous reference would leave the charges'
  grid self-energies uncancelled. One Gaussian atom agrees with its exact
  radial solution to 1–3 % at 0.5 Å; ΔΔG_polar of 1YCR changes by less than
  3 kcal/mol between 0.5 and 0.25 Å. Not with `npbe`, `coulomb="analytic"`
  or forces (`docs/VALIDATION.md`).
- `pbsolve.apolar_energy(coords, radii, epsilons)` and `pbsolve.ApolarEnergy`:
  the non-polar solvation energy of APBS `apolar` (Wagoner & Baker 2006),
  γ·SASA + p·SAV + the WCA dispersion integral, with every part per atom.
  It equals APBS' alkane examples to every printed digit and APBS 3.4.1 on a
  1670-atom protein to 1e-13, 17 times faster. `pbsolve.apbs.read_parm`
  reads APBS parameter files, `pbsolve.apbs.apolar_energy` runs APBS on the
  same input, and `pbsolve.openmm_bridge.lennard_jones_from_system` takes the
  Lennard-Jones radii and well depths from an OpenMM system.
- `batch::calculation_device_bytes`: the device memory of a calculation
  with its settings (the nonlinear equation needs 4 more vectors); used to
  reserve memory and to size batch workers.
- `Solver(coulomb="analytic")`, `--coulomb`: reaction-field decomposition.
  The analytic Coulomb potential of the charges is subtracted near the
  solute, and ΔG_polar comes from one solve per focusing level, without a
  reference state or grid self-energy. With the fractional interface the
  placement spread halves, and 1YCR's ΔG_polar error at 0.5 Å falls from
  10 to 6 kcal/mol, with the same zero-spacing limit. The CPU needs 0.6
  times the time. On CUDA it is 7–20 % faster for 1YCR and slower for very
  large proteins (direct Coulomb sum). Opt-in: the default `"grid"` (as
  APBS) is bit-identical to before (`docs/VALIDATION.md`).
- `Solver(chgm="spl2" | "spl4")`, `--chgm`: B-spline charge assignment as
  APBS `chgm spl2` and `spl4` (orders 3 and 5, 3 and 5 nodes per axis), with
  APBS' energy rule. The default `spl0` (trilinear) is unchanged. pbsolve's
  maps and energies agree with APBS 3.4.1 as for `spl0`, and
  `pbsolve apbs run` now accepts inputs that set them. They hardly change
  ΔG_polar or its dependence on the grid placement (`docs/VALIDATION.md`).
- `pbsolve.analytic.two_sphere_energy`: the same for charges in two spheres,
  from a converged multipole solution. The association energy of two spheres
  computed on one grid, as in MM-PBSA, agrees with it to 0.002 kcal/mol with
  `surface="vdw"`. With the default `mol` surface, APBS' sampled probe
  positions add 0.011–0.019 kcal/mol.

### Changed

- The default preconditioner is now `multigrid-f32` (Rust
  `Preconditioner::DEFAULT`, `PbParams`, `SolverOptions`, the Python `Solver`
  and the CLI). Default energies change by ≤ 4.2e-13 relative with identical
  iteration counts (Born ion and four proteins up to 20 179 atoms, 14
  parameter variants, CPU and CUDA; `docs/VALIDATION.md`), and full protein
  calculations are 1.4–1.7× faster on the CPU. `preconditioner="multigrid"`
  reproduces the previous default bit for bit.
- `pbsolve apbs compare` and `pbsolve apbs run` accept `--preconditioner`
  (`run_input(..., preconditioner=...)`).

- Faster host stages with bit-identical results:
  - the molecular surface is built once per focusing sequence;
  - node maps are filled in parallel;
  - `mdh` hoists atom factors and interleaves four boundary nodes;
  - the CPU backend's host transfers run in parallel.

  Gains: 1.06–1.26× per calculation on the CPU and 1.03–1.19× on CUDA.
  Energies, iterations, maps and potentials are identical bit for bit.
- The CUDA backend builds the multigrid hierarchy on the GPU: Galerkin
  operators, inverse diagonals, Gershgorin bounds and the f32 copies used by
  `multigrid-f32` are computed in device memory in the host's operation
  order. Results are identical bit for bit. On a shared RTX 2080 SUPER the
  setup stage is 2.2–3.1× faster and a calculation 1.2–1.3× faster (5DK3:
  13.5 → 10.5 s). The CPU path is unchanged.
- The CUDA backend also builds the dielectric and ion maps, the operator, the
  charges on the grid and the right-hand side in device memory; the host
  operator is no longer built or uploaded. Results are identical bit for bit.
  A calculation is 1.23–1.32× faster on a shared RTX 2080 SUPER (5DK3:
  10.3 → 8.4 s). The CPU runs the same pipeline through the CPU backend and
  is unchanged in speed.

- `polar_solvation` (and everything built on it: batches, MM-PBSA) no
  longer copies potentials from the backend. Each focusing level reads the
  coarser solution only at the nodes its boundary interpolates, and the
  energy reads the finest solution only at the charged nodes, with the same
  arithmetic as before. Results are identical bit for bit. A CUDA
  calculation is 1.06–1.10× faster on a shared RTX 2080 SUPER (5DK3:
  8.9 → 8.2 s) and its process needs 0.5 GB less host memory; the CPU gains
  1–2 %. Boundary values are kept on the boundary nodes only.
  `timings["energy"]` now includes reading the potential at the charges, and
  `timings["solve"]` no longer includes a download. `Solver.potential` and
  `solve_maps` still return the whole finest potential.
- On CUDA a calculation (`polar_solvation`, `solve_focused`, and so batches
  and MM-PBSA) keeps the GPU memory it frees between focusing levels and
  returns it to the driver when it ends, also on an error. Before, the
  device's memory pool returned the solver's buffers after every level and
  reserved them again for the next one (51 ms per level for 5DK3). While a
  calculation runs, the pool's release threshold is raised by what
  `batch::device_workers` sets aside for it; concurrent calculations add up,
  and the previous threshold is restored afterwards. An idle process holds no
  more GPU memory than before. Results are identical bit for bit. The solve
  stage is 1.05–1.10× faster, and a calculation 1.03–1.08× faster where the
  GPU stages dominate (5DK3 with `sdh`: 4.07 → 3.88 s); with `mdh` the saving
  (~0.2 s for 5DK3) is small next to the host boundary. `timings["solve"]` no
  longer includes releasing GPU memory; the single release at the end of a
  calculation (0.05 s for 5DK3) belongs to no stage.
- The exact `mdh` boundary sums (also the points `mdh-fast` sums exactly)
  run on AVX2 where the CPU has it: the same code with four boundary nodes in
  the lanes of a 256-bit register. Results are identical bit for bit. On the
  CPU the boundary stage is 1.18–1.24× faster (5DK3: 3.54 → 2.91 s).
- `polar_solvation` solves the reference state first. On CUDA the host
  builds the solvated state's molecular surface and outermost boundary while
  the reference state is solved on the GPU, in a thread pool of its own.
  The states are independent, so results are identical bit for bit. A CUDA
  calculation is 1.21–1.25× faster with `mdh` (5DK3: 6.60 → 5.28 s),
  1.15–1.16× with `mdh-fast` and 1.08–1.10× with `sdh`. MM-PBSA batches
  are 1.16× faster on one CUDA worker, and the same within noise on three.
  On CUDA, `timings["boundary"]` and `timings["maps"]` count only the wait for
  the background work.
- On CUDA the outermost level of the solvated state (and of `solve_focused`)
  assembles its maps and operator and sets up its multigrid while its
  boundary is still being built in the background. It waits for the boundary
  only when the right-hand side needs it. Results are identical bit for bit.
  A calculation with `mdh` is 1.05–1.06× faster (5DK3: 5.42 → 5.10 s, median
  of 15), and `Solver.potential` 1.03–1.04×. `timings["boundary"]` now counts
  the wait at that point, and `timings["maps"]` the wait for the surface.
- The multigrid smoother runs each of its steps (the residual and the first
  and later Chebyshev updates) as one pass on the CPU and one kernel on CUDA,
  instead of up to four separate operations; the new `Backend` methods
  `residual`, `chebyshev_first` and `chebyshev_next` default to those
  operations. Results are identical bit for bit. A calculation is 1.17–1.25×
  faster on the CPU; on CUDA the solve stage is 1.17–1.26× faster and a
  calculation 1.05–1.11× (measured on a shared GPU).
- The conjugate-gradient iteration makes fewer passes over memory. One pass
  updates x and r, computes ‖r‖² (and rᵀz) and rounds r for the f32 V-cycle;
  another widens the V-cycle's result while computing rᵀz. On the CPU, A p and
  pᵀAp are one pass as well. The new `Backend` methods `cg_update`,
  `promote_dot` and `apply_dot` default to the separate operations, and
  `backend::Stepwise` runs any backend with those defaults (the tests'
  reference). Results are identical bit for bit. A calculation is
  1.03–1.07× faster on the CPU (1.13× with `jacobi`). On CUDA the CG vector
  kernels take 10 % less time, 2–4 % of the solve stage (measured on a
  shared GPU).

### Fixed

- `coulomb="analytic"` with a spline surface assumed ε = `pdie` on every face
  between nodes more than one spacing inside an atom, which the switching
  window reaches when `swin` exceeds about the spacing (from h ≈ 0.2 Å with
  the default 0.3 Å). A charge at the centre of a 3 Å sphere with `swin=1`
  gave −50.3 instead of −75.3 kcal/mol at h = 0.25 Å. The region where the
  decomposition takes ε = `pdie` now shrinks by the window; the result
  agrees with `coulomb="grid"` and with the exact radial integral.
- Batches on CUDA (`polar_solvation_many`, `polar_solvation_batch`,
  `pbsa_solvation_frames`, `pbsolve mmpbsa`) ran three calculations at once
  whatever their size, and large grids ran out of GPU memory (three 5DK3
  calculations on an 8 GB card). They now run at most as many workers as fit
  in the free device memory, also when `workers` is given; small grids keep
  three. Results do not depend on the number of workers, bit for bit.
- The CUDA platform failed with `CUDA_ERROR_UNSUPPORTED_PTX_VERSION` when the
  NVRTC in use was newer than the driver. It also picked a system toolkit's
  NVRTC over the environment's, because cudarc tried the unversioned
  `libnvrtc.so` first. pbsolve now loads NVRTC itself by the versioned name of
  its CUDA major and compiles the kernels to a CUBIN for the device.
- A pip-installed NVRTC (`nvidia-cuda-nvrtc-cu12`, `nvidia-cuda-nvrtc` 13)
  was never found; the preload now searches `site-packages/nvidia/`.
- The binding verdict of `pbsolve apbs compare` (`BindingReport.passed`)
  checked the raw ΔΔG_polar difference, which includes APBS' constant factor
  (ΔΔG × 1.2e-5). Above ~4000 kcal/mol it reported FAIL even for exact
  agreement. It now checks the difference in APBS units, like the rest of
  the report.

### Changed

- `Backend` trait: `precondition` replaced by `scale`; new `prepare_coarse`,
  `apply_coarse`, `restrict`, `prolong_add`, `axpby`, `copy`, `read`, `write`.
  `SolverOptions` and `PbParams` gain `preconditioner`; `SolveStats` gains
  `preconditioner` and `levels`.
- Energies change only within the solver tolerance (≤ 3e-8 relative on the
  tested systems); `preconditioner="jacobi"` reproduces v0.0.1 bit for bit.
- The CPU and CUDA kernels were rewritten generically. The f64 results are
  bit-identical to before (checked on 1YCR on both platforms). CUDA kernel
  names gained an `_f64`/`_f32` suffix.
- Each CUDA backend runs on a stream of its own instead of the legacy default
  stream, so several backends can work concurrently. Results are unchanged.
- `pbsa_solvation_frame` is now `pbsa_solvation_frames` with one frame and
  gives the same results as before.

## 0.0.1 — 2026-11-03 (first preview)

### Solver

- Linearized Poisson–Boltzmann equation on finite-difference grids (7-point
  stencil, Jacobi-preconditioned CG) with multi-level focusing and automatic
  grid sizing.
- Dielectric models `mol` (solvent-excluded surface), `vdw` and `harmonic`;
  mobile ions with an ion-exclusion surface.
- Boundary conditions `mdh` (Debye–Hückel spheres), `sdh` (multipole) and `zero`.
- CPU (rayon) and CUDA (cudarc + NVRTC, loaded at runtime) backends behind one
  `Backend` trait; deterministic reductions.
- Python API: `Solver`, `GridSpec`, batch trajectories, potential maps (OpenDX),
  `Solver.maps()` / `Solver.solve_maps()`, unit helpers.
- MM-PBSA helpers (polar + non-polar terms on a shared grid) and an OpenMM bridge.

### Input files

- Crate `pbsolve-io` (no dependencies) and module `pbsolve.io`: PDB
  (multi-model), PQR, mmCIF, GRO, mol2, Amber prmtop/inpcrd/rst7/ncrst,
  CHARMM/NAMD PSF, GROMACS top/itp, and trajectories DCD, XTC, TRR, Amber
  NetCDF and mdcrd.
- `pbsolve.io.load` / `Molecule` (selections, `strip_solvent`, radius schemes,
  `write_pqr`), `pbsolve.io.frames`, `TrajectoryReader`, `read_structure`.

### Structure preparation

- Module `pbsolve.prep` and `pbsolve prep`: hydrogens, termini, heavy-atom
  repair, debumping, hydrogen-bond network optimisation, protonation states
  (standard, model-pKa rules, or optional PROPKA), AMBER/PARSE/CHARMM charges
  and radii, mol2 ligands.

### Command line and validation

- `pbsolve {info,test,solvation,convert,mmpbsa,prep}`.
- Cross-checks against other Poisson–Boltzmann software (`pbsolve apbs`) and
  validation scripts for the readers and the structure preparation; results in
  `docs/VALIDATION.md`.

### Packaging

- conda recipe with CPU and CUDA 12/13 variants. Package license
  `MIT AND BSD-3-Clause AND BSD-2-Clause` (see `THIRD_PARTY_NOTICES.md`).
