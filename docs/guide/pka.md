# pKa values

`pbsolve.pka` computes the pKa values of a protein's titratable groups from
Poisson–Boltzmann electrostatics, by the method of Bashford & Karplus (1990):
each group's pKa in water (its *model* pKa) is shifted by what the protein
changes in its electrostatics, and the groups' interactions are averaged
over their protonation states. It is a research tool: continuum pKa values
from one structure are rough (see *Accuracy*), and PROPKA, which pdb2pqr
and `pbsolve.prep` can call, is an empirical alternative.

## From a structure

{py:func}`~pbsolve.pka.protein_pka` prepares the structure, finds the sites,
computes their energies and titrates them from pH 0 to 14:

```python
import pbsolve
from pbsolve.pka import protein_pka

solver = pbsolve.Solver(pdie=20.0, ionic_strength=0.1)
protein, energies, titration = protein_pka(solver, "tests/data/1ycr.pdb")
for site, intrinsic, pka in zip(protein.sites, energies.intrinsic_pka, titration.pka):
    if site.name.startswith(("HIS", "NTERM", "CTERM")):
        print(f"{site.name:11s} model {site.model_pka:5.2f}  intrinsic {intrinsic:5.2f}  pKa {pka:5.2f}")
print(f"net charge of the titratable groups at pH 7: {titration.charge[70]:+.1f} e")
```

`titration.protonated` holds each site's protonated fraction at every pH,
`titration.pka` the pH where it is one half (NaN outside the range; pass a
wider `ph` to {py:func}`~pbsolve.pka.titrate`).

## The steps

1. **Structure.** {py:func}`~pbsolve.pka.protein_sites` prepares the file
   with {py:func}`pbsolve.prep.prepare` (PARSE, pH 0, neutral C termini), so
   that every titratable proton is present: Asp, Glu, Tyr, Cys and the C
   termini neutral, His, Lys, Arg and the N termini charged. A second
   preparation at pH 7 picks each histidine's neutral tautomer (HID or HIE,
   by pdb2pqr's hydrogen-bond optimisation). Waters are dropped; so are ions
   and ligands without parameters, which `protein.dropped` lists — a bound
   metal ion that is missing makes the nearby pKa values meaningless.
2. **Sites.** Every Asp, Glu, His, Cys (not in a disulfide), Tyr, Lys, Arg
   and terminus becomes a site with a neutral and a charged state, whose
   charges are PARSE's for both (pdb2pqr's tables, e.g. `ASP`/`ASH`,
   `LYS`/`LYN`); they differ by one charge on a few atoms. The dielectric
   boundary is the same in both states. A site's model compound is its
   residue.
3. **Model pKa values** (`pbsolve.pka.MODEL_PKA`): measured in
   alanine pentapeptides with blocked termini at 25 °C and 0.1 M KCl
   [Thurlkill et al. 2006] — Asp 3.67, Glu 4.25, His 6.54, Cys 8.55, Tyr
   9.84, Lys 10.40, N terminus 8.00, C terminus 3.67 — and arginine 13.8
   [Fitch et al. 2015].
4. **Energies.** {py:func}`~pbsolve.pka.site_energies` gives each site's
   intrinsic pKa (all other sites neutral) and the interactions between the
   charged states. The reaction field of a site's charge change at every
   atom is the charge derivative of
   {py:meth}`~pbsolve.Solver.polar_gradient`, in the protein and in the model
   compound, both on the protein's grid; Coulomb's law in `pdie` is added
   analytically. That is two gradient calculations per site.
5. **Titration.** {py:func}`~pbsolve.pka.titrate` sums over all 2^N
   protonation states for up to 14 sites and samples them by Metropolis
   Monte Carlo beyond (reproducible for a seed).

Sites can also be defined by hand ({py:class}`~pbsolve.pka.Site`: atoms,
charges of both states, model pKa, acid or base, model compound) for any
molecule:

```{code-block} python
from pbsolve.pka import Site, site_energies, titrate

site = Site("my acid", atoms=[10, 11, 12], neutral=[0.55, -0.49, 0.44],
            charged=[0.10, -0.55, -0.55], model_pka=4.0, acid=True, model_atoms=range(8, 16))
energies = site_energies(solver, coords, charges_with_every_site_neutral, radii, [site])
print(titrate(energies).pka)
```

## Accuracy

The method shifts the model pKa values by electrostatics computed for one
rigid structure, so the protein's response to a charge (side chains
reorienting, water entering) has to come from the interior dielectric
`pdie`. Low values exaggerate the cost of burying a charge and the
interactions. On 186 measured pKa values of ten proteins
(`scripts/pka_benchmark.py`):

| Method | RMSE (pK units) |
|---|---|
| model pKa values alone (null model) | 1.16 |
| PROPKA 3.5.1 | 0.82 |
| pbsolve, `pdie=4` / `8` / `20` | 2.59 / 1.62 / 1.39 |

Use `pdie=20`. The single-structure values trail the null model overall:
the intrinsic pKa values alone are about as good as it (1.18), and the
interactions between charged groups at the surface, which cannot move in
one structure, push the acids too low (−0.9 pK on average). Histidines
are the exception (0.75 against 0.88 for the null model and 0.97 for
PROPKA). The [validation record](../VALIDATION) has the tables by group and
protein.

Not covered yet: tautomers of the neutral state (Asp, Glu and His have
one fixed neutral form), conformational flexibility, metal ions and
ligands, membrane proteins, the nonlinear equation.
