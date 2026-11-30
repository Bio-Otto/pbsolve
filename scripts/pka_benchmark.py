#!/usr/bin/env python
"""pKa values of proteins against experiment (ROADMAP 4.21).

Experimental pKa values from the revised PKAD-2 table (github.com/xu-shi-jie/revPKAD2,
pinned commit; the measurements and their references are those of PKAD-2, Ancona et
al. and Pahari et al.), structures from the RCSB PDB (CC0). Neither is redistributed:
`fetch` downloads them into the work directory and keeps the proteins whose preparation
drops nothing but crystallisation additives (no metal ions, modified residues or ligands)
and whose measured residues match the structure's numbering.

    python scripts/pka_benchmark.py fetch  [--work DIR] [--proteins 10] [--min-values 8]
    python scripts/pka_benchmark.py run    [--work DIR] [--pdie 4 8 20] [--platform CPU]
    python scripts/pka_benchmark.py report [--work DIR]

`run` computes, per protein, the pKa of every site with `pbsolve.pka.protein_pka`
(PARSE, 0.1 M, 298.15 K, titration from pH −10 to 24) for each interior dielectric,
and PROPKA 3 on the same PDB file when it is installed (optional, LGPL, run as a
package). `report` compares them and the model pKa values ("null model") with
experiment: RMSE, MAE and Pearson R over the sites all methods give a value for.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np

import pbsolve
from pbsolve.pka import protein_pka

COMMIT = "39a10ec44aebedd7ea3091cf394cfa94889800ca"
PKAD = f"https://raw.githubusercontent.com/xu-shi-jie/revPKAD2/{COMMIT}/rev_PKAD2_DOWNLOAD.xlsx"
PDB = "https://files.rcsb.org/download/{}.pdb"
WORK = Path.home() / ".cache" / "pbsolve-pka"
KINDS = {"N-term": "NTERM", "C-term": "CTERM"}
PH = np.round(np.arange(-10.0, 24.001, 0.1), 10)
#: Crystallisation additives, removed as usual (other dropped atoms exclude the protein).
ADDITIVES = {"SO4", "NO3", "GOL", "EDO", "ACT", "CL", "PEG", "MPD", "FMT"}


def read_xlsx(path: Path) -> list[dict]:
    """The first sheet of an .xlsx file as a list of rows keyed by the header (standard library only)."""
    ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    z = zipfile.ZipFile(path)
    strings = [
        "".join(t.itertext()) for t in ET.fromstring(z.read("xl/sharedStrings.xml")).findall("m:si", ns)
    ]
    rows = []
    for row in ET.fromstring(z.read("xl/worksheets/sheet1.xml")).iter("{%s}row" % ns["m"]):
        values = {}
        for c in row.findall("m:c", ns):
            column = re.match(r"[A-Z]+", c.get("r")).group(0)
            v = c.find("m:v", ns)
            values[column] = "" if v is None else (strings[int(v.text)] if c.get("t") == "s" else v.text)
        rows.append(values)
    header = rows[0]
    return [{header[c]: r.get(c, "") for c in header if header[c]} for r in rows[1:]]


def experiments(work: Path) -> dict:
    """{PDB id: {(kind, chain + resid): pKa}} of the numeric entries."""
    out: dict = {}
    for d in read_xlsx(work / "rev_PKAD2_DOWNLOAD.xlsx"):
        try:
            value = float(d["Expt. pKa"])
        except ValueError:
            continue
        kind = KINDS.get(d["Res. Name"], d["Res. Name"].upper())
        out.setdefault(d["PDB ID"].upper(), {})[(kind, f"{d['Chain']}{d['Res. ID']}")] = value
    return out


def fetch(work: Path, proteins: int, min_values: int) -> None:
    work.mkdir(parents=True, exist_ok=True)
    table = work / "rev_PKAD2_DOWNLOAD.xlsx"
    if not table.exists():
        urllib.request.urlretrieve(PKAD, table)
    counts = sorted(experiments(work).items(), key=lambda kv: (-len(kv[1]), kv[0]))
    chosen, skipped = [], {}
    (work / "pdb").mkdir(exist_ok=True)
    for pdb, values in counts:
        if len(chosen) == proteins or len(values) < min_values:
            break
        path = work / "pdb" / f"{pdb}.pdb"
        try:
            if not path.exists():
                urllib.request.urlretrieve(PDB.format(pdb), path)
            ps = pbsolve.pka.protein_sites(path)
        except Exception as exc:  # noqa: BLE001 - the reason is the result
            skipped[pdb] = f"{type(exc).__name__}: {str(exc)[:160]}"
            continue
        missing = sorted({d.split(":")[0] for d in ps.dropped if d.split()[0] not in ADDITIVES})
        if missing:
            # Metal ions, modified residues and ligands would be missing from the calculation.
            skipped[pdb] = "preparation dropped " + ", ".join(missing)
            continue
        names = {s.name for s in ps.sites}
        matched = sum(f"{kind} {tag}" in names for kind, tag in values)
        if matched < min_values:
            # PKAD numbers some residues differently from the PDB file.
            skipped[pdb] = f"{matched} of {len(values)} measured residues match the structure's numbering"
            continue
        chosen.append(pdb)
    (work / "proteins.json").write_text(json.dumps({"chosen": chosen, "skipped": skipped}, indent=1))
    print(f"chosen {chosen}; skipped {len(skipped)}: {skipped}")


def propka_values(path: Path) -> dict:
    """PROPKA 3 pKa values {(kind, chain + resid): pKa}; empty if PROPKA is not installed."""
    try:
        import contextlib
        import io
        import logging

        import propka.run
    except ImportError:
        return {}
    logging.getLogger("propka").setLevel(logging.ERROR)
    with contextlib.redirect_stdout(io.StringIO()):
        mol = propka.run.single(str(path), optargs=(), write_pka=False)
    out = {}
    for g in mol.conformations["AVR"].groups:
        kind = {"N+": "NTERM", "C-": "CTERM"}.get(g.residue_type, g.residue_type)
        out[(kind, f"{g.atom.chain_id}{g.atom.res_num}")] = float(g.pka_value)
    return out


def run(work: Path, pdie: list, platform: str) -> None:
    chosen = json.loads((work / "proteins.json").read_text())["chosen"]
    out = work / "results"
    out.mkdir(exist_ok=True)
    for pdb in chosen:
        path = work / "pdb" / f"{pdb}.pdb"
        target = out / f"{pdb}-propka.json"
        if not target.exists():
            target.write_text(json.dumps({f"{k} {t}": v for (k, t), v in propka_values(path).items()}))
        for eps in pdie:
            target = out / f"{pdb}-pdie{eps:g}.json"
            if target.exists():
                continue
            solver = pbsolve.Solver(platform=platform, ionic_strength=0.1, pdie=eps)
            t = time.perf_counter()
            ps, energies, titration = protein_pka(solver, path, ph=PH)
            seconds = time.perf_counter() - t
            target.write_text(json.dumps({
                "seconds": seconds,
                "platform": solver.platform,
                "sites": {
                    s.name: {"pka": None if np.isnan(p) else float(p), "intrinsic": float(i), "model": s.model_pka}
                    for s, p, i in zip(ps.sites, titration.pka, energies.intrinsic_pka)
                },
            }, indent=1))
            print(f"{pdb} pdie {eps:g}: {len(ps.sites)} sites, {seconds:.0f} s on {solver.platform}", flush=True)


def stats(expt: np.ndarray, calc: np.ndarray) -> tuple:
    d = calc - expt
    r = float(np.corrcoef(expt, calc)[0, 1]) if len(expt) > 2 else float("nan")
    return float(np.sqrt(np.mean(d**2))), float(np.mean(np.abs(d))), r


def report(work: Path) -> None:
    meta = json.loads((work / "proteins.json").read_text())
    expt = experiments(work)
    out = work / "results"
    runs = sorted({p.stem.split("-pdie")[1] for p in out.glob("*-pdie*.json")}, key=float)
    rows = []  # (pdb, kind, expt, model, propka, {pdie: pka})
    for pdb in meta["chosen"]:
        if not (out / f"{pdb}-propka.json").exists():
            continue
        prop = {tuple(k.split()): v for k, v in json.loads((out / f"{pdb}-propka.json").read_text()).items()}
        calc = {e: json.loads((out / f"{pdb}-pdie{e}.json").read_text())["sites"] for e in runs
                if (out / f"{pdb}-pdie{e}.json").exists()}
        if len(calc) != len(runs):
            continue
        for (kind, tag), value in expt[pdb].items():
            name = f"{kind} {tag}"
            if not all(name in c for c in calc.values()):
                continue
            rows.append((pdb, kind, value, calc[runs[0]][name]["model"], prop.get((kind, tag)),
                         {e: calc[e][name]["pka"] for e in runs}))
    usable = [r for r in rows if r[4] is not None and all(v is not None for v in r[5].values())]
    lines = [f"Proteins: {', '.join(meta['chosen'])} ({len(meta['skipped'])} skipped)",
             f"Sites with an experimental value: {len(rows)}; given by every method: {len(usable)}", "",
             "| Method | RMSE | MAE | R |", "|---|---|---|---|"]
    e = np.array([r[2] for r in usable])
    methods = [("null model (model pKa)", np.array([r[3] for r in usable])),
               ("PROPKA 3", np.array([r[4] for r in usable]))]
    methods += [(f"pbsolve, pdie {k}", np.array([r[5][k] for r in usable])) for k in runs]
    for name, c in methods:
        lines.append("| {} | {:.2f} | {:.2f} | {:.2f} |".format(name, *stats(e, c)))
    lines += ["", "RMSE by group:", "", "| Group | n | null | PROPKA | " + " | ".join(f"pdie {k}" for k in runs) + " |",
              "|---|---|---|---|" + "---|" * len(runs)]
    for kind in sorted({r[1] for r in usable}):
        sub = [r for r in usable if r[1] == kind]
        ee = np.array([r[2] for r in sub])
        vals = [stats(ee, np.array([r[3] for r in sub]))[0], stats(ee, np.array([r[4] for r in sub]))[0]]
        vals += [stats(ee, np.array([r[5][k] for r in sub]))[0] for k in runs]
        lines.append(f"| {kind} | {len(sub)} | " + " | ".join(f"{v:.2f}" for v in vals) + " |")
    seconds = [json.loads(p.read_text())["seconds"] for p in out.glob("*-pdie*.json")]
    lines += ["", f"Time per protein and dielectric: {min(seconds):.0f}–{max(seconds):.0f} s"]
    text = "\n".join(lines)
    (work / "report.md").write_text(text + "\n")
    print(text)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["fetch", "run", "report"])
    ap.add_argument("--work", type=Path, default=WORK)
    ap.add_argument("--proteins", type=int, default=10)
    ap.add_argument("--min-values", type=int, default=8)
    ap.add_argument("--pdie", type=float, nargs="+", default=[4.0, 8.0, 20.0])
    ap.add_argument("--platform", default="auto")
    a = ap.parse_args()
    if a.command == "fetch":
        fetch(a.work, a.proteins, a.min_values)
    elif a.command == "run":
        run(a.work, a.pdie, a.platform)
    else:
        report(a.work)
    return 0


if __name__ == "__main__":
    sys.exit(main())
