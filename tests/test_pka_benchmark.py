"""Input parsing and statistics of scripts/pka_benchmark.py (ROADMAP 4.21).

The benchmark itself downloads PKAD-2 and the PDB files; these tests cover the
parts that decide its numbers without them.
"""

import importlib.util
import zipfile
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "pka_benchmark.py"
spec = importlib.util.spec_from_file_location("pka_benchmark", SCRIPT)
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)

MAIN = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"


def write_xlsx(path: Path, rows: list) -> None:
    """A minimal .xlsx: every cell a shared string except numbers."""
    strings, cells = [], []
    for r, row in enumerate(rows, start=1):
        out = []
        for c, value in enumerate(row):
            ref = f"{chr(ord('A') + c)}{r}"
            if isinstance(value, float):
                out.append(f'<c r="{ref}"><v>{value}</v></c>')
            else:
                strings.append(value)
                out.append(f'<c r="{ref}" t="s"><v>{len(strings) - 1}</v></c>')
        cells.append(f'<row r="{r}">{"".join(out)}</row>')
    shared = "".join(f"<si><t>{s}</t></si>" for s in strings)
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("xl/sharedStrings.xml", f'<sst xmlns="{MAIN}">{shared}</sst>')
        z.writestr("xl/worksheets/sheet1.xml", f'<worksheet xmlns="{MAIN}"><sheetData>{"".join(cells)}</sheetData></worksheet>')


def test_measurements_are_read_by_residue(tmp_path):
    header = ["PDB ID", "Res. Name", "Chain", "Res. ID", "Expt. pKa", "Reference"]
    write_xlsx(tmp_path / "rev_PKAD2_DOWNLOAD.xlsx", [
        header,
        ["2lzt", "ASP", "A", "52", 3.68, "ref"],
        ["2LZT", "N-term", "A", "1", 7.9, "ref"],
        ["2LZT", "C-term", "A", "129", 2.75, "ref"],
        ["2LZT", "TYR", "A", "53", "> 12", "ref"],  # not a number: left out
        ["1STN", "his", "A", "8", 6.5, "ref"],
    ])
    rows = bench.read_xlsx(tmp_path / "rev_PKAD2_DOWNLOAD.xlsx")
    assert rows[0] == {"PDB ID": "2lzt", "Res. Name": "ASP", "Chain": "A", "Res. ID": "52", "Expt. pKa": "3.68",
                       "Reference": "ref"}
    data = bench.experiments(tmp_path)
    assert data == {
        "2LZT": {("ASP", "A52"): 3.68, ("NTERM", "A1"): 7.9, ("CTERM", "A129"): 2.75},
        "1STN": {("HIS", "A8"): 6.5},
    }


def test_statistics():
    expt = np.array([1.0, 2.0, 3.0, 4.0])
    rmse, mae, r = bench.stats(expt, expt + np.array([1.0, -1.0, 1.0, -1.0]))
    assert rmse == pytest.approx(1.0) and mae == pytest.approx(1.0)
    assert r == pytest.approx(np.corrcoef(expt, expt + np.array([1.0, -1.0, 1.0, -1.0]))[0, 1])
    assert bench.stats(expt, 2 * expt)[2] == pytest.approx(1.0)
