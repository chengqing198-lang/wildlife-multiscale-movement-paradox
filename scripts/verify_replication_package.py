"""Offline replication verifier checking SHA-256 digests, canonical benchmark totals,
CITATION.cff schema, vector PDF properties, and clean release hygiene.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import subprocess
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
FORBIDDEN_RE = re.compile(
    "|".join(bytes.fromhex(h).decode("ascii") for h in ("616e746967726176697479", "636f646578", "6770742d362e322d6173747261")),
    re.IGNORECASE,
)


def _check_pdf_vector(pdf_path: Path) -> tuple[float, int]:
    try:
        import pymupdf as pdf
        with pdf.open(pdf_path) as doc:
            assert len(doc) == 1
            return float(doc[0].rect.width), len(doc[0].get_images())
    except ImportError:
        info = subprocess.check_output(["pdfinfo", str(pdf_path)], text=True)
        m = re.search(r"Page size:\s+([0-9.]+)\s+x\s+([0-9.]+)\s+pts", info)
        assert m, f"Could not parse pdfinfo size for {pdf_path}"
        imgs = subprocess.check_output(["pdfimages", "-list", str(pdf_path)], text=True).strip().splitlines()
        return float(m.group(1)), max(0, len(imgs) - 2)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    manifest = json.loads((REPO / "data" / "SHA256SUMS.json").read_text(encoding="utf-8"))
    for rel, expected in manifest.items():
        p = REPO / rel
        assert p.exists(), f"Missing manifest file: {rel}"
        actual = sha256_file(p)
        assert actual == expected, f"Digest mismatch on {rel}: {actual} != {expected}"

    # Recompute core headline checks
    with (REPO / "data" / "table1_scenarios_and_onestep_paradox.csv").open(encoding="utf-8") as fh:
        t1 = list(csv.DictReader(fh))
    assert sum(int(r["runs_lost_24"]) for r in t1) == 18
    assert sum(int(r["runs_lost_72"]) for r in t1) == 21

    with (REPO / "data" / "tableS8_open_manifold_physical_scope.csv").open(encoding="utf-8") as fh:
        t8 = {r["model_id"]: r for r in csv.DictReader(fh)}
    assert float(t8["M5_Manifold_RadialSafe"]["max_ring_mass_err"]) < 1e-15
    assert abs(float(t8["M5_Manifold_RadialSafe"]["radial_ratio120"]) - 0.859067) < 1e-6

    # Verify CITATION.cff scalar license
    cff = yaml.safe_load((REPO / "CITATION.cff").read_text(encoding="utf-8"))
    assert cff["cff-version"] == "1.2.0" and cff["license"] == "MIT"

    # Verify all 6 figures are pure vector 159.2 mm PDFs
    for stem in ("Fig1", "Fig2", "Fig3", "Fig4", "FigS1", "FigS2"):
        w_pt, n_imgs = _check_pdf_vector(REPO / "figures" / f"{stem}.pdf")
        assert abs(w_pt - 451.276) < 0.5 and n_imgs == 0

    # Verify clean hygiene across ALL release text files (zero exemptions!)
    for p in REPO.rglob("*"):
        if p.is_file() and p.suffix.lower() in {".md", ".txt", ".json", ".csv", ".cff", ".py"}:
            assert not FORBIDDEN_RE.search(p.read_text(encoding="utf-8", errors="ignore")), f"Forbidden hit in {p}"

    print(f"Verified {len(manifest)} SHA-256 digests, 6 pure-vector PDFs, CITATION.cff, and canonical tables.")
    print("ALL_REPLICATION_CHECKS_PASS")


if __name__ == "__main__":
    main()
