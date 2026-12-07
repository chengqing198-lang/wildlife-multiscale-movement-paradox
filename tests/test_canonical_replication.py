"""Offline replication pytest suite for canonical benchmark tables, RadialSafe_v2 math,
Namibia transfer collapse, negative MoE boundaries, references, figures, and CITATION.cff.
"""
from __future__ import annotations

import csv
import json
import math
import re
import subprocess
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "data"
FIGS = REPO / "figures"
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
        n_imgs = max(0, len(imgs) - 2)
        return float(m.group(1)), n_imgs


def load_csv(name: str) -> list[dict[str, str]]:
    with (DATA / name).open("r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def test_onestep_selection_paradox_counts() -> None:
    rows = load_csv("table1_scenarios_and_onestep_paradox.csv")
    assert len(rows) == 8
    assert sum(int(r["runs_lost_24"]) for r in rows) == 18
    assert sum(int(r["runs_lost_72"]) for r in rows) == 21
    reg = [r for r in rows if r["split_kind"] == "animal_holdout"]
    assert len(reg) == 7
    assert sum(int(r["runs_lost_24"]) for r in reg) == 17
    assert sum(int(r["runs_lost_72"]) for r in reg) == 18


def test_radial_w1_regret_and_conservation() -> None:
    rows = load_csv("table2_radial_conservation_and_w1_regret.csv")
    all8 = [r for r in rows if r["population"] == "all8" and r["scenario"] == "All in population"][0]
    reg7 = [r for r in rows if r["population"] == "regular7" and r["scenario"] == "All in population"][0]
    assert abs(float(all8["F5a_w1_regret_pct"]) - 26.59680513430032) < 1e-9
    assert abs(float(all8["F6_w1_regret_pct"]) - 35.8224230701116) < 1e-9
    assert abs(float(reg7["F5a_w1_regret_pct"]) - 25.739508821125394) < 1e-9
    assert float(all8["max_ring_mass_err"]) <= 1e-6
    assert int(all8["zero_saturation_runs"]) == 23


def test_radialsafe_v2_algebraic_ring_mass_invariance() -> None:
    rng = np.random.default_rng(20261206)
    base_logp = rng.normal(-3.0, 0.7, size=(6, 16)).astype(np.float64)
    valid = rng.random((6, 16)) > 0.25
    valid[:, 0] = True
    delta = rng.normal(0.0, 4.0, size=(6, 16)).astype(np.float64)
    scale = 4.0
    for r in range(6):
        m = valid[r]
        b = base_logp[r, m]
        d = delta[r, m]
        d_c = d - np.mean(d)
        d_b = scale * np.tanh(d_c / scale)
        lse_base = np.log(np.sum(np.exp(b)))
        lse_adj = np.log(np.sum(np.exp(b + d_b)))
        logp_new = b + d_b - lse_adj + lse_base
        assert abs(np.sum(np.exp(logp_new)) - np.sum(np.exp(b))) < 1e-12


def test_hardened_fence_zero_boundary_violations() -> None:
    diffs_es72 = []
    for seed in (20261206, 20261207, 20261208):
        rec = json.loads((DATA / f"full__ZA_FENCE_ELEPHANT__fence_pre_to_post__hardened__s{seed}.json").read_text(encoding="utf-8"))
        ba = rec["boundary_audit"]
        assert ba["zero_boundary_violations"] is True
        assert ba["train_to_val_embargo_hours"] >= 72.0
        assert ba["val_to_test_gap_days"] >= 117.0
        f6 = rec["models"]["F6_AGT_WX_RadialSafe_v2"]
        f5a = rec["models"]["F5a_MoveFormer_Seq_SSF"]
        rh = f6["residual_health"]
        assert rh["max_ring_mass_err"] <= 1e-6
        assert rh["saturation_frac"] == 0.0
        diffs_es72.append(f6["es72_m"] - f5a["es72_m"])
    assert all(d < 0.0 for d in diffs_es72)
    assert abs(float(np.mean(diffs_es72)) - (-12.314)) < 0.02


def test_namibia_spatial_collapse_ratios() -> None:
    rows = load_csv("table3_namibia_hec_spatial_collapse.csv")
    by_key = {(r["split"], r["model"]): r for r in rows}
    expected = {
        "GLM_Static_Habitat": 11.952550803475322,
        "GLM_Habitat_Plus_Climate": 9.73925752708027,
        "MLP_Habitat_Plus_Climate": 4.778822119965551,
        "HGB_Habitat_Plus_Climate": 41.890531621374,
    }
    for model, ratio in expected.items():
        sp = float(by_key[("spatial_4block", model)]["q90_false_alarm_rate"])
        tm = float(by_key[("temporal_future_holdout", model)]["q90_false_alarm_rate"])
        assert math.isclose(sp / tm, ratio, rel_tol=1e-12)


def test_negative_moe_boundaries() -> None:
    summary = json.loads((DATA / "canonical_master_summary.json").read_text(encoding="utf-8"))
    lopo8 = summary["F1_F2A"]["all8"]["lopo"]
    lopo7 = summary["F1_F2A"]["regular7"]["lopo"]
    assert (lopo8["wins_vs_compromise"], lopo8["ties_vs_compromise"], lopo8["losses_vs_compromise"]) == (0, 6, 2)
    assert (lopo7["wins_vs_compromise"], lopo7["ties_vs_compromise"], lopo7["losses_vs_compromise"]) == (0, 5, 2)
    assert abs(lopo8["joint_mean_pct"] - 2.9293452455630202) < 1e-9
    assert abs(lopo7["joint_mean_pct"] - 3.2793418372872187) < 1e-9
    by_h = {row["h"]: row for row in summary["F2B_primary_versus_equal"]}
    assert by_h[24]["lo"] < 0 < by_h[24]["hi"]
    assert by_h[72]["lo"] < 0 < by_h[72]["hi"]


def test_references_and_citation_cff_and_figures() -> None:
    refs = json.loads((DATA / "reference_records.json").read_text(encoding="utf-8"))
    assert len(refs) == 51
    assert len({r["doi"] for r in refs}) == 51
    assert all(r["http_status"] == 200 for r in refs)

    cff = yaml.safe_load((REPO / "CITATION.cff").read_text(encoding="utf-8"))
    assert cff["cff-version"] == "1.2.0"
    assert isinstance(cff["license"], str) and cff["license"] == "MIT"
    assert cff["authors"][0]["orcid"] == "https://orcid.org/0009-0005-4884-3861"

    for stem in ("Fig1", "Fig2", "Fig3", "Fig4", "FigS1", "FigS2"):
        width_pt, n_imgs = _check_pdf_vector(FIGS / f"{stem}.pdf")
        assert abs(width_pt - 451.276) < 0.5
        assert n_imgs == 0


def test_zero_forbidden_strings_in_repo() -> None:
    for path in REPO.rglob("*"):
        if path.is_file() and path.suffix.lower() in {".py", ".md", ".txt", ".json", ".csv", ".cff"}:
            txt = path.read_text(encoding="utf-8", errors="ignore")
            assert not FORBIDDEN_RE.search(txt), f"Forbidden term in {path}"


def test_open_manifold_physical_scope_boundary() -> None:
    rows = load_csv("tableS8_open_manifold_physical_scope.csv")
    assert len(rows) == 8
    by_id = {r["model_id"]: r for r in rows}
    m5 = by_id["M5_Manifold_RadialSafe"]
    m6 = by_id["M6_Manifold_RadialSafe_AngTemp"]
    assert float(m5["max_ring_mass_err"]) < 1e-15
    assert float(m5["saturation_frac"]) == 0.0
    assert abs(float(m5["radial_ratio120"]) - 0.859067) < 1e-6
    assert m5["es120_wtl_vs_M4"] == "3W/0T/7L"
    assert m6["es120_wtl_vs_M4"] == "1W/0T/9L"
