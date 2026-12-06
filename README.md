# One-step selection fails multi-day wildlife movement and conflict transfer across continents

![Figure 1 — One-step rank agreement and 72 h endpoint regret across three continents](figures/Fig1.png)

Replication code, hardened temporal-embargo tests, canonical benchmark tables, and publication vector figures (`159.2 mm` ISO A4 print width) for:

> **Wang, C.** (2026). *One-step selection fails multi-day wildlife movement and conflict transfer across continents*. Preprint & Replication Package v1.0.0.

## Key Verified Findings
- **Top-1 One-Step Selection Paradox**: Across 7 open telemetry landscapes on 3 continents (`507,347` regularized fixes, `480` animals) plus a strictly embargoed South African fence-removal transfer (`24` full runs × `9` models across `6` non-null families + isotropic null), the one-step negative log-likelihood winner loses on **24 h Energy Score in `18/24` (`75.0%`) runs** and loses on **72 h Energy Score in `21/24` (`87.5%`) runs** (`18/21 = 85.7%` across 7 independent parks; median within-scenario `Kendall τ = +0.202`, dropping to `+0.067` after trimming the two weakest baselines).
- **Distributional Radial-Displacement Wedge & `RadialSafe_v2` Conservation**: Fixed `MoveFormer` (`F5a`) stays within `2.21%` joint primary endpoint regret (`2.45%` across 7 parks), yet incurs **`26.60%` regret on 72 h radial-displacement `W1`** (peaking at `66.51%` in California pronghorn and `49.44%` in Serengeti wildebeest, where direct multi-step `TrajDiff` dominates). Our per-ring mass-conserving `RadialSafe_v2` (`F6`) keeps maximum ring-mass error at `8.94 × 10⁻⁸` (`0.000%` saturation in `23/24` runs), cuts Gorongosa `72 h W1` regret from `47.54%` to `8.18%` (`−516.55 ± 267.05 m`), and beats unconstrained `MoveFormer` on 72 h ES across `3/3` seeds (`−12.31 m`) under strict zero-leakage fence transfer (`73 h 4 min` train–val embargo, `117 d 1 h 54 min` val–test gap, `6,750` transition fixes removed).
- **Namibia Real-Event Conflict Spatial Collapse**: Across `2,503` recorded elephant crop raids (`9,990` background locations; `126,304` panel rows), temporal holdout yields `ROC-AUC 0.888–0.961` and `Q90` false-alarm rates of `1.69%–14.77%`, whereas strict four-block spatial transfer collapses `ROC-AUC` to `0.607–0.684` and drives `Q90` false-alarm rates to **`70.6%–90.1%`** (`4.78×–41.89×` surge; `11.95×` for static habitat GLM).
- **Negative Boundary on Generic Endpoint Mixture-of-Experts**: Zero-leakage leave-one-park-out geographic routing (`2.93%` joint regret across 8 scenarios; `3.28%` across 7 parks) fails to beat fixed `MoveFormer` (`0` wins, `6` ties, `2` losses across 8 scenarios; `0W/5T/2L` across 7 parks), and state-and-horizon closed-loop pooling across 8 held-out Ruaha elephants yields `−34.82 m` (`95% CI [−112.60, +29.29]`) at 24 h and `−5.02 m` (`[−108.38, +101.56]`) at 72 h against equal-weight pooling.

## Quick Offline Verification
Run from the repository root (`Python >= 3.11`):

```bash
python scripts/verify_replication_package.py
python -m pytest -v
```

The offline verifier validates SHA-256 digests, recomputes all primary benchmark ratios and regret metrics, verifies all four adversarial temporal-embargo tests, checks `CITATION.cff` schema compliance (`license: MIT`), verifies `0` raster bitmaps across all six vector figure PDFs, and prints `ALL_REPLICATION_CHECKS_PASS`.

## Repository Layout
- `data/`: Canonical benchmark CSVs (`table1`–`table3`, `tableS1`–`tableS7`), `canonical_master_summary.json`, `reference_records.json` (48 live-verified DOIs), hardened fence run JSONs, and `SHA256SUMS.json`.
- `figures/`: Official `159.2 mm` pure-vector PDFs and 600 DPI RGB PNGs (`Fig1`–`Fig4`, `FigS1`–`FigS2`), preflight receipt, and visual provenance log.
- `src/`: Hardened multi-scale movement engine (`RadialSafe_v2` + strict temporal embargo), South Africa dataset builder, and canonical table aggregator.
- `scripts/`: Figure renderer, PyMuPDF preflight checker, and offline replication verifier.
- `tests/`: Adversarial temporal-embargo unit tests (`4/4` cases) and canonical replication `pytest` suite.

## Author, Licensing & Disclosure
- **Author & Correspondence**: Chenchen Wang (`ORCID: 0009-0005-4884-3861`, `wangchengzhi22@mails.ucas.ac.cn`), Center for Integrative Conservation & Yunnan Key Laboratory for Conservation of Tropical Rainforests and Asian Elephants, Xishuangbanna Tropical Botanical Garden, Chinese Academy of Sciences; Yunnan International Joint Laboratory of Southeast Asia Biodiversity Conservation; University of Chinese Academy of Sciences.
- **License**: Software code and tests are licensed under the **MIT License**. Author-created tables, figures, and documentation are licensed under **CC-BY-4.0**.
- **Funding**: This research did not receive any specific grant from funding agencies in the public, commercial, or not-for-profit sectors.
- **AI Disclosure**: During the preparation of this work, the author used generative AI and AI-assisted tools solely to assist with software coding and to improve manuscript readability and language clarity. After using these tools, the author reviewed, verified, and edited all code and text as needed and takes full responsibility for the content of the publication.
