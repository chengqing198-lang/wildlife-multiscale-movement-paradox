# The best next-step model often misses the three-day wildlife forecast

![Figure 1 — Native-step likelihood rankings versus three-day endpoint regret across continents](figures/Fig1.png)

Replication code, hardened temporal-embargo unit tests, canonical multi-horizon benchmark tables (`Table 1–3`, `Table S1–S8`), and publication-ready pure-vector figures (`159.20 mm` ISO A4 print width, unified Times New Roman TrueType typography, zero embedded bitmaps) for:

> **Wang, C.** (2026). *The best next-step model often misses the three-day wildlife forecast*. Preprint & Replication Package v1.1.0.

## Key Verified Findings
- **Native-Step Likelihood Reversal Across Horizons**: Across 7 open-data wildlife reserves on 3 continents (`507,347` regularized fixes, `480` animals) plus a hardened South African fence-removal split (`24` scenario–seed runs × `9` models), the native-step negative log-likelihood winner loses on **24 h Energy Score in `18/24` (`75.0%`) runs** and loses on **72 h Energy Score in `21/24` (`87.5%`) runs** (`18/21 = 85.7%` across the 7 regular parks; median within-scenario `Kendall τ-b = +0.202`, falling to `+0.067` after excluding the two highest-NLL models per run).
- **Hidden Radial Displacement Regret & Ring-Mass Conservation**: Fixed `MoveFormer` (`F5a`) averages `2.21%` joint primary regret (`2.45%` across 7 parks), yet suffers **`26.60%` mean 72 h radial Wasserstein-1 (`W1`) regret**, peaking at `66.51%` in California pronghorn and `49.44%` in Serengeti wildebeest where direct multi-step `TrajDiff` (`F5b`) leads. Ring-mass-conserving `RadialSafe` (`F6`) keeps maximum one-step ring-mass error at `8.94 × 10⁻⁸` (`0.000%` saturation in `23/24` runs), lowers Gorongosa 72 h `W1` regret from `47.54%` to `8.18%` (`−516.55 ± 267.05 m`), and improves hardened fence-removal 72 h ES by `−12.31 m` across `3/3` seeds (`73 h 4 min` train–val embargo, `117 d 1 h 54 min` val–test gap, `6,750` transition fixes removed), while showing `+0.40 m` on held-out animals and a sign flip in fence `W1` (`−355.70 m → +7.81 m`) under the hardened ERA5 rerun.
- **Independent Geographic Collapse in Namibia Human–Elephant Conflict**: Across `2,503` recorded crop raids (`9,990` background locations; `126,304` panel rows), temporal holdout `ROC-AUC` (`0.888–0.961`) falls to `0.607–0.684` under four-block spatial transfer, pushing recorded `Q90` false-alarm rates from `1.69%–14.77%` to **`70.58%–90.10%`** (`4.78×–41.89×`; `11.95×` for static habitat GLM).
- **Negative Ensemble & Open-Manifold Scope Boundaries**: Zero-leakage leave-one-park-out routing loses to fixed `MoveFormer` (`0W/6T/2L`, `2.93%` vs `2.21%` joint regret; `0/24` label-flip drift), Ruaha state-and-horizon trajectory pooling yields animal-bootstrap 95% CIs crossing zero at both 24 h (`−34.82 m [−112.60, +29.29]`) and 72 h (`−5.02 m [−108.38, +101.56]`), and an external ten-unit open-manifold boundary check across six NOAA IBTrACS cyclone basins and four NOAA GDP ocean-drifter regions (`Table S8`) confirms that exact one-step ring-mass conservation (`7.77 × 10⁻¹⁶`) still undershoots 120 h mean radius by `14.1%` (ratio `0.859`, `3W/0T/7L` base and `1W/0T/9L` temperature-adjusted vs unconstrained SeqGRU).

## What Is New in v1.1.0
- Updated manuscript framing and title (*The best next-step model often misses the three-day wildlife forecast*) preserving 100% locked canonical data fidelity.
- Upgraded all six publication vector figures (`Fig1`–`Fig4`, `FigS1`–`FigS2`) to unified Times New Roman TrueType typography (`0` errors / `0` warnings under strict cross-figure series audit, `0` embedded bitmaps).
- Added `data/tableS8_open_manifold_physical_scope.csv`, expanded `data/reference_records.json` to `51/51` live HTTP-200 verified DOIs, and added open-manifold unit test verification.

## Quick Offline Verification
Run from the repository root (`Python >= 3.11`):

```bash
python scripts/verify_replication_package.py
python -m pytest -v
```

## Repository Layout
- `data/`: Canonical benchmark CSVs (`table1`–`table3`, `tableS1`–`tableS8`), `canonical_master_summary.json`, `reference_records.json` (`51` live-verified DOIs), hardened fence run JSONs, and `SHA256SUMS.json`.
- `figures/`: Unified Times New Roman `159.20 mm` pure-vector PDFs and 600 DPI RGB PNGs (`Fig1`–`Fig4`, `FigS1`–`FigS2`), series preflight receipt, and visual provenance notes.
- `src/`: Hardened multi-scale movement engine, South Africa fence dataset builder, and canonical table aggregator.
- `scripts/`: Figure renderer, PyMuPDF preflight checker, and offline replication verifier.
- `tests/`: Adversarial temporal-embargo unit tests (`4/4` cases) and canonical replication `pytest` suite.

## Author, Licensing & Disclosure
- **Author & Correspondence**: Chenchen Wang (`ORCID: 0009-0005-4884-3861`, `wangchengzhi22@mails.ucas.ac.cn`), Center for Integrative Conservation & Yunnan Key Laboratory for Conservation of Tropical Rainforests and Asian Elephants, Xishuangbanna Tropical Botanical Garden, Chinese Academy of Sciences; Yunnan International Joint Laboratory of Southeast Asia Biodiversity Conservation; University of Chinese Academy of Sciences.
- **License**: Software code and tests are licensed under the **MIT License**. Author-created tables, figures, and documentation are licensed under **CC-BY-4.0**.
- **Funding**: This research did not receive any specific grant from funding agencies in the public, commercial, or not-for-profit sectors.
- **AI Disclosure**: During the preparation of this work, the author used generative AI and AI-assisted tools solely to assist with software coding and to improve manuscript readability and language clarity. After using these tools, the author reviewed, verified, and edited all code and text as needed and takes full responsibility for the content of the publication.
