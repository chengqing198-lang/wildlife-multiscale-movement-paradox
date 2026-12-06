# Plotting sources and figure design

The script paths and source-distribution licenses below follow the verified plotting manifest in workstream 08. The four open-license scripts were read from their recorded releases and matched to the SHA-256 digests in that manifest. All marks, labels and layouts in this set were drawn in Matplotlib from the hardened workstream 11 data.

| Publication and source distribution | Verified plotting scripts | Design element used here |
| --- | --- | --- |
| Rosenberg et al. (2025), *Nature Ecology & Evolution*. CC-BY-SA-4.0. [Replication archive](https://zenodo.org/records/16731771) | `Rosenberg 2025 - Data and code/03 plot main figures.ipynb` and `Rosenberg 2025 - Data and code/05 plot uncertainty.ipynb` | The main notebook uses filled and outlined scatter markers. The uncertainty notebook overlays point estimates and error bars. These conventions distinguish paired estimates and make the interval centres visible in variant B and the SI. |
| Forrest et al. (2025), deepSSF, *Methods in Ecology and Evolution*. CC-BY-4.0. [Tagged source](https://github.com/swforrest/deepSSF/blob/v1.0.1/validation_comparison_id.qmd) · [Archived release](https://zenodo.org/records/16557091) | `validation_comparison_id.qmd` | The validation plots layer a central estimate, a sliding-window ribbon and a dashed reference. The figure set uses separate visual weights for reference rules, intervals and point estimates. |
| Klappstein et al. (2024), *Methods in Ecology and Evolution*. CC-BY-4.0. [Replication archive](https://zenodo.org/records/11390020) | `smoothSSF/code/zebra.R` | The zebra analysis pairs a fitted line with a translucent lower-to-upper interval. Variant B translates this convention to compact horizontal interval bands. The legend identifies the statistic represented by each interval. |
| Ellis-Soto et al. (2025), *Proceedings of the National Academy of Sciences*. Repository license unspecified. [PNAS repository](https://github.com/diego-ellis-soto/Biologging_Conservation_Biodiversity) | `Figure_2_plot_global_layers.R` and `Figure_1_NDVI_breeding_v2.R` | Visual reference only. Variant A uses an independently drawn classic-axis design, a navy and rust palette, and hollow and filled symbols. |

Variant C uses light regime or comparison-group bands, directional marks and thin stems. The palettes and physical typography follow the manuscript brief. Both SI figures use variant B.

## Reading the estimates

Fig. 1 aligns the same scenario rows across both panels. The rank tag follows the one-step winner into the ranking of mean 72 h energy scores. The matrix retains positive regrets below 0.1% as `<0.1`. A star marks the endpoint winner. A ring marks the one-step winner, including when both select the same model.

Fig. 2 calculates endpoint and radial regret against separate scenario-specific minima. Joint regret in Fig. 4 gives equal weight to one-step NLL, 24 h ES and 72 h ES, then equal weight to each evaluation scenario. South Africa contributes an animal holdout and a fence-transfer scenario. Each geographic routing fold holds out the full test geography.

Fig. 4b uses paired bootstrap differences for the state-and-horizon gate against each comparator. Fig. S2b uses the corresponding absolute-score intervals. Fig. S1a compares matched seeds across the full archived and hardened reruns. Fig. S1b places the two paired weather contrasts on axes with their own units.
