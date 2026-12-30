# Versions of the DeFOG event times in this folder

Results on DeFOG **development** data in this folder refer to the **archived** event times (Zenodo, doi:10.5281/zenodo.12565292). They are kept as first published. This concerns the DeFOG (`defog`) rows of

- `cv_summary.csv`, `cv_summary_cnn.csv`, `chance_comparison.csv`, `failure_by_fog_type.csv`, `failure_fa_by_task.csv`, `table_development.csv`, `sensitivity_d3.csv`, `lr_coefficients.csv`, `chosen_configs.json`, `oof_defog.npz`, `oof_cnn_defog.npz` and the `fig_dev_*` and `fig_kinetic_defog` figures,
- `v2/v2_cv_summary.csv`, `v2/v2_oof.npz`,
- the files in `posthoc/` with development data (`*_dev.csv`, `nested_tuning_choices.csv`, `s25_calibration_choice.csv`, `s28_kinetic_akinetic.csv`, `s28_signal.csv`, `s30_rest_by_fold.csv`, `window_auc.csv`, `bootstrap_*.csv`, `matched_false_cue_5pct.csv`).

The frozen settings in `frozen/` and `v2/` were also derived with the archived times.

Results with the **corrected** event times are in `corrected_times/` (see `../corrected_event_times/README.md`).
Results on the held-out contest recordings and the external datasets are the same in every version.
