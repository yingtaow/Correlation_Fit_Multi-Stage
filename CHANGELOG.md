# Changelog

## V11 (2026-11-26)

- Renamed the tool to **Correlation_Fit_Multi-Stage**; configuration file is now `fit_config.yaml` (replaces `fit_config_V8.yaml`), with relative paths resolved against the config file location so the script runs from any working directory.
- Added a **single-stage / two-stage mode switch** (`two_stage`): single-stage mode fits the 5-parameter pure Arrhenius correlation and constructs the remaining cross-term parameters as degenerate values, for fuels without an independently measurable first-stage IDT.
- Added **first-stage temperature-rise pre-fit** (`1st_Trise_fit`): calibrates Teq, k, w, u, s from cold-flame temperature-rise data (`DeltaTcf/K`) with a dedicated anchoring band (`Trise_param_variation_range`), plus pre-fit vs. final-fit comparison CSV and temperature-rise fit plots.
- Added **GA + LS dual-method optimization** for both stages (`use_both_methods_for_*_stage`): results are compared by log-space R², the better one is selected, and the losing result is retained as an alternative for comparison plotting.
- Added optional **xf soft-anchoring regularization** (IRLS weights + bisection search on log10(lambda) under an `r2_budget` constraint).
- Added **first-stage data filtering rules**: points with zero/weak `IDT_1st`, points where `IDT_1st` coincides with `IDT_total`, and zero `IDT_total` points are excluded from fitting, plotting and deviation output; `IDT_1st_TempHi` limits the first-stage fit to the linear low-temperature branch.
- Deviation CSV now includes model-predicted `IDT_1st` / `IDT_total` and fitted physical temperature-rise columns; all plots are saved as PNG at 600 dpi.
- All source comments and docstrings translated to English.

## V9 (2026-03-28)

- Fixed incorrect temperature and pressure data reading in the first-stage IDT fitting, which previously prevented correct parameter fitting for the IDT_1st component.
- Added absolute and relative error calculation for IDT data files. This makes it easier to identify data points with large deviations that may affect fitting quality, enabling iterative refinement of the IDT data used for fitting.

## 2026-01-30

- Fixed an issue where `IDT_1st_TempHi` failed to correctly filter first-stage ignition data. Changes:
  1. `'IDT_1st_TempHi': float(self.config['fitting']['IDT_1st_TempHi'])` — removed the incorrect conditional check.
  2. `temperatures = xdata[1][mask_1st]` — corrected index from `xdata[0]` (pressure) to `xdata[1]` (temperature).

## 2026-01-10

Built on plotter-V8:

- Fixed a logic error when normalizing total IDT to the median thermodynamic condition during model-vs-experiment comparison plot generation.
- Simplified the IDT_1st and IDT_total plotting code by removing unnecessary input parameters.
