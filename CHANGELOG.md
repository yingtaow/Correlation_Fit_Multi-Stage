# Changelog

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
