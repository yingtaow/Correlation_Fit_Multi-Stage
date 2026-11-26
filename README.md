# Correlation_Fit_Multi-Stage

A Python-based tool for fitting ignition delay time (IDT) data using a multi-stage correlation model. It derives Arrhenius-type IDT correlations from experimental or simulated (e.g., Cantera constant-volume) autoignition data, supporting both single-stage and two-stage ignition behaviors, genetic-algorithm (GA) plus least-squares (LS) hybrid optimization, and an optional first-stage temperature-rise pre-fit.

## Features

- **Single-stage / two-stage modes**: fit a pure Arrhenius correlation (5 parameters) or the full two-stage correlation (17 parameters) via the `two_stage` switch
- **Temperature-rise pre-fit**: calibrates the transition parameters (Teq, k, w, u, s) from first-stage cold-flame temperature-rise data before the total IDT fit, with independent anchoring bands
- **Hybrid optimization**: GA followed by LS in log space; the better result is selected by Log-R², and the losing result is kept as an alternative for comparison plotting
- **Robust fitting**: configurable loss functions (`linear`, `soft_l1`, `huber`, `cauchy`, `tukey`) for outlier-tolerant LS optimization
- **xf soft-anchoring regularization**: optional IRLS + bisection search that keeps the cross-term factor `xf` close to a target while bounding the Log-R² degradation
- **Data filtering for first-stage ignition**: drops zero/weak-ignition points and points where `IDT_1st` coincides with `IDT_total` (no independent first stage)
- **Comprehensive output**: fitted parameters, deviation CSV (model-predicted IDT/temperature rise vs. data), Arrhenius comparison plots, and temperature-rise fit plots (PNG, 600 dpi)
- **Configurable**: YAML-based configuration with relative paths resolved against the config file location

## Installation

### Prerequisites

- Python 3.7 or higher
- pip package manager

### Dependencies

```bash
pip install -r requirements.txt
```

Required packages:
- `numpy` - Numerical computing
- `scipy` - Scientific computing and optimization
- `matplotlib` - Data visualization
- `pyyaml` - Configuration file parsing

## Usage

### Basic Usage

```bash
python idt_fit_main.py
```

The program will:
1. Read configuration from `fit_config.yaml`
2. Load IDT (and optional temperature-rise) data
3. Run the first-stage fit, optional temperature-rise pre-fit, and total fit
4. Generate result files and plots in the configured output directory

### Configuration

Edit `fit_config.yaml` to customize:

- `two_stage`: `true` for the 17-parameter two-stage fit, `false` for the 5-parameter single-stage Arrhenius fit
- **Data file path / output directory**: relative paths are resolved against the config file location
- **Column names**: including `IDT_1st/ms`, `IDT_total/ms` and the optional `DeltaTcf/K` temperature-rise column
- **Initial guesses / bounds / fixed parameters**: for the 17 kinetic parameters
- **`1st_Trise_fit.enabled`**: toggle the temperature-rise pre-fit
- **`fitting`**: `min_data_points`, `first_stage_threshold`, `IDT_1st_TempHi` (upper temperature bound of the low-temperature NTC branch used for the first-stage fit), `IDT_single_TempLo`, and the anchoring variation ranges
- **Optimization settings**: GA population size, generations, mutation rate, and `use_both_methods_for_*_stage` for the GA+LS sequence
- **`loss`**: robust loss type and `f_scale`
- **`regularization`**: optional soft anchoring of `xf` (target value, `r2_budget`, IRLS iterations, lambda search range)

### Input Data Format

The input CSV file should contain, per condition row:
- `Temperature` (K)
- `Pressure/bar`
- `phi` (equivalence ratio)
- `fuel_molarfraction`
- `IDT_total/ms` (and `IDT_1st/ms` for two-stage mode)
- `DeltaTcf/K` (optional, first-stage temperature rise for the pre-fit)

## Output Files

Under the configured `result_dir`:

1. **Fitted parameters**: text file with the optimized 17 (or 5) correlation parameters, Log-R² metrics, and boundary warnings
2. **Deviation CSV**: original data plus model-predicted `IDT_1st` / `IDT_total` and fitted temperature rise, with relative deviations
3. **Visualization plots** (PNG, 600 dpi):
   - Arrhenius plots (log IDT vs. 1000/T) for total and first-stage IDT, data vs. model
   - Normalized-temperature and parity plots for the temperature-rise fit (black = pre-fit, red = final fit)

## Project Structure

```
Correlation_Fit_Multi-Stage/
├── idt_fit_main.py          # Main execution script
├── model.py                 # Multi-stage correlation model
├── optimization.py          # GA and LS optimization algorithms
├── data_processor.py        # Data loading and preprocessing
├── plotter.py               # Visualization functions
├── fit_config.yaml          # Configuration file
├── requirements.txt         # Python dependencies
├── CHANGELOG.md             # Version history
└── README.md                # This file
```

## Version History

See [CHANGELOG.md](CHANGELOG.md) for detailed version history and updates.

## 📖 Reference

If you use this code in your research, please cite our paper:

> Zhonghao Zhao, Yingtao Wu, Yuxin Fang, Song Cheng, Wuchuan Sun, Hexin Liu, Qiufan Tang, Chenglong Tang, Zuohua Huang. An inverse integral method for correcting transient thermal effects in ignition delay measurements: a case of ethanol autoignition in rapid compression machines. Fuel 429 (2027) 140721.

> Yingtao Wu, Zhonghao Zhao, Yuxin Fang, Pengzhi Wang, Song Cheng, Chenglong Tang, Zuohua Huang, Henry Curran. "A Multi-Stage Inverse Integral Method for Deriving Ignition Delay Correlation from Transient Autoignition Experimental Measurements." Combustion and Flame 294 (2026) 115346

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Contact

For questions, issues, or contributions, please open an issue on GitHub.
