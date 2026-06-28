# Two-Stage IDT Fitting Tool

A Python-based tool for fitting ignition delay time (IDT) data using a two-stage correlation model. This tool implements genetic algorithm and least squares optimization methods to extract correlation parameters from experimental/simulated ignition delay data.

## Features

- **Two-stage kinetic model**: Separates low-temperature and high-temperature ignition regimes
- **Robust optimization**: Combines genetic algorithm (GA) with least squares (LS) fitting
- **Log-space optimization**: Improved parameter estimation through logarithmic transformation
- **Batch processing**: Supports multiple fuel datasets in a single run
- **Comprehensive output**: Generates fitted parameters, statistical metrics, and visualization plots
- **Configurable**: YAML-based configuration for easy parameter tuning

## Installation

### Prerequisites

- Python 3.7 or higher
- pip package manager

### Dependencies

Install required packages:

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
1. Read configuration from `fit_config_V8.yaml`
2. Load experimental/simulated IDT data
3. Perform two-stage fitting optimization
4. Generate result files and plots in the output directory

### Configuration

Edit `fit_config_V8.yaml` to customize:

- **Data file path**: Location of experimental/simulated IDT data (CSV format)
- **Output directory**: Where results will be saved
- **Initial parameter guesses**: Starting values for the 17 kinetic parameters
- **Parameter bounds**: Lower and upper limits for optimization
- **Fixed parameters**: Parameters to keep constant during fitting
- **Optimization settings**: GA population size, generations, mutation rate
- **Loss function type**: Options include 'linear', 'soft_l1', 'huber', 'cauchy', 'tukey'

### Input Data Format

The input CSV file should contain columns:
- Temperature (K)
- Pressure (atm or bar)
- Equivalence ratio (phi)
- Ignition delay time (ms)

## Output Files

The program generates:

1. **Fitted parameters**: Text file with optimized kinetic parameters
2. **Statistical metrics**: R² values and residual analysis
3. **Visualization plots**:
   - IDT vs. temperature (Arrhenius plot)
   - Residual plots
   - Comparison of experimental vs. fitted data

## Project Structure

```
Two_stage_v9/
├── idt_fit_main.py          # Main execution script
├── model.py                 # Two-stage kinetic model
├── optimization.py          # GA and LS optimization algorithms
├── data_processor.py        # Data loading and preprocessing
├── plotter.py               # Visualization functions
├── fit_config_V8.yaml       # Configuration file
├── requirements.txt         # Python dependencies
├── CHANGELOG.md             # Version history
└── README.md                # This file
```

## Version History

See [CHANGELOG.md](CHANGELOG.md) for detailed version history and updates.

## 📖 Reference

If you use this code in your research, please cite our paper:

> Yingtao Wu, Zhonghao Zhao, Yuxin Fang, Pengzhi Wang, Song Cheng, Chenglong Tang, Zuohua Huang, Henry Curran.  
> "A Multi-Stage Inverse Integral Method for Deriving Ignition Delay Correlation from Transient Autoignition Experimental Measurements."  
> (submitted)

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Contact

For questions, issues, or contributions, please open an issue on GitHub.
