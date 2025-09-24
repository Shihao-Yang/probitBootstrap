# Probit Bootstrap: Scalable Composite Likelihood Estimation

This project implements the All-Row-Column (ARC) method for scalable composite likelihood estimation of probit models with crossed random effects, based on the research paper by Bellio et al.

## Project Overview

This project focuses on probit models for binary response data with crossed random effects structure. The main innovation is the ARC (All-Row-Column) composite likelihood approach that achieves O(N) computational complexity instead of the traditional O(N^(3/2)) scaling.

### Key Features

- **Probit Model with Crossed Random Effects**: Binary response Y_ij ∈ {0,1} with row effects a_i and column effects b_j
- **ARC Method**: Three misspecified probit models (all, row-wise, column-wise) for scalable computation
- **Bootstrap Analysis**: Parametric and non-parametric bootstrap for uncertainty quantification
- **Simulation Framework**: Generate synthetic data for testing and validation
- **Statistical Functions**: Maximum likelihood estimation, variance estimation, model diagnostics

## Project Structure

```
probitBootstrap/
├── src/                    # Core implementation modules
│   ├── probit_models.py   # Probit model implementations
│   ├── arc_method.py      # ARC composite likelihood method
│   ├── simulation.py      # Data simulation functions
│   ├── bootstrap.py       # Bootstrap methods
│   └── utils.py           # Utility functions
├── notebooks/             # Jupyter notebooks for analysis
│   ├── 01_data_simulation.ipynb
│   ├── 02_arc_method_demo.ipynb
│   └── 03_bootstrap_analysis.ipynb
├── data/                  # Simulated and real datasets
├── results/               # Output files and figures
├── tests/                 # Unit tests
└── docs/                  # Documentation
```

## Installation

1. Create and activate a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

2. Install required packages:
```bash
pip install -r requirements.txt
```

## Technical Requirements

- Python 3.11+
- Scientific computing: numpy, scipy, statsmodels
- Data manipulation: pandas
- Visualization: matplotlib, seaborn
- Numerical optimization: scipy.optimize
- Jupyter for interactive analysis

## Mathematical Background

The project implements probit models with crossed random effects:

```
P(Y_ij = 1 | a, b) = Φ(x_ij^T β + a_i + b_j)
```

Where:
- Y_ij ∈ {0,1} is the binary response
- x_ij are covariates
- a_i ~ N(0, σ_A^2) are row random effects
- b_j ~ N(0, σ_B^2) are column random effects
- Φ is the standard normal CDF

## Usage

See the notebooks in the `notebooks/` directory for detailed examples and analysis workflows.

## References

- Bellio, R., Ghosh, S., Owen, A. B., & Varin, C. "Scalable Composite Likelihood Estimation of Probit Models with Crossed Random Effects" (2024)
- ArXiv: https://arxiv.org/html/2308.15681v2