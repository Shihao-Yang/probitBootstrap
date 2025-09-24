# Probit Bootstrap Project Instructions

This project implements scalable composite likelihood estimation for probit models with crossed random effects, based on the ARC (All-Row-Column) method from the research paper.

## Project Overview
- **Focus**: Probit models for binary response with crossed random effects
- **Method**: All-Row-Column (ARC) composite likelihood approach
- **Application**: Simulation studies and bootstrap analysis
- **Key Components**: Data simulation, probit modeling, bootstrap methods, statistical analysis

## Key Features to Implement
1. **Probit Model with Crossed Random Effects**: Binary response Y_ij ∈ {0,1} with row effects a_i and column effects b_j
2. **ARC Method**: Three misspecified probit models (all, row-wise, column-wise) for scalable O(N) computation  
3. **Bootstrap Analysis**: Parametric and non-parametric bootstrap for uncertainty quantification
4. **Simulation Framework**: Generate synthetic data for testing and validation
5. **Statistical Functions**: Maximum likelihood estimation, variance estimation, model diagnostics

## Technical Requirements
- Python environment with scientific computing stack
- Jupyter notebooks for interactive analysis
- Modular Python files for reusable functions
- Statistical packages: scipy, statsmodels, scikit-learn
- Data manipulation: numpy, pandas
- Visualization: matplotlib, seaborn
- Numerical optimization: scipy.optimize

## Code Organization
- `src/`: Core implementation modules
- `notebooks/`: Jupyter notebooks for analysis
- `data/`: Simulated and real datasets  
- `results/`: Output files and figures
- `tests/`: Unit tests for validation
- `docs/`: Documentation and reference materials

## Development Guidelines
- Follow statistical best practices for numerical stability
- Implement proper error handling for optimization routines
- Use vectorized operations for computational efficiency
- Document mathematical formulations clearly
- Validate implementations against known results