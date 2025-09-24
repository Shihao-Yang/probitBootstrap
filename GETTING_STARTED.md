# Getting Started with Probit Bootstrap Project

Your probit bootstrap workspace is now fully set up! Here's what you can do next:

## Quick Start

1. **Activate the virtual environment:**
   ```bash
   cd /Users/shihaoyang/Workspace/probitBootstrap
   source venv/bin/activate
   ```

2. **Open the main demo notebook:**
   - Open `notebooks/01_arc_method_demo.ipynb` in VS Code
   - Select the "Probit Bootstrap (venv)" kernel
   - Run the cells to see the ARC method in action

3. **Explore the codebase:**
   - `src/probit_models.py` - Basic probit model implementations
   - `src/arc_method.py` - ARC composite likelihood estimator
   - `src/bootstrap.py` - Bootstrap methods for uncertainty quantification
   - `src/utils.py` - Utility functions for plotting and analysis

## Project Structure

```
probitBootstrap/
├── .github/
│   └── copilot-instructions.md    # Project documentation for Copilot
├── venv/                          # Virtual environment (Python 3.11)
├── src/                           # Core implementation
│   ├── __init__.py
│   ├── probit_models.py          # Probit model classes
│   ├── arc_method.py             # ARC estimator implementation
│   ├── bootstrap.py              # Bootstrap methods
│   └── utils.py                  # Utility functions
├── notebooks/                     # Jupyter notebooks
│   └── 01_arc_method_demo.ipynb  # Main demonstration notebook
├── data/                         # Data storage
├── results/                      # Output files
├── tests/                        # Unit tests
├── docs/                         # Documentation
├── README.md                     # Project overview
├── requirements.txt              # Python dependencies
└── pyproject.toml               # Project configuration
```

## Key Features Implemented

### 1. ARC Method (`src/arc_method.py`)
- **O(N) computational complexity** instead of O(N^3/2)
- Three composite likelihood components:
  - All model (marginal probit)
  - Row model (hierarchical probit with row effects)
  - Column model (hierarchical probit with column effects)
- Adaptive Gaussian quadrature for numerical integration
- Parameter conversion between ARC and original parameterizations

### 2. Bootstrap Methods (`src/bootstrap.py`)
- **Parametric Bootstrap**: Resamples from fitted model
- **Pigeonhole Bootstrap**: Non-parametric resampling of rows/columns
- Parallel computation support
- Confidence interval calculation

### 3. Data Simulation (`src/probit_models.py`)
- Generate synthetic crossed random effects data
- Flexible simulation parameters
- Sparse sampling patterns (realistic for e-commerce applications)

### 4. Analysis Tools (`src/utils.py`)
- Visualization functions for results
- Method comparison utilities
- Performance evaluation metrics
- Results saving/loading

## Mathematical Background

The project implements probit models with crossed random effects:

```
P(Y_ij = 1 | a_i, b_j) = Φ(x_ij^T β + a_i + b_j)
```

Where:
- `Y_ij ∈ {0,1}` is binary response
- `x_ij` are covariates  
- `a_i ~ N(0, σ_A^2)` are row random effects
- `b_j ~ N(0, σ_B^2)` are column random effects
- `Φ` is standard normal CDF

## Next Steps

1. **Run the demo notebook** to see everything in action
2. **Experiment with different simulation parameters** in the notebook
3. **Try your own data** - adapt the code for your specific application
4. **Extend the methods** - implement additional bootstrap variants or model extensions
5. **Run performance comparisons** - test scalability with larger datasets

## Research Applications

This implementation is based on the paper "Scalable Composite Likelihood Estimation of Probit Models with Crossed Random Effects" and is useful for:

- **E-commerce**: Customer-item interaction modeling
- **Medical Research**: Patient-treatment crossed designs  
- **Social Networks**: User-content interaction analysis
- **Recommender Systems**: Large-scale preference modeling
- **Educational Data**: Student-course performance analysis

## Support

- Check the `README.md` for detailed documentation
- Review the ArXiv paper: https://arxiv.org/html/2308.15681v2
- Explore the demo notebook for practical examples
- All code includes detailed docstrings and comments

Enjoy exploring scalable probit modeling with crossed random effects! 🎉