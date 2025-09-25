"""
Probit Bootstrap: Scalable Composite Likelihood Estimation

This package implements the All-Row-Column (ARC) method for scalable
estimation of probit models with crossed random effects.
"""

from .probit_models import (
    ProbitCrossedRandomEffects,
    MarginalProbit, 
    HierarchicalProbit,
    simulate_probit_data
)

from .delta_method import (
    DeltaMethodEffects,
    simulate_crossed_data
)

from .arc_method import (
    ARCEstimator,
    compute_sandwich_variance
)

from .bootstrap import (
    ParametricBootstrap,
    PigeonholeBootstrap
)

from .utils import (
    plot_simulation_results,
    plot_bootstrap_distributions,
    summary_statistics,
    create_simulation_design,
    compute_mse,
    compute_coverage_probability,
    generate_sparse_design,
    print_method_comparison,
    save_results,
    load_results
)

__version__ = "0.1.0"
__author__ = "Your Name"
__email__ = "your.email@example.com"