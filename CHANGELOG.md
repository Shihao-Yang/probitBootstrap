# Changelog

All notable changes to the Probit Bootstrap project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0] - 2025-09-23

### Added
- Initial implementation of ARC (All-Row-Column) method for probit models
- Scalable O(N) composite likelihood estimation
- Parametric bootstrap for uncertainty quantification
- Pigeonhole bootstrap implementation
- Comprehensive Jupyter notebook demo
- Data simulation functionality for crossed random effects
- Marginal probit model baseline implementation
- Visualization utilities for results
- Project documentation and setup files
- Python package structure with proper imports

### Features
- Probit models with crossed random effects
- ARC method with three misspecified models (all, row, column)
- Bootstrap confidence intervals
- Model comparison utilities
- Scalability demonstration
- Statistical diagnostics and summaries

### Technical
- Fixed relative import issues for standalone execution
- Improved optimization bounds for variance components
- Added numerical stability safeguards
- Implemented adaptive quadrature integration
- Created modular, reusable code structure