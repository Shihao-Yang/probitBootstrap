# Contributing to Probit Bootstrap Project

Thank you for your interest in contributing to this project! This project implements scalable composite likelihood estimation for probit models with crossed random effects.

## Development Setup

1. **Clone the repository:**
   ```bash
   git clone <repository-url>
   cd probitBootstrap
   ```

2. **Create virtual environment:**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

## Project Structure

- `src/` - Core implementation modules
- `notebooks/` - Jupyter notebooks for analysis and demos
- `data/` - Data files (ignored by Git)
- `results/` - Output files and figures (ignored by Git)
- `tests/` - Unit tests
- `docs/` - Documentation

## Code Standards

- Follow PEP 8 style guidelines
- Include docstrings for all functions and classes
- Add type hints where appropriate
- Write unit tests for new functionality
- Update documentation as needed

## Statistical Best Practices

- Implement proper error handling for optimization routines
- Use vectorized operations for computational efficiency
- Document mathematical formulations clearly
- Validate implementations against known results
- Consider numerical stability in all calculations

## Testing

Run tests before submitting:
```bash
python -m pytest tests/
```

## Submitting Changes

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## Issues and Questions

Please open an issue for:
- Bug reports
- Feature requests
- Questions about implementation
- Suggestions for improvements

## License

By contributing, you agree that your contributions will be licensed under the same license as the project.