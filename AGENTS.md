# Repository conventions

- Maintain exact Methods equation labels and symbol names in `src/hibiosaf/models/`; do not silently change formulas or replace frozen encoders.
- Keep train/test patient IDs disjoint. Fit normalization, time discretization, censoring estimators and risk thresholds only on training data.
- No fabricated outcomes, weights, metrics or attention outputs in production training or visualizations. Use only isolated temporary synthetic smoke-test data for automated tests.
- Real data/weights/checkpoints must not enter Git. Keep WSI paths empty in public source distribution. Use environment variables for API credentials.
- Document every implementation choice not fixed by the manuscript in `docs/IMPLEMENTATION.md`; update tests and equation map when methods change.
- Run `pytest -q` and save experiment config/splits before reporting results.
- External models must be their actual implementations; no surrogate may be presented under a baseline paper's name.
