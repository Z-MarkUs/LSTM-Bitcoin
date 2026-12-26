# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and
this project follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed

- Update the notebook toolchain to Soup Sieve 4.0 and Tornado 6.6.1 for security
  fixes. Update filelock to 4.3.0, docutils to 0.23.1, and PyTorch to 2.15.0
  for upstream security fixes. Require Python 3.11.5+ (or 3.12) to avoid a legacy Beautiful Soup fallback.
- Use the uv-selected Python for release smoke environments rather than the
  runner's system Python; test the minimum supported Python and HTML export.

- Validate dependency updates by reproducing and comparing the reference evidence
  before the integrity gate, while preserving the original published run and its
  provenance. Keep source, input, configuration, and result-drift checks enforced.

## [1.0.0] - 2026-09-06

### Added

- A typed, installable `lstm_bitcoin` package and `lstm-bitcoin` command-line interface.
- Chronological, leakage-controlled walk-forward evaluation with naive and linear
  baselines alongside a compact LSTM.
- A pinned data-provenance manifest, input validation, and checksummed reference
  artifacts.
- Transparent forecast metrics and a cost-aware illustrative signal simulation.
- Branch-aware automated tests, linting, strict typing, dependency and static security
  audits, CodeQL, and supported-Python CI.
- Reproducible reference-evaluation and provenance-backed GitHub release workflows.

### Changed

- Reframed the original APS1052 coursework as historical context and replaced its
  unsupported performance claims with verified results and explicit limitations.

### Removed

- Generated IDE state, bytecode, notebook checkpoints, duplicate datasets and notebooks,
  saved model binaries, and temporary presentation files from the maintained branch.
