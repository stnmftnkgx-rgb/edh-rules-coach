# Changelog

All notable changes to this project will be documented here.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and releases use semantic versioning.

## [Unreleased]

### Planned

- Make the optional Forge setup reproducible without vendoring Forge.
- Add portable examples for personal-deck preparation and policy evaluation.
- Expand authoritative legality fixtures and document unsupported comprehensive-rule interactions.

## [0.2.2] - 2026-07-13

### Added

- Added release-triggered PyPI Trusted Publishing with isolated build, metadata validation, and OIDC authentication instead of a stored API token.

## [0.2.1] - 2026-07-13

### Added

- Added cross-platform CI coverage that builds the wheel, installs it into an isolated environment, and smoke-tests its console entry point from outside the source checkout.

## [0.2.0] - 2026-07-11

### Added

- Added a packaged Draft 2020-12 game-state JSON Schema and `validate-state` CLI command with actionable JSON Pointer errors.

## [0.1.2] - 2026-07-11

### Fixed

- Declared NumPy and headless OpenCV dependencies required by card-region detection so image tests behave consistently in clean environments.

## [0.1.1] - 2026-07-11

### Fixed

- Declared the Pillow runtime dependency required by screenshot, annotation, and card-image helpers so clean CI environments can run the complete test suite.

## [0.1.0] - 2026-07-11

### Added

- Public-source baseline with 123 unit tests.
- Conservative action generation and target validation.
- Decklist, card-index, Forge bridge, training, screenshot, and TTS helper modules.
- Portable PowerShell entry points for common workflows.
- CI, contribution guidance, security policy, and repository hygiene checks.

[Unreleased]: https://github.com/stnmftnkgx-rgb/edh-rules-coach/compare/v0.2.2...HEAD
[0.2.2]: https://github.com/stnmftnkgx-rgb/edh-rules-coach/compare/v0.2.1...v0.2.2
[0.2.1]: https://github.com/stnmftnkgx-rgb/edh-rules-coach/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/stnmftnkgx-rgb/edh-rules-coach/compare/v0.1.2...v0.2.0
[0.1.2]: https://github.com/stnmftnkgx-rgb/edh-rules-coach/compare/v0.1.1...v0.1.2
[0.1.1]: https://github.com/stnmftnkgx-rgb/edh-rules-coach/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/stnmftnkgx-rgb/edh-rules-coach/releases/tag/v0.1.0
