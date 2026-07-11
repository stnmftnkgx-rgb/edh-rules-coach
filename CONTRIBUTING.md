# Contributing

Thank you for helping improve EDH Rules Coach.

## Before opening an issue

- Search existing issues first.
- Reduce rule bugs to a small public game-state JSON file.
- Remove player names, account identifiers, screenshots, private decklists, API keys, and local filesystem paths.
- State whether the result came from authoritative `legal_actions`, the Forge bridge, or `manual_fallback`.

## Development setup

```powershell
python -m pip install -e .
python -m unittest discover -s tests -v
python scripts/check_repository.py
```

The core test suite must run without downloaded card data or a Forge installation.

## Pull requests

Keep pull requests focused. For a legality change:

1. add the smallest failing state as a unit-test fixture;
2. update `src/mtg_ai/rules.py` for fallback behavior;
3. update `src/mtg_ai/forge_legal_bridge.py` when the same boundary applies to Forge-inferred actions;
4. run all tests and the repository hygiene check; and
5. explain known rule boundaries in the PR description.

Do not include card images, bulk card databases, Forge binaries/source, personal decklists, generated models, or run logs.

## Commit messages

Use short, action-oriented subjects, for example:

- `fix: reject protection-from-black targets`
- `test: cover player hexproof targeting`
- `docs: clarify Forge setup boundary`

By contributing, you agree that your contribution is licensed under GPL-3.0-or-later.
