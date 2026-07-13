# Publishing

EDH Rules Coach publishes GitHub releases to PyPI through Trusted Publishing. The workflow uses GitHub OIDC to request a short-lived, release-scoped credential; maintainers do not store a PyPI password or API token in GitHub.

## Trusted Publisher configuration

The PyPI project or pending publisher must use these exact values:

| Field | Value |
| --- | --- |
| PyPI project name | `edh-rules-coach` |
| GitHub owner | `stnmftnkgx-rgb` |
| GitHub repository | `edh-rules-coach` |
| Workflow filename | `publish.yml` |
| GitHub environment | `pypi` |

The repository environment and publisher configuration are part of the release security boundary. Changes to the repository owner, repository name, workflow filename, or environment must be reflected in PyPI before the next release.

## Release procedure

1. Update the version in `pyproject.toml`, `CITATION.cff`, and `CHANGELOG.md`.
2. Merge the release change through a pull request with green CI.
3. Publish a GitHub release whose tag matches the package version, prefixed with `v`.
4. Verify that the `Publish to PyPI` workflow builds and validates both distributions.
5. Install the released version from PyPI in a clean environment and run `edh-coach --help`.

PyPI rejects duplicate filenames and versions. Never delete and recreate a public version; publish a new patch release instead.
