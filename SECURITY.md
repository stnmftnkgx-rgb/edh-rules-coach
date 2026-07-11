# Security Policy

## Supported versions

Security fixes are currently provided for the latest release on the `main` branch.

## Reporting a vulnerability

Please do not open a public issue for vulnerabilities involving command execution, unsafe path handling, downloaded data, or the external-engine bridge. Use GitHub's private vulnerability reporting feature for this repository.

Include a minimal reproduction, affected version, impact, and suggested mitigation. Do not attach API keys, private decklists, personal screenshots, or unrelated system logs.

## Trust boundaries

- Game-state JSON, decklists, downloaded card data, screenshots, external-engine output, and Forge logs are untrusted input.
- External engine commands can execute local programs and must only be configured by the machine owner.
- Scryfall and Forge are optional third-party systems with their own terms, licenses, and security posture.
- The coach does not require an OpenAI API key and no secret should be committed to this repository.
