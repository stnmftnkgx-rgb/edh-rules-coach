# Architecture

```text
state JSON / decklist / screenshot
              |
              v
      normalization and confidence
              |
       +------+-------------------+
       |                          |
       v                          v
authoritative legal_actions   conservative fallback
or optional Forge bridge      rules.py
       |                          |
       +------------+-------------+
                    v
             legal candidates
                    |
                    v
       heuristic or learned policy
                    |
                    v
        ranked action + explanation
```

## Core boundary

`src/mtg_ai/rules.py` is a deliberately incomplete fallback. It should only produce actions that can be justified from the public state supplied to it. Unsupported or ambiguous interactions should result in fewer actions, not invented certainty.

`src/mtg_ai/forge_legal_bridge.py` converts the subset exposed by the optional Forge probe into the same candidate shape. A legality fix that applies to both paths should remain aligned across both modules.

## Policy boundary

Policy code may rank or explain candidates but must not turn an illegal or unverified action into a legal one. Low-confidence screenshot input is gated before ranking.

## Data boundary

The repository contains only small public fixtures. Downloaded card databases, images, personal decks, generated models, Forge files, screenshots, and logs remain local and are ignored by Git.

## External command boundary

`ExternalJsonRulesEngine` and the Forge adapter launch local commands. Configuration is owner-controlled and untrusted repository input must never select an executable or command line.
