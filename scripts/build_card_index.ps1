$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$env:PYTHONPATH = Join-Path $ProjectRoot "src"
$env:PYTHONIOENCODING = "utf-8"

python -m mtg_ai build-card-index `
    --cards ${ProjectRoot}\data\card_db\scryfall_default_cards.json `
    --out ${ProjectRoot}\data\card_db\card_name_index.json
