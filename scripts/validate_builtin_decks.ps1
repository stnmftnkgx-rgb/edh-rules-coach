$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$env:PYTHONPATH = Join-Path $ProjectRoot "src"
$env:PYTHONIOENCODING = "utf-8"
python -m mtg_ai validate-deck `
  --folder ${ProjectRoot}\data\decks\builtin `
  --db ${ProjectRoot}\data\card_db\card_name_index.json

