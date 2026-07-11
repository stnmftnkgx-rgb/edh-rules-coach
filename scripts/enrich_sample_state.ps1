$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$env:PYTHONPATH = Join-Path $ProjectRoot "src"
$env:PYTHONIOENCODING = "utf-8"
python -m mtg_ai enrich-state `
  --state ${ProjectRoot}\data\sample_state.json `
  --db ${ProjectRoot}\data\card_db\card_name_index.json `
  --out ${ProjectRoot}\data\sample_state.enriched.json
