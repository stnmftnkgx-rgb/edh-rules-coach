$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$env:PYTHONPATH = Join-Path $ProjectRoot "src"
$env:PYTHONIOENCODING = "utf-8"
$state = "${ProjectRoot}\data\sample_state.enriched.json"
if (-not (Test-Path $state)) {
  $state = "${ProjectRoot}\data\sample_state.json"
}
python -m mtg_ai recommend --state $state
