$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$env:PYTHONPATH = Join-Path $ProjectRoot "src"
$env:PYTHONIOENCODING = "utf-8"
$state = "${ProjectRoot}\data\sample_state.enriched.json"
if (-not (Test-Path $state)) {
  $state = "${ProjectRoot}\data\sample_state.json"
}
$model = "${ProjectRoot}\models\policy_linear.json"
if (Test-Path $model) {
  python -m mtg_ai overlay --state $state --model $model
} else {
  python -m mtg_ai overlay --state $state
}
