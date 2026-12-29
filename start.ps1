$projectRoot = $PSScriptRoot
$configuration = Get-Content -LiteralPath (Join-Path $projectRoot 'config.json') -Raw -Encoding UTF8 | ConvertFrom-Json
$env:PYTHONIOENCODING = 'utf-8'
Push-Location -LiteralPath $projectRoot
try {
    & $configuration.python (Join-Path $projectRoot 'service.py')
} finally {
    Pop-Location
}
