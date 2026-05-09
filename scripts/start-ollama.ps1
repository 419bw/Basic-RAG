param(
    [switch]$PullModels
)

$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$ollamaExe = Join-Path $projectRoot "..\ollama\ollama.exe"
$modelDir = Join-Path $projectRoot "..\ollama-models"
$chatModel = "qwen3:4b"
$embeddingModel = "qwen3-embedding:0.6b"

if (-not (Test-Path -LiteralPath $ollamaExe)) {
    throw "Missing portable Ollama executable: $ollamaExe"
}

if (-not (Test-Path -LiteralPath $modelDir)) {
    New-Item -ItemType Directory -Path $modelDir | Out-Null
}

$env:OLLAMA_MODELS = $modelDir

Write-Host "Project root: $projectRoot"
Write-Host "OLLAMA_MODELS: $env:OLLAMA_MODELS"
Write-Host "Ollama executable: $ollamaExe"

if ($PullModels) {
    Write-Host "Pulling $chatModel ..."
    & $ollamaExe pull $chatModel

    Write-Host "Pulling $embeddingModel ..."
    & $ollamaExe pull $embeddingModel
}

Write-Host "Starting Ollama service ..."
& $ollamaExe serve
