param([int]$Port = 8765)
$ErrorActionPreference = 'Stop'
$projectRoot = $PSScriptRoot
$pythonPath = Join-Path $projectRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $pythonPath)) {
    throw '请先运行 .\setup.ps1 创建项目专用环境。'
}
Push-Location -LiteralPath $projectRoot
try {
    Write-Host "RAG 科研工作台即将启动：http://127.0.0.1:$Port （Ctrl+C 停止）"
    & $pythonPath -m research_agent.cli --port $Port
    if ($LASTEXITCODE -ne 0) { throw '服务启动失败，请查看上方错误。' }
} finally {
    Pop-Location
}
