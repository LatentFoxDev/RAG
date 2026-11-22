$ErrorActionPreference = 'Stop'
$projectRoot = $PSScriptRoot
Push-Location -LiteralPath $projectRoot
try {
    if (-not (Test-Path -LiteralPath '.venv\Scripts\python.exe')) {
        py -3.11 -m venv .venv
        if ($LASTEXITCODE -ne 0) { throw '创建 Python 3.11 环境失败。' }
    }
    & '.\.venv\Scripts\python.exe' -m pip install -r requirements.lock
    if ($LASTEXITCODE -ne 0) { throw 'Python 依赖安装失败。' }
    & '.\.venv\Scripts\python.exe' -m pip install -e . --no-deps
    if ($LASTEXITCODE -ne 0) { throw '项目安装失败。' }
    Push-Location -LiteralPath 'frontend'
    try {
        npm ci
        if ($LASTEXITCODE -ne 0) { throw '前端依赖安装失败。' }
        npm run build
        if ($LASTEXITCODE -ne 0) { throw '前端构建失败。' }
    } finally { Pop-Location }
    if (-not (Test-Path -LiteralPath '.env')) {
        Copy-Item -LiteralPath '.env.example' -Destination '.env'
    }
    Write-Host '安装完成。填写 .env 中的模型配置，然后运行 .\start.ps1。'
} finally { Pop-Location }
