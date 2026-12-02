param(
    [Parameter(Mandatory = $true)][string]$EmbeddingPython,
    [int]$Port = 8765,
    [int]$EmbeddingPort = 8910,
    [int]$Threads = 4,
    [string]$ModelDirectory = '',
    [switch]$LongText = $true
)
$ErrorActionPreference = 'Stop'
$projectRoot = $PSScriptRoot
. (Join-Path $projectRoot 'scripts\process_lineage.ps1')
$modelId = 'paraphrase-multilingual-MiniLM-L12-v2@e8f8c211'
if ($LongText) { $modelId = 'paraphrase-multilingual-MiniLM-L12-v2@e8f8c211-window126-stride110-mean-v1' }
$workbenchPython = Join-Path $projectRoot '.venv\Scripts\python.exe'
if (-not $ModelDirectory) { $ModelDirectory = Join-Path $projectRoot 'models\multilingual-minilm-e8f8c211' }
if ($Port -lt 1 -or $Port -gt 65535 -or $EmbeddingPort -lt 1 -or $EmbeddingPort -gt 65535 -or $Threads -lt 1 -or $Threads -gt 16) {
    throw '端口须为 1—65535，CPU 线程数须为 1—16。'
}
if (-not (Test-Path -LiteralPath $EmbeddingPython -PathType Leaf)) { throw '请通过 -EmbeddingPython 指定已安装 sentence-transformers 的 Python。' }
if (-not (Test-Path -LiteralPath $workbenchPython -PathType Leaf)) { throw '请先运行 .\setup.ps1 创建项目专用环境。' }
if (-not (Test-Path -LiteralPath (Join-Path $ModelDirectory 'model.safetensors') -PathType Leaf)) { throw '模型权重不存在；本启动脚本不会自动下载。' }

$occupied = Get-NetTCPConnection -LocalPort $EmbeddingPort -State Listen -ErrorAction SilentlyContinue
if ($occupied) { throw "本地向量服务端口 $EmbeddingPort 已被占用。请选择其他端口；不会复用或停止现有服务。" }

$logDirectory = Join-Path $projectRoot 'data\local-embedding-logs'
New-Item -ItemType Directory -Path $logDirectory -Force | Out-Null
$runId = [guid]::NewGuid().ToString('N')
$outLog = Join-Path $logDirectory "$runId.stdout.log"
$errLog = Join-Path $logDirectory "$runId.stderr.log"
$embeddingProcess = $null
$embeddingOwnerId = $null
$oldUrl = [Environment]::GetEnvironmentVariable('RESEARCH_EMBEDDING_BASE_URL', 'Process')
$oldModel = [Environment]::GetEnvironmentVariable('RESEARCH_EMBEDDING_MODEL', 'Process')
$oldKey = [Environment]::GetEnvironmentVariable('RESEARCH_EMBEDDING_API_KEY', 'Process')
Push-Location -LiteralPath $projectRoot
try {
    $arguments = @('-m', 'research_agent.local_embeddings', '--model-dir', ('"' + $ModelDirectory + '"'), '--port', "$EmbeddingPort", '--threads', "$Threads")
    $embeddingProcess = Start-Process -FilePath $EmbeddingPython -ArgumentList $arguments -WorkingDirectory $projectRoot -WindowStyle Hidden -RedirectStandardOutput $outLog -RedirectStandardError $errLog -PassThru
    Write-Host '正在加载本地 CPU 向量模型，首次启动可能需要一些时间……'
    $ready = $false
    $deadline = [DateTime]::UtcNow.AddSeconds(120)
    while ([DateTime]::UtcNow -lt $deadline) {
        $embeddingProcess.Refresh()
        if ($embeddingProcess.HasExited) { throw "本地向量服务启动失败，详细信息见 $errLog" }
        try { $health = Invoke-RestMethod -Uri "http://127.0.0.1:$EmbeddingPort/health" -TimeoutSec 2 } catch { $health = $null }
        if ($health -and $health.status -eq 'ok' -and @($health.models) -contains $modelId -and $health.device -eq 'cpu') {
            $listener = Get-NetTCPConnection -LocalPort $EmbeddingPort -State Listen -ErrorAction SilentlyContinue
            $listeners = @($listener | Where-Object { $_.LocalAddress -eq '127.0.0.1' })
            if ($listeners.Count -ne 1 -or -not (Test-ProcessDescendsFrom ([int]$listeners[0].OwningProcess) $embeddingProcess.Id)) {
                throw '向量服务端口由其他进程持有，已拒绝使用。'
            }
            $embeddingOwnerId = [int]$listeners[0].OwningProcess
            $ready = $true
            break
        }
        Start-Sleep -Milliseconds 800
    }
    if (-not $ready) { throw "本地向量服务在 120 秒内未就绪，详细信息见 $errLog" }
    $env:RESEARCH_EMBEDDING_BASE_URL = "http://127.0.0.1:$EmbeddingPort/v1"
    $env:RESEARCH_EMBEDDING_MODEL = $modelId
    # A non-secret placeholder overrides any key in .env even in Windows PowerShell 5,
    # where setting an environment variable to an empty string removes it.
    $env:RESEARCH_EMBEDDING_API_KEY = 'local-unused'
    Write-Host "RAG 科研工作台即将启动：http://127.0.0.1:$Port （Ctrl+C 停止）"
    & $workbenchPython -m research_agent.cli --port $Port
    if ($LASTEXITCODE -ne 0) { throw '工作台启动失败，请查看上方错误。' }
} finally {
    [Environment]::SetEnvironmentVariable('RESEARCH_EMBEDDING_BASE_URL', $oldUrl, 'Process')
    [Environment]::SetEnvironmentVariable('RESEARCH_EMBEDDING_MODEL', $oldModel, 'Process')
    [Environment]::SetEnvironmentVariable('RESEARCH_EMBEDDING_API_KEY', $oldKey, 'Process')
    if ($embeddingProcess) {
        $embeddingProcess.Refresh()
        if (-not $embeddingProcess.HasExited -and $embeddingOwnerId -and $embeddingOwnerId -ne $embeddingProcess.Id -and (Test-ProcessDescendsFrom $embeddingOwnerId $embeddingProcess.Id)) {
            Stop-Process -Id $embeddingOwnerId -ErrorAction SilentlyContinue
            $embeddingProcess.Refresh()
        }
        if (-not $embeddingProcess.HasExited) {
            try {
                $embeddingProcess.Kill()
                $embeddingProcess.WaitForExit()
            } catch [System.InvalidOperationException] {
                # The launcher may exit immediately after its child stops.
            }
        }
    }
    Pop-Location
}
