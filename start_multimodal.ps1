param(
    [int]$Port = 8766,
    [int]$EmbeddingPort = 8910,
    [ValidateSet('auto', 'cuda', 'cpu')][string]$Device = 'auto',
    [switch]$SharedProcess
)
$ErrorActionPreference = 'Stop'
$projectRoot = $PSScriptRoot
. (Join-Path $projectRoot 'scripts\process_lineage.ps1')
$python = Join-Path $projectRoot '.venv-colsmol-gpu\Scripts\python.exe'
$embeddingPython = Join-Path $projectRoot '.venv-rag-gpu\Scripts\python.exe'
$embeddingDir = Join-Path $projectRoot 'models\multilingual-minilm-e8f8c211'
$embeddingModel = 'paraphrase-multilingual-MiniLM-L12-v2@e8f8c211-window126-stride110-mean-v1'
$modelDir = Join-Path $projectRoot 'models\siglip2-base-patch16-512-a89f5c50'
$adapterDir = Join-Path $projectRoot 'models\colsmol-500m-local-0aaa9726'
$baseDir = Join-Path $projectRoot 'models\colsmol-base-650243e9'
if ($Port -lt 1 -or $Port -gt 65535 -or $EmbeddingPort -lt 1 -or $EmbeddingPort -gt 65535 -or $Port -eq $EmbeddingPort) { throw '端口须为 1—65535，且工作台和向量服务不能使用相同端口。' }
if (-not (Test-Path -LiteralPath $python -PathType Leaf)) { throw '未找到多模态 Python 环境，请按文档创建。' }
if (-not $SharedProcess -and -not (Test-Path -LiteralPath $embeddingPython -PathType Leaf)) { throw '未找到文字向量服务 Python 环境。' }
if (-not (Test-Path -LiteralPath (Join-Path $embeddingDir 'model.safetensors') -PathType Leaf)) { throw '文字向量模型权重不存在；启动脚本不会自动下载。' }
if (-not (Test-Path -LiteralPath (Join-Path $modelDir 'model.safetensors') -PathType Leaf)) { throw '视觉模型权重不存在；启动脚本不会自动下载。' }
if (-not (Test-Path -LiteralPath (Join-Path $adapterDir 'adapter_model.safetensors') -PathType Leaf)) { throw '文档视觉模型适配器不存在。' }
if (-not (Test-Path -LiteralPath (Join-Path $baseDir 'model.safetensors') -PathType Leaf)) { throw '文档视觉模型基础权重不存在。' }
$occupied = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
if ($occupied) { throw "端口 $Port 已被占用；请指定其他端口，不会停止现有服务。" }
$occupiedEmbedding = Get-NetTCPConnection -LocalPort $EmbeddingPort -State Listen -ErrorAction SilentlyContinue
if ($occupiedEmbedding) { throw "本地向量服务端口 $EmbeddingPort 已被占用，请指定其他端口；不会停止现有服务。" }
$dataRoot = if (-not $env:RESEARCH_DATA_DIR) { Join-Path $projectRoot 'data' }
    elseif ([IO.Path]::IsPathRooted($env:RESEARCH_DATA_DIR)) { $env:RESEARCH_DATA_DIR }
    else { Join-Path $projectRoot $env:RESEARCH_DATA_DIR }
$logDirectory = Join-Path $dataRoot 'local-embedding-logs'
New-Item -ItemType Directory -Path $logDirectory -Force | Out-Null
$runId = [guid]::NewGuid().ToString('N')
$outLog = Join-Path $logDirectory "$runId.stdout.log"
$errLog = Join-Path $logDirectory "$runId.stderr.log"
$embeddingProcess = $null
$embeddingOwnerId = $null
$oldModel = [Environment]::GetEnvironmentVariable('RESEARCH_VISUAL_MODEL_DIR', 'Process')
$oldDevice = [Environment]::GetEnvironmentVariable('RESEARCH_VISUAL_DEVICE', 'Process')
$oldAdapter = [Environment]::GetEnvironmentVariable('RESEARCH_COLSMOL_ADAPTER_DIR', 'Process')
$oldBase = [Environment]::GetEnvironmentVariable('RESEARCH_COLSMOL_BASE_DIR', 'Process')
$oldEmbeddingUrl = [Environment]::GetEnvironmentVariable('RESEARCH_EMBEDDING_BASE_URL', 'Process')
$oldEmbeddingModel = [Environment]::GetEnvironmentVariable('RESEARCH_EMBEDDING_MODEL', 'Process')
$oldEmbeddingKey = [Environment]::GetEnvironmentVariable('RESEARCH_EMBEDDING_API_KEY', 'Process')
Push-Location -LiteralPath $projectRoot
try {
    $env:RESEARCH_VISUAL_MODEL_DIR = $modelDir
    $env:RESEARCH_VISUAL_DEVICE = $Device
    $env:RESEARCH_COLSMOL_ADAPTER_DIR = $adapterDir
    $env:RESEARCH_COLSMOL_BASE_DIR = $baseDir
    if ($SharedProcess) {
        & $python -m research_agent.cli --port $Port --local-embedding-dir $embeddingDir --embedding-port $EmbeddingPort
        if ($LASTEXITCODE -ne 0) { throw '本地多模态工作台启动失败。' }
        return
    }
    $arguments = @('-m', 'research_agent.local_embeddings', '--model-dir', ('"' + $embeddingDir + '"'), '--port', "$EmbeddingPort", '--threads', '4')
    $embeddingProcess = Start-Process -FilePath $embeddingPython -ArgumentList $arguments -WorkingDirectory $projectRoot -WindowStyle Hidden -RedirectStandardOutput $outLog -RedirectStandardError $errLog -PassThru
    Write-Host '正在加载本地文字向量模型，首次启动可能需要一些时间……'
    $ready = $false
    $deadline = [DateTime]::UtcNow.AddSeconds(120)
    while ([DateTime]::UtcNow -lt $deadline) {
        $embeddingProcess.Refresh()
        if ($embeddingProcess.HasExited) { throw "文字向量服务启动失败，详细信息见 $errLog" }
        try { $health = Invoke-RestMethod -Uri "http://127.0.0.1:$EmbeddingPort/health" -TimeoutSec 2 } catch { $health = $null }
        if ($health -and $health.status -eq 'ok' -and @($health.models) -contains $embeddingModel -and $health.device -eq 'cpu') {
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
    $env:RESEARCH_EMBEDDING_MODEL = $embeddingModel
    $env:RESEARCH_EMBEDDING_API_KEY = 'local-unused'
    Write-Host "RAG 科研工作台（多模态检索）：http://127.0.0.1:$Port （Ctrl+C 停止）"
    & $python -m research_agent.cli --port $Port
    if ($LASTEXITCODE -ne 0) { throw '工作台启动失败，请查看上方错误。' }
} finally {
    [Environment]::SetEnvironmentVariable('RESEARCH_VISUAL_MODEL_DIR', $oldModel, 'Process')
    [Environment]::SetEnvironmentVariable('RESEARCH_VISUAL_DEVICE', $oldDevice, 'Process')
    [Environment]::SetEnvironmentVariable('RESEARCH_COLSMOL_ADAPTER_DIR', $oldAdapter, 'Process')
    [Environment]::SetEnvironmentVariable('RESEARCH_COLSMOL_BASE_DIR', $oldBase, 'Process')
    [Environment]::SetEnvironmentVariable('RESEARCH_EMBEDDING_BASE_URL', $oldEmbeddingUrl, 'Process')
    [Environment]::SetEnvironmentVariable('RESEARCH_EMBEDDING_MODEL', $oldEmbeddingModel, 'Process')
    [Environment]::SetEnvironmentVariable('RESEARCH_EMBEDDING_API_KEY', $oldEmbeddingKey, 'Process')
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
