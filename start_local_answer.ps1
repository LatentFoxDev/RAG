param(
    [ValidateRange(1,65535)][int]$Port = 8765,
    [ValidateRange(1,65535)][int]$AnswerPort = 8894,
    [ValidateRange(1,65535)][int]$EmbeddingPort = 8910,
    [ValidateRange(4096,32768)][int]$Context = 32768,
    [ValidateSet('cpu','cuda','auto')][string]$RetrievalDevice = 'cpu',
    [ValidatePattern('^[a-z0-9][a-z0-9-]*$')][string]$Checkpoint = '2b',
    [switch]$Cpu,
    [switch]$SkipLocalEmbedding,
    [switch]$Multimodal
)
$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
if ($Checkpoint -eq '2b') {
    # 借用现有 llama.cpp 运行时，权重和视觉投影必须来自同一套 2B 模型。
    $assets = Join-Path $root 'models\local-vlm-generator'
    $weights = Join-Path $root 'models\qwen35-2b-eval'
    $model = Join-Path $weights 'Qwen3.5-2B-Q4_K_M.gguf'
    $vision = Join-Path $weights 'mmproj-BF16.gguf'
    $alias = 'Qwen3.5-2B'
    $manifest = @{
        default_backend = 'cuda'
        max_image_tokens = 1024
        prompt_profile = 'qwen2b'
        image_position = 'first'
    }
} else {
    $assetName = if ($Checkpoint -eq 'base') { 'local-vlm-generator' } else { "local-vlm-generator-$Checkpoint" }
    $assets = Join-Path $root "models\$assetName"
    $manifestFile = Join-Path $assets 'deployment-manifest.json'
    if (-not (Test-Path -LiteralPath $manifestFile -PathType Leaf)) { throw "缺少本地部署清单 $manifestFile" }
    $manifest = Get-Content -Raw -Encoding utf8 -LiteralPath $manifestFile | ConvertFrom-Json
    $model = Join-Path $assets 'generator.gguf'
    $vision = Join-Path $assets 'page-vision-bf16.gguf'
    $alias = 'qwen3.5-0.8b-rag-local'
}
if ($manifest.default_backend -notin @('cpu', 'vulkan', 'cuda') -or
    [int]$manifest.max_image_tokens -lt 128 -or [int]$manifest.max_image_tokens -gt 1024) {
    throw '本地部署清单中的运行时或图像预算无效。'
}
$limitedGpu = $false
if ($Multimodal -and (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) {
    $memory = nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | Select-Object -First 1
    $limitedGpu = $memory -match '^\d+$' -and [int]$memory -lt 6144
    if ($limitedGpu -and [int]$memory -ge 3200 -and -not $PSBoundParameters.ContainsKey('RetrievalDevice')) {
        $RetrievalDevice = 'cuda'
    }
}
$sharedGpu = $limitedGpu -and -not $Cpu -and $Checkpoint -eq '2b' -and [int]$memory -ge 3200
$flavor = if ($Cpu -or ($limitedGpu -and -not $sharedGpu)) { 'cpu' } else { $manifest.default_backend }
if (($flavor -eq 'cpu' -or $sharedGpu) -and $Checkpoint -eq '2b') {
    # 控制逐页编码和复核的耗时，原始 PDF 保持不变。
    $manifest.max_image_tokens = 384
}
$runtime = Join-Path $assets "runtime\$flavor\llama-server.exe"
foreach ($file in @($runtime, $model, $vision)) {
    if (-not (Test-Path -LiteralPath $file -PathType Leaf)) { throw "缺少本地部署文件 $file" }
}
$embeddingPython = Join-Path $root '.venv-rag-gpu\Scripts\python.exe'
$embeddingWeights = Join-Path $root 'models\multilingual-minilm-e8f8c211\model.safetensors'
$localEmbedding = $false
if (-not $Multimodal -and -not $SkipLocalEmbedding -and
    (Test-Path -LiteralPath $embeddingWeights -PathType Leaf) -and
    (Test-Path -LiteralPath $embeddingPython -PathType Leaf)) {
    # 已有向量服务配置时沿用原设置，只读取是否已配置。
    $configured = & (Join-Path $root '.venv\Scripts\python.exe') -c "from research_agent.config import Settings; s=Settings(); print(int(bool(s.embedding_base_url or s.embedding_model)))"
    if ($LASTEXITCODE -ne 0) { throw '读取文字向量配置失败。' }
    $localEmbedding = $configured -eq '0'
}
$ports = if ($Multimodal -or $localEmbedding) { @($Port, $AnswerPort, $EmbeddingPort) } else { @($Port, $AnswerPort) }
if (($ports | Select-Object -Unique).Count -ne $ports.Count) { throw '工作台与各模型服务需要使用不同端口。' }
foreach ($listenPort in $ports) {
    if (Get-NetTCPConnection -LocalPort $listenPort -State Listen -ErrorAction SilentlyContinue) {
        throw "端口 $listenPort 已被占用，请指定其他端口。"
    }
}

$dataRoot = if (-not $env:RESEARCH_DATA_DIR) { Join-Path $root 'data' }
    elseif ([IO.Path]::IsPathRooted($env:RESEARCH_DATA_DIR)) { $env:RESEARCH_DATA_DIR }
    else { Join-Path $root $env:RESEARCH_DATA_DIR }
$logs = Join-Path $dataRoot 'local-answer-logs'
New-Item -ItemType Directory -Path $logs -Force | Out-Null
$id = [Guid]::NewGuid().ToString('N')
$stdout = Join-Path $logs "$id.stdout.log"
$stderr = Join-Path $logs "$id.stderr.log"
$oldBase = [Environment]::GetEnvironmentVariable('RESEARCH_LOCAL_ANSWER_BASE_URL', 'Process')
$oldName = [Environment]::GetEnvironmentVariable('RESEARCH_LOCAL_ANSWER_MODEL_NAME', 'Process')
$oldProfile = [Environment]::GetEnvironmentVariable('RESEARCH_LOCAL_ANSWER_PROFILE', 'Process')
$oldImagePosition = [Environment]::GetEnvironmentVariable('RESEARCH_LOCAL_ANSWER_IMAGE_POSITION', 'Process')
$reranker = Join-Path $root 'models\Qwen3-VL-Reranker-2B-4bd860ac'
$preparedReranker = Join-Path $root 'models\Qwen3-VL-Reranker-2B-nf4-workbench'
$hasPreparedReranker = Test-Path -LiteralPath (Join-Path $preparedReranker '.research-agent-quantized.json') -PathType Leaf
$rerankerDefaults = @{}
$oldReranker = @{}
if ($Multimodal -and -not (Test-Path -LiteralPath (Join-Path $root '.env')) -and
    -not $env:RESEARCH_MULTIMODAL_RERANKER_PATH -and -not $env:RESEARCH_MULTIMODAL_RERANKER_URL -and
    (Get-Command nvidia-smi -ErrorAction SilentlyContinue) -and
    ($hasPreparedReranker -or (Test-Path -LiteralPath (Join-Path $reranker '.research-agent-verified.json')))) {
    $rerankerDefaults = @{
        RESEARCH_MULTIMODAL_RERANKER_PATH = if ($hasPreparedReranker) { $preparedReranker } else { $reranker }
        RESEARCH_MULTIMODAL_RERANKER_DEVICE = 'cuda'
        RESEARCH_MULTIMODAL_RERANKER_QUANTIZATION = if ($hasPreparedReranker) { 'none' } else { 'nf4' }
    }
    if ($hasPreparedReranker -and -not $env:RESEARCH_MULTIMODAL_RERANKER_CANDIDATES) {
        $rerankerDefaults.RESEARCH_MULTIMODAL_RERANKER_CANDIDATES = '6'
    }
}
if ($Multimodal -and -not $env:RESEARCH_IMAGE_VISUAL_DEVICE) {
    $rerankerDefaults.RESEARCH_IMAGE_VISUAL_DEVICE = 'cpu'
}
$layers = if ($flavor -eq 'cpu') { '0' } else { '99' }
$arguments = @(
    '--model', ('"' + $model + '"'), '--mmproj', ('"' + $vision + '"'),
    '--host', '127.0.0.1', '--port', "$AnswerPort", '--alias', $alias,
    '--ctx-size', "$Context", '--parallel', '1', '--n-gpu-layers', $layers,
    '--image-max-tokens', "$($manifest.max_image_tokens)", '--cache-ram', '0'
)
if ($Checkpoint -eq '2b') { $arguments += @('--image-min-tokens', "$($manifest.max_image_tokens)") }
if ($sharedGpu) {
    $arguments += @('--sleep-idle-seconds','2','--threads','6','--threads-batch','6')
    $rerankerDefaults.RESEARCH_LOCAL_ANSWER_SHARE_GPU = 'true'
}
if ($flavor -eq 'cpu') {
    $arguments += @('--no-mmproj-offload', '--threads', '6', '--threads-batch', '6')
} elseif ($flavor -eq 'vulkan') {
    $discrete = & $runtime --list-devices | Select-String '^\s*(Vulkan\d+):\s*NVIDIA' | Select-Object -First 1
    if ($discrete) { $arguments += @('--device', $discrete.Matches[0].Groups[1].Value) }
} elseif ($flavor -eq 'cuda') {
    $cudaDevice = & $runtime --list-devices | Select-String '^\s*(CUDA\d+):' | Select-Object -First 1
    if (-not $cudaDevice) { throw '本机未检测到 CUDA 设备，可用 -Cpu 启动。' }
    $arguments += @('--device', $cudaDevice.Matches[0].Groups[1].Value)
}
$server = $null
try {
    $launchArgs = @{
        FilePath = $runtime
        ArgumentList = $arguments
        WorkingDirectory = $root
        WindowStyle = 'Hidden'
        RedirectStandardOutput = $stdout
        RedirectStandardError = $stderr
        PassThru = $true
    }
    $server = Start-Process @launchArgs
    $deadline = [DateTime]::UtcNow.AddSeconds(120)
    $ready = $false
    while ([DateTime]::UtcNow -lt $deadline) {
        $server.Refresh()
        if ($server.HasExited) { throw "本地回答模型未能启动，详见 $stderr" }
        try {
            $models = Invoke-RestMethod -Uri "http://127.0.0.1:$AnswerPort/v1/models" -TimeoutSec 2
            $ready = @($models.data.id) -contains $alias
        } catch { $ready = $false }
        if ($ready) {
            $listener = @(Get-NetTCPConnection -LocalPort $AnswerPort -State Listen |
                Where-Object { $_.LocalAddress -eq '127.0.0.1' })
            if ($listener.Count -ne 1 -or $listener[0].OwningProcess -ne $server.Id) {
                throw '回答端口由另一进程持有，请更换端口。'
            }
            break
        }
        Start-Sleep -Milliseconds 500
    }
    if (-not $ready) { throw "本地回答模型在 120 秒内未就绪，详见 $stderr" }
    $env:RESEARCH_LOCAL_ANSWER_BASE_URL = "http://127.0.0.1:$AnswerPort/v1"
    $env:RESEARCH_LOCAL_ANSWER_MODEL_NAME = $alias
    $env:RESEARCH_LOCAL_ANSWER_PROFILE = $manifest.prompt_profile
    $env:RESEARCH_LOCAL_ANSWER_IMAGE_POSITION = $manifest.image_position
    foreach ($key in $rerankerDefaults.Keys) {
        $oldReranker[$key] = [Environment]::GetEnvironmentVariable($key, 'Process')
        [Environment]::SetEnvironmentVariable($key, $rerankerDefaults[$key], 'Process')
    }
    Write-Host "本地回答模型 $alias 已就绪（$flavor），工作台地址为 http://127.0.0.1:$Port"
    if ($Multimodal) {
        & (Join-Path $root 'start_multimodal.ps1') -Port $Port -EmbeddingPort $EmbeddingPort -Device $RetrievalDevice -SharedProcess
    } elseif ($localEmbedding) {
        & (Join-Path $root 'start_with_local_embedding.ps1') -EmbeddingPython $embeddingPython -Port $Port -EmbeddingPort $EmbeddingPort -LongText
    } else {
        & (Join-Path $root 'start.ps1') -Port $Port -SkipLocalLaunch
    }
} finally {
    [Environment]::SetEnvironmentVariable('RESEARCH_LOCAL_ANSWER_BASE_URL', $oldBase, 'Process')
    [Environment]::SetEnvironmentVariable('RESEARCH_LOCAL_ANSWER_MODEL_NAME', $oldName, 'Process')
    [Environment]::SetEnvironmentVariable('RESEARCH_LOCAL_ANSWER_PROFILE', $oldProfile, 'Process')
    [Environment]::SetEnvironmentVariable('RESEARCH_LOCAL_ANSWER_IMAGE_POSITION', $oldImagePosition, 'Process')
    foreach ($key in $oldReranker.Keys) {
        [Environment]::SetEnvironmentVariable($key, $oldReranker[$key], 'Process')
    }
    if ($server) {
        $server.Refresh()
        if (-not $server.HasExited) {
            $server.Kill()
            $server.WaitForExit()
        }
    }
}
