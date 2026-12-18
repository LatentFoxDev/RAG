param([int]$Port = 8765, [switch]$SkipLocalLaunch)
$ErrorActionPreference = 'Stop'
$projectRoot = $PSScriptRoot
$pythonPath = Join-Path $projectRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $pythonPath)) {
    throw '请先运行 .\setup.ps1 创建项目专用环境。'
}
Push-Location -LiteralPath $projectRoot
try {
    if (-not $SkipLocalLaunch -and (Test-Path -LiteralPath 'models\qwen35-2b-eval' -PathType Container)) {
        # 尊重环境变量或 .env 中已指定的本地推理服务。
        $configured = & $pythonPath -c "from research_agent.config import Settings; print(int(bool(Settings().local_answer_base_url)))"
        if ($LASTEXITCODE -ne 0) { throw '读取工作台配置失败。' }
        if ($configured -eq '0') {
            $full = -not (Test-Path -LiteralPath '.env') -and
                -not $env:RESEARCH_EMBEDDING_BASE_URL -and -not $env:RESEARCH_EMBEDDING_MODEL -and
                (Test-Path -LiteralPath '.venv-colsmol-gpu\Scripts\python.exe') -and
                (Test-Path -LiteralPath 'models\multilingual-minilm-e8f8c211\model.safetensors') -and
                (Test-Path -LiteralPath 'models\colsmol-500m-local-0aaa9726\adapter_model.safetensors') -and
                (Test-Path -LiteralPath 'models\colsmol-base-650243e9\model.safetensors') -and
                (Test-Path -LiteralPath 'models\siglip2-base-patch16-512-a89f5c50\model.safetensors') -and
                (Test-Path -LiteralPath 'models\Qwen3-VL-Reranker-2B-nf4-workbench\.research-agent-quantized.json')
            & (Join-Path $projectRoot 'start_local_answer.ps1') -Port $Port -Multimodal:$full
            return
        }
    }
    Write-Host "RAG 科研工作台即将启动：http://127.0.0.1:$Port （Ctrl+C 停止）"
    & $pythonPath -m research_agent.cli --port $Port
    if ($LASTEXITCODE -ne 0) { throw '服务启动失败，请查看上方错误。' }
} finally {
    Pop-Location
}
