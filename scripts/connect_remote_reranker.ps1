param(
    [Parameter(Mandatory = $true)][string]$ServerName,
    [Parameter(Mandatory = $true)][ValidateRange(1, 65535)][int]$SshPort,
    [string]$ServerUser = 'root',
    [ValidateRange(1, 65535)][int]$LocalPort = 18894,
    [ValidateRange(1, 65535)][int]$RemotePort = 18894
)

$ErrorActionPreference = 'Stop'
if ($ServerName -notmatch '^[a-zA-Z0-9.-]+$' -or $ServerUser -notmatch '^[a-zA-Z0-9_.-]+$') {
    throw '服务器地址或用户名格式无效。'
}
$occupied = Get-NetTCPConnection -LocalPort $LocalPort -State Listen -ErrorAction SilentlyContinue
if ($occupied) {
    throw "本机端口 $LocalPort 已被占用；请确认隧道是否已连接，或选择其他端口。"
}
Write-Host '请输入服务器登录密码。保持此窗口打开，关闭窗口会断开远程重排隧道。'
$forward = "127.0.0.1:${LocalPort}:127.0.0.1:${RemotePort}"
& ssh.exe -N -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=3 `
    -L $forward -p "$SshPort" "${ServerUser}@${ServerName}"
if ($LASTEXITCODE -ne 0) { throw 'SSH 隧道未能建立或已断开，请检查节点和登录信息。' }
