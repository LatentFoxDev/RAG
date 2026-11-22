function Test-ProcessDescendsFrom([int]$CandidateId, [int]$AncestorId) {
    # Windows virtual-environment launchers can start a separate Python child.
    # Confirm ownership via the live parent chain; do not trust a port alone.
    $currentId = $CandidateId
    for ($i = 0; $i -lt 16 -and $currentId -gt 0; $i++) {
        if ($currentId -eq $AncestorId) { return $true }
        $process = Get-CimInstance -ClassName Win32_Process -Filter "ProcessId = $currentId" -ErrorAction SilentlyContinue
        if (-not $process -or $process.ParentProcessId -eq $currentId) { return $false }
        $currentId = [int]$process.ParentProcessId
    }
    return $false
}
