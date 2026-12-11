<#
.SYNOPSIS
  Stop the services started by start.ps1 (Windows counterpart of `make stop`).
#>
[CmdletBinding()]
param()

. (Join-Path $PSScriptRoot 'common.ps1')

foreach ($name in @('dashboard', 'litellm', 'claude-proxy', 'llama-server')) {
    $pidFile = Join-Path $LogDir "$name.pid"
    if (-not (Test-Path $pidFile)) { continue }
    $procId = [int](Get-Content -LiteralPath $pidFile | Select-Object -First 1)
    $proc = Get-Process -Id $procId -ErrorAction SilentlyContinue
    if ($proc) {
        # /T: a venv's python.exe is a launcher whose child is the real
        # interpreter; killing only the launcher would orphan the server.
        & taskkill.exe /PID $procId /T /F | Out-Null
        Write-Step "stopped $name (pid $procId)"
    }
    Remove-Item -LiteralPath $pidFile -Force
}
