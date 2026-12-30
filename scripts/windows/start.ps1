<#
.SYNOPSIS
  Start llama-server, claude-proxy, LiteLLM and the dashboard in the background.

.DESCRIPTION
  Windows counterpart of `make start` (which loads launchd plists on macOS).
  Each service runs hidden with stdout/stderr in .logs\ and a pid file, so
  stop.ps1 can stop exactly what this script started. Services already
  answering on their port are left alone.

  Cold start of the Qwen4 model maps ~20 GB from SSD and can take a few
  minutes; the script waits up to -LoadTimeoutSec for llama-server /health.
#>
[CmdletBinding()]
param(
    [int]$LoadTimeoutSec = 600,
    [switch]$NoLlama
)

. (Join-Path $PSScriptRoot 'common.ps1')

if (-not (Test-Path $DetectedEnv)) { throw "config\detected.env missing; run scripts\windows\install.ps1 first" }
if (-not (Test-Path $VenvPython)) { throw ".venvs\litellm missing; run scripts\windows\install.ps1 first" }
$cfg = Read-EnvFile $DetectedEnv
$rendered = Join-Path $ConfigDir 'litellm-config.rendered.yaml'
if (-not (Test-Path $rendered)) { throw "config\litellm-config.rendered.yaml missing; run scripts\windows\install.ps1" }

New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$env:PYTHONPATH = $RepoRoot
# Redirected output defaults to the ANSI code page (cp1252 on US Windows),
# where LiteLLM's Unicode startup banner raises UnicodeEncodeError and exits.
$env:PYTHONUTF8 = '1'
foreach ($k in @('CLAUDE_AUTH_MODE')) { if ($cfg.Contains($k)) { Set-Item "env:$k" $cfg[$k] } }

function Invoke-BackgroundService([string]$Name, [string]$Exe, [string[]]$ArgList, [string]$HealthUrl) {
    if ($HealthUrl -and (Test-HttpOk $HealthUrl)) {
        Write-Step "$Name already running"
        return
    }
    $out = Join-Path $LogDir "$Name.out.log"
    $err = Join-Path $LogDir "$Name.err.log"
    $p = Start-Process -FilePath $Exe -ArgumentList (Format-ArgumentList $ArgList) `
        -WorkingDirectory $RepoRoot -WindowStyle Hidden -PassThru `
        -RedirectStandardOutput $out -RedirectStandardError $err
    Set-Content -LiteralPath (Join-Path $LogDir "$Name.pid") -Value $p.Id
    Write-Step "started $Name (pid $($p.Id)); logs: $err"
}

function Wait-Http([string]$Name, [string]$Url, [int]$TimeoutSec) {
    $deadline = (Get-Date).AddSeconds($TimeoutSec)
    while ((Get-Date) -lt $deadline) {
        if (Test-HttpOk $Url) { Write-Step "$Name is up"; return $true }
        Start-Sleep -Seconds 3
    }
    Write-Warn2 "$Name did not answer $Url within $TimeoutSec s; check .logs\$Name.err.log"
    return $false
}

if ($cfg['LOCAL_BACKEND'] -eq 'llamacpp' -and -not $NoLlama) {
    $json = & $VenvPython -m router.llamacpp_backend --print-json
    if ($LASTEXITCODE -ne 0) { throw 'could not build llama-server command (is LOCAL_MODEL_FILE set in detected.env?)' }
    # Assign before use: in Windows PowerShell 5.1, ConvertFrom-Json emits an
    # array as one object, so @($json | ConvertFrom-Json) would nest it.
    $argv = ConvertFrom-Json $json
    $port = $cfg['LLAMACPP_PORT']
    Invoke-BackgroundService 'llama-server' $argv[0] $argv[1..($argv.Count - 1)] "http://127.0.0.1:$port/health"
    [void](Wait-Http 'llama-server' "http://127.0.0.1:$port/health" $LoadTimeoutSec)
}

$proxyPort = $cfg['CLAUDE_PROXY_PORT']
Invoke-BackgroundService 'claude-proxy' $VenvPython @((Join-Path $RepoRoot 'claude_proxy\server.py'), '--host', '127.0.0.1', '--port', $proxyPort) "http://127.0.0.1:$proxyPort/health"

$litellmPort = $cfg['LITELLM_PORT']
Invoke-BackgroundService 'litellm' $VenvPython @((Join-Path $RepoRoot 'scripts\run_litellm.py'), '--config', $rendered, '--host', '127.0.0.1', '--port', $litellmPort) "http://127.0.0.1:$litellmPort/health/liveliness"

$dashPort = $cfg['DASHBOARD_PORT']
Invoke-BackgroundService 'dashboard' $VenvPython @('-m', 'uvicorn', 'dashboard.app:app', '--host', '127.0.0.1', '--port', $dashPort) "http://127.0.0.1:$dashPort/"

[void](Wait-Http 'litellm' "http://127.0.0.1:$litellmPort/health/liveliness" 120)
Write-Step "Point Cursor/Cline at http://127.0.0.1:$litellmPort/v1 with model hybrid-auto (or gpt-hybrid-auto in Cursor)."
