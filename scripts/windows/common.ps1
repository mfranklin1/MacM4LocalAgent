# Shared helpers for the Windows (llama.cpp) platform profile.
# Dot-source from the other scripts in this folder. Windows PowerShell 5.1
# compatible: no ternaries, no `??`, no `&&`.

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version 2.0

$script:RepoRoot   = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$script:ConfigDir  = Join-Path $RepoRoot 'config'
$script:DetectedEnv = Join-Path $ConfigDir 'detected.env'
$script:LogDir     = Join-Path $RepoRoot '.logs'
$script:Venv       = Join-Path $RepoRoot '.venvs\litellm'
$script:VenvPython = Join-Path $Venv 'Scripts\python.exe'

function Write-Step([string]$Message) { Write-Host "[macm4] $Message" -ForegroundColor Cyan }
function Write-Warn2([string]$Message) { Write-Host "[macm4] $Message" -ForegroundColor Yellow }

function Read-EnvFile([string]$Path) {
    $map = [ordered]@{}
    if (-not (Test-Path $Path)) { return $map }
    foreach ($raw in Get-Content -LiteralPath $Path) {
        $line = $raw.Trim()
        if ($line -eq '' -or $line.StartsWith('#') -or -not $line.Contains('=')) { continue }
        $idx = $line.IndexOf('=')
        $key = $line.Substring(0, $idx).Trim()
        $val = $line.Substring($idx + 1).Trim().Trim('"').Trim("'")
        $map[$key] = $val
    }
    return $map
}

function Write-Utf8NoBom([string]$Path, [string]$Text) {
    # PowerShell 5.1's -Encoding UTF8 writes a BOM, which the Python
    # detected.env readers would fold into the first key.
    [System.IO.File]::WriteAllText($Path, $Text, (New-Object System.Text.UTF8Encoding $false))
}

function Format-ArgumentList([string[]]$ArgList) {
    # Start-Process joins -ArgumentList with spaces and no quoting, which
    # breaks model paths under "C:\Users\First Last\...".
    $quoted = foreach ($a in $ArgList) {
        if ($a -match '[\s"]') { '"' + ($a -replace '"', '\"') + '"' } else { $a }
    }
    return ($quoted -join ' ')
}

function Test-HttpOk([string]$Url, [int]$TimeoutSec = 2) {
    try {
        $r = Invoke-WebRequest -Uri $Url -UseBasicParsing -TimeoutSec $TimeoutSec
        return ($r.StatusCode -ge 200 -and $r.StatusCode -lt 300)
    } catch {
        return $false
    }
}
