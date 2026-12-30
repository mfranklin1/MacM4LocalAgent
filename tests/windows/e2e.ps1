<#
.SYNOPSIS
  End-to-end test of scripts\windows\*.ps1 on real Windows.

.DESCRIPTION
  Runs install.ps1, start.ps1, status.ps1 -Smoke and stop.ps1 the way a user
  does: Windows PowerShell 5.1, the default US text encoding (cp1252), and a
  model path with a space in it. A stub nvidia-smi reports the Surface Book 3's
  GTX 1650 Max-Q, so the installer takes the same branch as on that laptop:
  4 GB quant, CUDA build, small-GPU placement flags.

  CI machines have no NVIDIA GPU, so llama-server falls back to the CPU and a
  tiny stand-in model replaces Qwen4. GPU memory use and speed are not tested.

  Writes config\detected.env; meant for CI or a scratch checkout.
#>
[CmdletBinding()]
param(
    [string]$LlamaCppTag = 'b13810',
    [int]$LoadTimeoutSec = 180
)

$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$win = Join-Path $repo 'scripts\windows'
$work = Join-Path $env:TEMP 'macm4 e2e'
$quantDir = Join-Path $work 'Qwen4-35B-A3B-GGUF\UD-Q3_K_XL'

function Assert-That([bool]$Condition, [string]$What) {
    if (-not $Condition) { throw "FAILED: $What" }
    Write-Host "ok - $What" -ForegroundColor Green
}

function Invoke-Chat([string]$Model, [int]$MaxTokens) {
    $body = @{
        model      = $Model
        messages   = @(@{ role = 'user'; content = 'What is 2+2? Answer with just the number.' })
        max_tokens = $MaxTokens
    } | ConvertTo-Json -Depth 5
    Invoke-RestMethod -Method Post -Uri 'http://127.0.0.1:4000/v1/chat/completions' `
        -ContentType 'application/json' -Body $body -TimeoutSec 300
}

try {
    Assert-That ($PSVersionTable.PSVersion.Major -eq 5) "Windows PowerShell 5.1 (got $($PSVersionTable.PSVersion))"
    $acp = [System.Text.Encoding]::Default.CodePage
    Assert-That ($acp -eq 1252) "default ANSI code page is cp1252 (got $acp)"
    Assert-That (-not $env:PYTHONUTF8 -and -not $env:PYTHONIOENCODING) 'no Python encoding override in the environment'

    New-Item -ItemType Directory -Force -Path (Join-Path $work 'bin'), $quantDir | Out-Null
    Set-Content -Encoding Ascii -LiteralPath (Join-Path $work 'bin\nvidia-smi.cmd') `
        -Value '@echo NVIDIA GeForce GTX 1650 with Max-Q Design, 4096'
    $env:Path = (Join-Path $work 'bin') + ';' + $env:Path

    & (Join-Path $win 'install.ps1') -SkipModel -ModelDir $work -LlamaCppTag $LlamaCppTag
    & (Join-Path $repo '.venvs\litellm\Scripts\hf.exe') download Qwen/Qwen3-0.6B-GGUF Qwen3-0.6B-Q8_0.gguf --local-dir $quantDir
    if ($LASTEXITCODE -ne 0) { throw 'stand-in model download failed' }
    & (Join-Path $win 'install.ps1') -SkipModel -ModelDir $work -LlamaCppTag $LlamaCppTag

    . (Join-Path $win 'common.ps1')
    $cfg = Read-EnvFile $DetectedEnv
    Assert-That ($cfg['GPU_VRAM_MB'] -eq '4096') 'installer recorded 4096 MiB of VRAM'
    Assert-That ($cfg['LOCAL_MODEL_QUANT'] -eq 'UD-Q3_K_XL') 'installer picked UD-Q3_K_XL for the GTX 1650'
    Assert-That (Test-Path (Join-Path (Split-Path $cfg['LLAMACPP_BIN']) 'ggml-cuda.dll')) 'installer fetched the CUDA build'
    Assert-That ($cfg['LOCAL_MODEL_FILE'] -like '* *.gguf') 'model path contains a space'

    & (Join-Path $win 'start.ps1') -LoadTimeoutSec $LoadTimeoutSec

    Assert-That (Test-HttpOk 'http://127.0.0.1:8080/health' 5) 'llama-server is healthy'
    Assert-That (Test-HttpOk 'http://127.0.0.1:4000/health/liveliness' 5) 'LiteLLM is healthy'
    Assert-That (Test-HttpOk 'http://127.0.0.1:4002/health' 5) 'claude-proxy is healthy'
    Assert-That (Test-HttpOk 'http://127.0.0.1:4001/' 15) 'dashboard is healthy'

    $cmd = (Get-CimInstance Win32_Process -Filter "Name='llama-server.exe'" | Select-Object -First 1).CommandLine
    Write-Host "llama-server command line: $cmd"
    Assert-That ($cmd -match '--fit off --n-gpu-layers 99 --n-cpu-moe 40 --ubatch-size 256') 'small-GPU placement flags reached llama-server'
    Assert-That ($cmd -notmatch 'override-tensor') 'no tensor override that disables auto-fit'

    $fast = Invoke-Chat 'hybrid-auto' 64
    Assert-That ([bool]$fast.choices[0].message.content) 'hybrid-auto answered through llama-server'
    $long = Invoke-Chat 'local-long' 600
    Assert-That ($long.usage.completion_tokens -gt 0) 'local-long answered through llama-server'

    & (Join-Path $win 'status.ps1') -Smoke
    & (Join-Path $win 'stop.ps1')
    Start-Sleep -Seconds 3
    foreach ($port in 8080, 4000, 4001, 4002) {
        $open = Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue
        Assert-That (-not $open) "stop.ps1 freed port $port"
    }
    Write-Host 'PASS: Windows end-to-end' -ForegroundColor Green
} catch {
    Write-Host "ERROR: $_" -ForegroundColor Red
    foreach ($log in Get-ChildItem (Join-Path $repo '.logs\*.log') -ErrorAction SilentlyContinue) {
        Write-Host "----- $($log.Name) (last 40 lines)"
        Get-Content -LiteralPath $log.FullName -Tail 40 | Write-Host
    }
    throw
}
