<#
.SYNOPSIS
  Install the hybrid local+cloud stack on Windows with Qwen4-35B-A3B on llama.cpp.

.DESCRIPTION
  Windows counterpart of `make install` for the Surface Book 3 profile
  (config/profiles/surface-book-3.env). Idempotent; safe to re-run.

    1. Detects RAM and the NVIDIA GPU, and picks the GGUF quant by VRAM.
    2. Writes config/detected.env from the profile plus detected values.
    3. Creates .venvs\litellm with uv and installs LiteLLM + deps.
    4. Downloads the newest llama.cpp Windows CUDA 12.4 build (b-tag).
    5. Downloads the Qwen4 GGUF shards from Hugging Face (~31-32 GB).
    6. Renders config/litellm-config.rendered.yaml.

  See docs/windows-surface-book.md for the model choice and expected speed.

.PARAMETER Quant
  Override the automatic quant choice (e.g. UD-Q3_K_XL, UD-IQ4_XS, UD-Q4_K_XL).

.PARAMETER ModelDir
  Where GGUF files go. Default: <repo>\models. Needs ~35 GB free on an SSD.

.PARAMETER SkipModel
  Skip the multi-GB model download (e.g. when re-running after a config change).

.PARAMETER PlatformProfile
  Profile under config/profiles (default: surface-book-3).

.PARAMETER LlamaCppTag
  Pin a llama.cpp build tag (e.g. b13146) instead of the newest one.
#>
[CmdletBinding()]
param(
    [string]$Quant = '',
    [string]$ModelDir = '',
    [string]$PlatformProfile = 'surface-book-3',
    [switch]$SkipModel,
    [string]$LlamaCppTag = ''
)

. (Join-Path $PSScriptRoot 'common.ps1')

$profilePath = Join-Path $ConfigDir "profiles\$PlatformProfile.env"
if (-not (Test-Path $profilePath)) { throw "Unknown profile '$PlatformProfile' ($profilePath not found)" }
$envMap = Read-EnvFile $profilePath

# Keep values from a previous run (manual tuning, downloaded model path)
# unless the profile is being changed.
$previous = Read-EnvFile $DetectedEnv
if ($previous.Contains('PLATFORM_PROFILE') -and $previous['PLATFORM_PROFILE'] -eq $envMap['PLATFORM_PROFILE']) {
    foreach ($k in @($previous.Keys)) { $envMap[$k] = $previous[$k] }
}

# ---- 1. Hardware ---------------------------------------------------------
$cs = Get-CimInstance Win32_ComputerSystem
$ramGb = [math]::Round($cs.TotalPhysicalMemory / 1GB)
$cpu = (Get-CimInstance Win32_Processor | Select-Object -First 1).Name.Trim()
$gpuName = ''
$vramMb = 0
$nvsmi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
if ($nvsmi) {
    $line = (& nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits | Select-Object -First 1)
    if ($line) {
        $parts = $line.Split(',')
        $gpuName = $parts[0].Trim()
        $vramMb = [int]$parts[1].Trim()
    }
}
Write-Step "CPU: $cpu"
Write-Step "RAM: $ramGb GB"
if ($gpuName) { Write-Step "GPU: $gpuName ($vramMb MiB)" } else { Write-Warn2 'No NVIDIA GPU found (nvidia-smi missing). Falling back to the CPU-only llama.cpp build; expect roughly half the speed.' }
if ($ramGb -lt 30) { Write-Warn2 "Only $ramGb GB RAM. Qwen4-35B-A3B needs ~20 GB resident plus Windows; use -Quant UD-Q2_K_XL or close other apps." }
if ($gpuName -and $gpuName -notmatch 'GTX 16') {
    Write-Warn2 "GPU '$gpuName' is not one this profile was sized for; the defaults may need tuning."
}

if (-not $Quant) {
    if ($envMap.Contains('LOCAL_MODEL_QUANT_PINNED') -and $envMap['LOCAL_MODEL_QUANT_PINNED'] -eq '1') {
        $Quant = $envMap['LOCAL_MODEL_QUANT']
    } elseif ($vramMb -ge 5800) {
        $Quant = 'UD-IQ4_XS'
    } else {
        $Quant = 'UD-Q3_K_XL'
    }
} else {
    $envMap['LOCAL_MODEL_QUANT_PINNED'] = '1'
}
Write-Step "Quant: $Quant"

if (-not $ModelDir) { $ModelDir = Join-Path $RepoRoot 'models' }
New-Item -ItemType Directory -Force -Path $ModelDir | Out-Null
$drive = (Get-Item $ModelDir).PSDrive
$freeGb = [math]::Round($drive.Free / 1GB)
if (-not $SkipModel -and $freeGb -lt 40) { Write-Warn2 "Only $freeGb GB free on $($drive.Name):. The model needs ~32 GB plus headroom." }

# ---- 2. Python env (uv) --------------------------------------------------
$uv = Get-Command uv -ErrorAction SilentlyContinue
if (-not $uv) {
    Write-Step 'Installing uv'
    powershell -NoProfile -ExecutionPolicy ByPass -Command 'irm https://astral.sh/uv/install.ps1 | iex'
    $env:Path = (Join-Path $env:USERPROFILE '.local\bin') + ';' + $env:Path
}
if (-not (Test-Path $VenvPython)) {
    Write-Step "Creating venv $Venv"
    & uv venv --python 3.12 $Venv
}
Write-Step 'Installing LiteLLM + deps'
& uv pip install --python $VenvPython --upgrade `
    'litellm[proxy]>=1.89,<1.90' 'anthropic>=0.40' 'tiktoken>=0.7' 'fastapi>=0.110' `
    'uvicorn>=0.30' 'httpx>=0.27' 'sqlite-utils>=3.36' 'jinja2>=3.1' 'pyyaml>=6.0' `
    'huggingface_hub[hf_xet]>=0.34'
if ($LASTEXITCODE -ne 0) { throw 'uv pip install failed' }

# ---- 3. llama.cpp --------------------------------------------------------
$buildRoot = Join-Path $RepoRoot '.build\llama.cpp'
New-Item -ItemType Directory -Force -Path $buildRoot | Out-Null
if (-not $LlamaCppTag) {
    # releases/latest points at an old v1.x entry without binaries; the
    # numbered b-tags carry the Windows CUDA archives.
    $rels = Invoke-RestMethod 'https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=20'
    $LlamaCppTag = ($rels | Where-Object { $_.tag_name -like 'b*' } | Select-Object -First 1).tag_name
}
$llamaDir = Join-Path $buildRoot $LlamaCppTag
$llamaBin = Join-Path $llamaDir 'llama-server.exe'
if (-not (Test-Path $llamaBin)) {
    $base = "https://github.com/ggml-org/llama.cpp/releases/download/$LlamaCppTag"
    if ($gpuName) {
        # CUDA 12.4 supports Turing (GTX 16xx, sm_75) with any 2024+ driver.
        $assets = @("llama-$LlamaCppTag-bin-win-cuda-12.4-x64.zip", 'cudart-llama-bin-win-cuda-12.4-x64.zip')
    } else {
        $assets = @("llama-$LlamaCppTag-bin-win-cpu-x64.zip")
    }
    New-Item -ItemType Directory -Force -Path $llamaDir | Out-Null
    foreach ($a in $assets) {
        $zip = Join-Path $env:TEMP $a
        Write-Step "Downloading $a"
        & curl.exe -L --fail -o $zip "$base/$a"
        if ($LASTEXITCODE -ne 0) { throw "download failed: $a" }
        Expand-Archive -Path $zip -DestinationPath $llamaDir -Force
    }
    if (-not (Test-Path $llamaBin)) {
        $found = Get-ChildItem -Path $llamaDir -Recurse -Filter 'llama-server.exe' | Select-Object -First 1
        if (-not $found) { throw "llama-server.exe not found under $llamaDir" }
        $llamaBin = $found.FullName
    }
}
Write-Step "llama.cpp: $LlamaCppTag ($llamaBin)"

# ---- 4. Model ------------------------------------------------------------
$repo = $envMap['LOCAL_MODEL_REPO']
$localRepoDir = Join-Path $ModelDir ($repo.Split('/')[-1])
$quantDir = Join-Path $localRepoDir $Quant
if (-not $SkipModel) {
    Write-Step "Downloading $repo $Quant to $localRepoDir (resumable; re-run on failure)"
    $hf = Join-Path $Venv 'Scripts\hf.exe'
    & $hf download $repo --include "$Quant/*" --local-dir $localRepoDir
    if ($LASTEXITCODE -ne 0) { throw 'model download failed; re-run install.ps1 to resume' }
}
$modelFile = ''
if (Test-Path $quantDir) {
    # Split GGUFs load from their first shard; the last shard is the engram.
    $ggufs = Get-ChildItem -Path $quantDir -Filter '*.gguf' | Where-Object { $_.Name -notlike 'mmproj*' } | Sort-Object Name
    $first = $ggufs | Where-Object { $_.Name -like '*-00001-of-*' } | Select-Object -First 1
    if (-not $first) { $first = $ggufs | Select-Object -First 1 }
    if ($first) { $modelFile = $first.FullName }
}
if (-not $modelFile) { Write-Warn2 "No GGUF found under $quantDir yet; LOCAL_MODEL_FILE left empty." }

# ---- 5. detected.env -----------------------------------------------------
$envMap['CHIP'] = $cpu
$envMap['ARCH'] = $env:PROCESSOR_ARCHITECTURE
$envMap['RAM_GB'] = "$ramGb"
$envMap['GPU_NAME'] = $gpuName
$envMap['GPU_VRAM_MB'] = "$vramMb"
$envMap['DISK_FREE_GB'] = "$freeGb"
$envMap['LOCAL_MODEL_QUANT'] = $Quant
$envMap['LOCAL_MODEL_FILE'] = $modelFile
$envMap['LLAMACPP_BIN'] = $llamaBin
$envMap['LLAMACPP_TAG'] = $LlamaCppTag

$stamp = (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ')
$lines = @("# Auto-generated by scripts/windows/install.ps1 on $stamp from config/profiles/$PlatformProfile.env.",
           '# Re-running install.ps1 keeps your edits to this file.')
foreach ($k in $envMap.Keys) {
    $v = [string]$envMap[$k]
    if ($v -match '^-?\d+$') { $lines += "$k=$v" } else { $lines += "$k=`"$v`"" }
}
Write-Utf8NoBom $DetectedEnv (($lines -join "`n") + "`n")
Write-Step "Wrote $DetectedEnv"

# ---- 6. LiteLLM config ---------------------------------------------------
# LiteLLM resolves `router.route_by_size` relative to the config file, so
# config\router and config\cost must point at the real packages. Git on
# Windows checks the repo's symlinks out as small text files; replace them
# with directory junctions (no admin rights needed).
foreach ($name in @('router', 'cost')) {
    $link = Join-Path $ConfigDir $name
    $item = Get-Item -LiteralPath $link -Force -ErrorAction SilentlyContinue
    if ($item -and -not $item.PSIsContainer) {
        Remove-Item -LiteralPath $link -Force
        $item = $null
        & git -C $RepoRoot update-index --assume-unchanged "config/$name" 2>$null
    }
    if (-not $item) {
        New-Item -ItemType Junction -Path $link -Target (Join-Path $RepoRoot $name) | Out-Null
    }
}
& $VenvPython (Join-Path $RepoRoot 'scripts\render_litellm_config.py')
if ($LASTEXITCODE -ne 0) { throw 'config render failed' }
$env:PYTHONPATH = $RepoRoot
# No double quotes in the code: Windows PowerShell 5.1 strips them from
# native-command arguments.
& $VenvPython -c 'from router.route_by_size import proxy_handler_instance'
if ($LASTEXITCODE -ne 0) { throw 'router import failed' }

Write-Host ''
Write-Step 'Install complete. Next: scripts\windows\start.ps1, then scripts\windows\status.ps1'
