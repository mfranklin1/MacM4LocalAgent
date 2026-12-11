<#
.SYNOPSIS
  Show which services are up, plus a one-line local model smoke test.

.PARAMETER Smoke
  Also send a tiny prompt to local-fast through LiteLLM and print tok/s.
#>
[CmdletBinding()]
param([switch]$Smoke)

. (Join-Path $PSScriptRoot 'common.ps1')

$cfg = Read-EnvFile $DetectedEnv
$checks = @(
    @{ Name = 'llama-server'; Url = "http://127.0.0.1:$($cfg['LLAMACPP_PORT'])/health" },
    @{ Name = 'litellm';      Url = "http://127.0.0.1:$($cfg['LITELLM_PORT'])/health/liveliness" },
    @{ Name = 'claude-proxy'; Url = "http://127.0.0.1:$($cfg['CLAUDE_PROXY_PORT'])/health" },
    @{ Name = 'dashboard';    Url = "http://127.0.0.1:$($cfg['DASHBOARD_PORT'])/" }
)
foreach ($c in $checks) {
    $state = 'DOWN'
    if (Test-HttpOk $c.Url) { $state = 'UP' }
    '{0,-13} {1,-5} {2}' -f $c.Name, $state, $c.Url
}
Write-Host ''
Write-Host "model: $($cfg['LOCAL_MODEL_ID']) $($cfg['LOCAL_MODEL_QUANT'])  ctx=$($cfg['LOCAL_LONG_CTX'])  gpu=$($cfg['GPU_NAME'])"

if ($Smoke) {
    $body = @{
        model    = 'local-fast'
        messages = @(@{ role = 'user'; content = 'Reply with the single word: ready' })
        max_tokens = 16
    } | ConvertTo-Json -Depth 5
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    $r = Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:$($cfg['LITELLM_PORT'])/v1/chat/completions" `
        -ContentType 'application/json' -Body $body -TimeoutSec 300
    $sw.Stop()
    $out = $r.usage.completion_tokens
    Write-Host ("local-fast replied '{0}' ({1} tokens in {2:N1} s)" -f $r.choices[0].message.content.Trim(), $out, $sw.Elapsed.TotalSeconds)
}
