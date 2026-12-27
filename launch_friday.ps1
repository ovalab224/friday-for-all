# ==============================================================================
# Launches llama-server (local GGUF) + Friday main.py (--web Chat & Voice) cleanly.
# Pressing Ctrl+C stops Friday and shuts down any llama-server started here.
# ==============================================================================

$ErrorActionPreference = "Stop"

$RepoRoot       = $PSScriptRoot
$PortableBinDir = Join-Path $RepoRoot "model\bin"
$PortableServer = Join-Path $PortableBinDir "llama-server.exe"
$ConvModelDir   = Join-Path $RepoRoot "model\conversation"
$SmolModelPath  = Join-Path $RepoRoot "model\smollm\SmolLM2-135M-Instruct-Q4_K_M.gguf"

# Server settings (tuned for 4 GB RAM dual-core CPU)
$LlamaHost      = "127.0.0.1"
$LlamaPort      = 8080
$ModelAlias     = "smollm2-135m"
$ContextSize    = 2048
$CpuThreads     = 2

# 1. Resolve Python executable (.venv if present, else system python)
$VenvPython = Join-Path $RepoRoot ".venv\Scripts\python.exe"
if (Test-Path $VenvPython) {
    $PythonExe = $VenvPython
} else {
    $PyCmd = Get-Command "python" -ErrorAction SilentlyContinue
    if ($PyCmd) {
        $PythonExe = $PyCmd.Source
    } else {
        Write-Error "Could not find Python executable (.venv or PATH)."
        exit 1
    }
}

# 2. Resolve optional local GGUF model (conversation override first, else SmolLM2-135M fallback)
$ModelPath = $null
if (Test-Path $ConvModelDir) {
    $CustomGguf = Get-ChildItem -Path $ConvModelDir -Filter "*.gguf" -ErrorAction SilentlyContinue |
        Sort-Object LastWriteTime -Descending |
        Select-Object -First 1
    if ($CustomGguf) {
        $ModelPath = $CustomGguf.FullName
        $ModelAlias = [System.IO.Path]::GetFileNameWithoutExtension($CustomGguf.Name)
    }
}
if (-not $ModelPath -and (Test-Path $SmolModelPath)) {
    $ModelPath = $SmolModelPath
}

# 3. Resolve optional llama-server binary
$LlamaExe     = $null
$LlamaWorkDir = $null
if (Test-Path $PortableServer) {
    $LlamaExe     = $PortableServer
    $LlamaWorkDir = $PortableBinDir
} else {
    $ServerCmd = Get-Command "llama-server" -ErrorAction SilentlyContinue
    if ($ServerCmd) {
        $LlamaExe     = $ServerCmd.Source
        $LlamaWorkDir = Split-Path -Parent $LlamaExe
    }
}

$LogOut         = Join-Path $env:TEMP "friday_llama_server.out.log"
$LogErr         = Join-Path $env:TEMP "friday_llama_server.err.log"
$HealthUrl      = "http://${LlamaHost}:${LlamaPort}/health"
$ServerProc     = $null
$StartedByUs    = $false
$UseLocalServer = $false

try {
    # Reuse already-healthy local llama-server if active
    $AlreadyHealthy = $false
    try {
        $Probe = Invoke-WebRequest -Uri $HealthUrl -UseBasicParsing -TimeoutSec 1 -ErrorAction Stop
        if ($Probe.StatusCode -eq 200) {
            $AlreadyHealthy = $true
        }
    } catch {
    }

    if ($AlreadyHealthy) {
        Write-Host "[1/2] Reusing running llama-server on http://${LlamaHost}:${LlamaPort}" -ForegroundColor Cyan
        $UseLocalServer = $true
    } elseif ($ModelPath -and $LlamaExe) {
        Write-Host "[1/3] Starting llama-server ($ModelAlias) on http://${LlamaHost}:${LlamaPort} ..." -ForegroundColor Cyan

        $LlamaArgs = @(
            "-m", "`"$ModelPath`"",
            "--host", $LlamaHost,
            "--port", "$LlamaPort",
            "-c", "$ContextSize",
            "-t", "$CpuThreads",
            "--parallel", "1",
            "-a", $ModelAlias
        )

        $ServerProc = Start-Process -FilePath $LlamaExe `
            -ArgumentList $LlamaArgs `
            -WorkingDirectory $LlamaWorkDir `
            -NoNewWindow `
            -PassThru `
            -RedirectStandardOutput $LogOut `
            -RedirectStandardError $LogErr
        $StartedByUs = $true

        Write-Host "[2/3] Waiting for local model to finish loading ..." -ForegroundColor Yellow
        $Ready = $false
        for ($i = 0; $i -lt 120; $i++) {
            if ($ServerProc.HasExited) {
                Write-Error "llama-server exited unexpectedly (code $($ServerProc.ExitCode)). Check $LogErr"
                exit 1
            }
            try {
                $Resp = Invoke-WebRequest -Uri $HealthUrl -UseBasicParsing -TimeoutSec 2 -ErrorAction Stop
                if ($Resp.StatusCode -eq 200) {
                    $Ready = $true
                    break
                }
            } catch {
            }
            Start-Sleep -Milliseconds 500
        }

        if (-not $Ready) {
            Write-Error "Timed out waiting for $HealthUrl. Check $LogErr"
            exit 1
        }
        $UseLocalServer = $true
    } else {
        $Missing = @()
        if (-not $ModelPath) { $Missing += "GGUF model ($SmolModelPath)" }
        if (-not $LlamaExe)  { $Missing += "llama-server.exe ($PortableServer or PATH)" }
        Write-Host "[Note] Optional local llama-server skipped; missing: $($Missing -join ', ')" -ForegroundColor Yellow
        Write-Host "       Continuing with main.py --web (cloud API key or add local model/bin later).`n" -ForegroundColor DarkGray
    }

    $MainArgs = @("main.py", "--web")
    if ($UseLocalServer) {
        Write-Host "[Ready] llama-server active! Launching F.R.I.D.A.Y. / J.A.R.V.I.S. (main.py --web) ..." -ForegroundColor Green
        $MainArgs += @(
            "--backend", "local_http",
            "--backend-url", "http://${LlamaHost}:${LlamaPort}/v1/chat/completions",
            "--backend-model", $ModelAlias
        )
    } else {
        Write-Host "[Ready] Launching F.R.I.D.A.Y. / J.A.R.V.I.S. (main.py --web) ..." -ForegroundColor Green
    }
    Write-Host "        Press Ctrl+C to stop Friday cleanly.`n" -ForegroundColor DarkGray
    $MainArgs += $args

    Push-Location $RepoRoot
    try {
        & $PythonExe @MainArgs
        $ExitCode = $LASTEXITCODE
    } finally {
        Pop-Location
    }
    exit $ExitCode
}
finally {
    if ($StartedByUs -and $ServerProc -and -not $ServerProc.HasExited) {
        Write-Host "`nStopping llama-server (PID $($ServerProc.Id)) ..." -ForegroundColor Cyan
        Stop-Process -Id $ServerProc.Id -Force -ErrorAction SilentlyContinue
        Write-Host "Clean shutdown complete." -ForegroundColor Green
    }
}
