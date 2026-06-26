# Diagnose Python/venv setup for quant-hack-mp
$ErrorActionPreference = "SilentlyContinue"
$Root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$LogPath = Join-Path $Root "debug-203fed.log"
$VenvActivate = Join-Path $Root ".venv\Scripts\Activate.ps1"
$VenvPython = Join-Path $Root ".venv\Scripts\python.exe"

function Write-DebugLog {
    param([string]$HypothesisId, [string]$Location, [string]$Message, [hashtable]$Data)
    $entry = @{
        sessionId    = "203fed"
        runId        = "env-check"
        hypothesisId = $HypothesisId
        location     = $Location
        message      = $Message
        data         = $Data
        timestamp    = [DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds()
    } | ConvertTo-Json -Compress
    Add-Content -Path $LogPath -Value $entry -Encoding utf8
}

# #region agent log
$sessionPathBefore = ($env:Path -split ';' | Where-Object { $_ -match 'Python311' }) -join ';'
$userPath = [Environment]::GetEnvironmentVariable("Path", "User")
$machinePath = [Environment]::GetEnvironmentVariable("Path", "Machine")
$env:Path = "$machinePath;$userPath"
$sessionPathAfter = ($env:Path -split ';' | Where-Object { $_ -match 'Python311' }) -join ';'
Write-DebugLog "H4" "check_env.ps1:path_refresh" "refresh PATH from registry" @{
    python311InPathBefore = [bool]$sessionPathBefore
    python311InPathAfter  = [bool]$sessionPathAfter
    userPathHasPython311  = ($userPath -match 'Python311')
}
# #endregion

function Resolve-PythonExecutable {
    $candidates = @()

    $pyLauncher = Get-Command py -ErrorAction SilentlyContinue
    if ($pyLauncher) {
        $candidates += @{ Label = "py"; Path = $pyLauncher.Source; Args = @("-3.11") }
    }

    $pythonCmd = Get-Command python -ErrorAction SilentlyContinue
    if ($pythonCmd -and ($pythonCmd.Source -notmatch "WindowsApps")) {
        $candidates += @{ Label = "python"; Path = $pythonCmd.Source; Args = @() }
    }

    $known = Join-Path $env:LOCALAPPDATA "Programs\Python\Python311\python.exe"
    if (Test-Path $known) {
        $candidates += @{ Label = "known_path"; Path = $known; Args = @() }
    }

    foreach ($candidate in $candidates) {
        if ($candidate.Label -eq "py") {
            $version = (& $candidate.Path @($candidate.Args + "--version") 2>&1 | Out-String).Trim()
        } else {
            $version = (& $candidate.Path --version 2>&1 | Out-String).Trim()
        }
        if ($version -and ($version -notmatch "Microsoft Store") -and ($version -notmatch "not found")) {
            return @{
                Label   = $candidate.Label
                Path    = $candidate.Path
                Args    = $candidate.Args
                Version = $version
            }
        }
    }

    return $null
}

$resolved = Resolve-PythonExecutable
$venvExists = Test-Path $VenvActivate
$venvPythonExists = Test-Path $VenvPython

# #region agent log
$canActivate = $true
try {
    $null = [System.Management.Automation.Language.Parser]::ParseFile($VenvActivate, [ref]$null, [ref]$null)
    $policy = Get-ExecutionPolicy -Scope Process
    if ($policy -eq "Restricted" -or $policy -eq "AllSigned") {
        $canActivate = $false
    }
} catch {
    $canActivate = $false
}
Write-DebugLog "H5" "check_env.ps1:execution_policy" "powershell script policy probe" @{
    processPolicy = (Get-ExecutionPolicy -Scope Process)
    currentUserPolicy = (Get-ExecutionPolicy -Scope CurrentUser)
    localMachinePolicy = (Get-ExecutionPolicy -Scope LocalMachine)
    activateLikelyBlocked = (-not $canActivate) -or ((Get-ExecutionPolicy -Scope CurrentUser) -eq "Restricted")
    venvPythonExists = $venvPythonExists
}
# #endregion

Write-DebugLog "H1" "check_env.ps1:py" "py launcher probe" @{
    found = [bool](Get-Command py -ErrorAction SilentlyContinue)
}
Write-DebugLog "H2" "check_env.ps1:python" "python resolution" @{
    resolved = if ($resolved) { $resolved.Label } else { $null }
    version  = if ($resolved) { $resolved.Version } else { $null }
    path     = if ($resolved) { $resolved.Path } else { $null }
}
Write-DebugLog "H3" "check_env.ps1:venv" "venv activation script probe" @{
    venvExists   = $venvExists
    activatePath = $VenvActivate
}

Write-Host "=== quant-hack-mp environment check ==="
Write-Host ""

if (-not $resolved) {
    Write-Host "[FAIL] Python 3.11 not usable in this shell."
    Write-Host ""
    Write-Host "Install Python 3.11+ first:"
    Write-Host "  winget install Python.Python.3.11"
    Write-Host ""
    Write-Host "If winget says already installed but python still fails:"
    Write-Host "  1. Close ALL PowerShell/Cursor terminals and open a new one"
    Write-Host "  2. Or run: py --version"
    Write-Host "  3. Or disable Store aliases: Settings > Apps > Advanced app settings > App execution aliases > turn OFF python.exe and python3.exe"
    Write-DebugLog "H2" "check_env.ps1:result" "python missing" @{ action = "install_or_refresh_path" }
    exit 1
}

Write-Host "[OK]   $($resolved.Version)"
Write-Host "       via: $($resolved.Label) -> $($resolved.Path)"

if (-not $venvExists) {
    Write-Host "[FAIL] .venv not found."
    if ($resolved.Label -eq "py") {
        Write-Host "Create it with:"
        Write-Host "  py -3.11 -m venv .venv"
    } else {
        Write-Host "Create it with:"
        Write-Host "  `"$($resolved.Path)`" -m venv .venv"
    }
    Write-DebugLog "H3" "check_env.ps1:result" "venv missing" @{ action = "create_venv"; pythonLabel = $resolved.Label }
    exit 2
}

Write-Host "[OK]   .venv exists"
Write-Host ""

if ((Get-ExecutionPolicy -Scope CurrentUser) -eq "Restricted" -or (Get-ExecutionPolicy -Scope Process) -eq "Restricted") {
    Write-Host "[WARN] PowerShell blocks Activate.ps1 on this machine."
    Write-Host "       Skip activation and use the venv python directly:"
    Write-Host ""
    Write-Host "  .\.venv\Scripts\python.exe scripts/extract_data.py --build-cache"
    Write-Host "  .\.venv\Scripts\python.exe scripts/run_backtest.py"
    Write-Host ""
    Write-Host "Or allow scripts for this terminal only:"
    Write-Host "  Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass"
    Write-Host "  .\.venv\Scripts\Activate.ps1"
    Write-DebugLog "H5" "check_env.ps1:result" "environment ready use venv python" @{ action = "use_venv_python_direct" }
    exit 0
}

Write-Host "Next commands (Option A - no activation needed):"
Write-Host "  .\.venv\Scripts\python.exe scripts/extract_data.py --build-cache"
Write-Host "  .\.venv\Scripts\python.exe scripts/run_backtest.py"
Write-Host ""
Write-Host "Next commands (Option B - activate first):"
Write-Host "  Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass"
Write-Host "  .\.venv\Scripts\Activate.ps1"
Write-Host "  pip install -r requirements-windows.txt"
Write-Host "  pip install -e ."
Write-DebugLog "H3" "check_env.ps1:result" "environment ready" @{ action = "use_venv_python_or_activate" }
exit 0
