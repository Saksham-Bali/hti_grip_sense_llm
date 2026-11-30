# GripSense-LLM testbed: one-time setup (Windows PowerShell).
#   powershell -ExecutionPolicy Bypass -File scripts\setup.ps1 -Conda   # Python in the conda env "gripsense"
#   powershell -ExecutionPolicy Bypass -File scripts\setup.ps1          # Python in .venv
# Installs the Python packages, installs the frontend packages, creates .env from .env.example.
param([switch]$Conda)
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
. (Join-Path $PSScriptRoot '_python.ps1')

function Find-Python {
    foreach ($candText in @('py -3.12', 'py -3.11', 'py -3.10', 'py -3', 'python', 'python3')) {
        $cand = $candText.Split(' ')
        $exe = $cand[0]
        $args_ = @()
        if ($cand.Length -gt 1) { $args_ = @($cand[1]) }
        if (-not (Get-Command $exe -ErrorAction SilentlyContinue)) { continue }
        try {
            $v = & $exe @args_ -c "import sys; print('%d.%d' % sys.version_info[:2])" 2>$null
        } catch { continue }
        if ($LASTEXITCODE -ne 0 -or -not $v) { continue }
        $parts = $v.Trim().Split('.')
        if ([int]$parts[0] -eq 3 -and [int]$parts[1] -ge 10) { return [pscustomobject]@{ Exe = $exe; Args = $args_; Version = $v.Trim() } }
    }
    return $null
}

Write-Host '== Python ==' -ForegroundColor Cyan
$venvPy = Join-Path $Root '.venv\Scripts\python.exe'
if ($Conda) {
    $venvPy = Get-CondaEnvPython
    if (-not $venvPy) {
        $condaExe = Get-CondaExe
        if (-not $condaExe) { Write-Host 'conda was not found. Open an Anaconda/Miniconda PowerShell and run this again.' -ForegroundColor Red; exit 1 }
        Write-Host "Creating conda env '$CondaEnvName' (Python 3.12, conda-forge): $condaExe"
        & $condaExe create -y -n $CondaEnvName -c conda-forge --override-channels python=3.12 pip
        if ($LASTEXITCODE -ne 0) { Write-Host 'conda create failed' -ForegroundColor Red; exit 1 }
        $venvPy = Get-CondaEnvPython
        if (-not $venvPy) { Write-Host "Created the env but could not find its python.exe; run: conda env list" -ForegroundColor Red; exit 1 }
    }
    Write-Host "Using conda env '$CondaEnvName': $venvPy"
} elseif (-not (Test-Path $venvPy)) {
    $py = Find-Python
    if (-not $py) {
        Write-Host 'Python 3.10 or newer was not found. Install it from https://www.python.org/downloads/ (tick "Add python.exe to PATH") and run this script again.' -ForegroundColor Red
        exit 1
    }
    $pyExe = $py.Exe
    $pyArgs = @($py.Args)
    Write-Host "Creating .venv with Python $($py.Version): $pyExe $($pyArgs -join ' ')"
    & $pyExe @pyArgs -m venv .venv
    if ($LASTEXITCODE -ne 0) { Write-Host 'Could not create .venv' -ForegroundColor Red; exit 1 }
}
& $venvPy -m pip install --upgrade pip
& $venvPy -m pip install -r backend\requirements.txt
if ($LASTEXITCODE -ne 0) { Write-Host 'pip install failed' -ForegroundColor Red; exit 1 }
& $venvPy -c "import pylsl, fastapi, openai, scipy, bleak; print('pylsl', pylsl.library_version(), 'OK')"
if ($LASTEXITCODE -ne 0) { Write-Host 'Python packages did not import' -ForegroundColor Red; exit 1 }

Write-Host '== Frontend ==' -ForegroundColor Cyan
# Portable Node.js shipped in tools\node is used when Node is not installed on this PC.
$PortableNode = Join-Path $Root 'tools\node'
if (-not (Get-Command node -ErrorAction SilentlyContinue) -and (Test-Path (Join-Path $PortableNode 'node.exe'))) {
    $env:PATH = "$PortableNode;$env:PATH"
    Write-Host "Using portable Node.js from tools\node"
}
if (-not (Get-Command node -ErrorAction SilentlyContinue)) {
    Write-Host 'Node.js was not found. Install Node 20 LTS or newer from https://nodejs.org/ and run this script again.' -ForegroundColor Red
    exit 1
}
Write-Host "node $(node --version)"
Push-Location frontend
npm install
$npmOk = $LASTEXITCODE -eq 0
if ($npmOk) {
    # Check that Vite and its native helpers load on this machine; if not, reinstall from scratch once.
    node node_modules/vite/bin/vite.js --version
    if ($LASTEXITCODE -ne 0) {
        Write-Host 'Vite did not load; reinstalling the frontend packages...' -ForegroundColor Yellow
        Remove-Item -Recurse -Force node_modules
        npm install
        node node_modules/vite/bin/vite.js --version
        $npmOk = $LASTEXITCODE -eq 0
    }
}
Pop-Location
if (-not $npmOk) { Write-Host 'npm install failed' -ForegroundColor Red; exit 1 }

Write-Host '== .env ==' -ForegroundColor Cyan
if (-not (Test-Path '.env')) {
    Copy-Item '.env.example' '.env'
    Write-Host 'Created .env from .env.example. Open it in a text editor and add the Groq API keys.'
} else {
    Write-Host '.env exists (not shown).'
}

New-Item -ItemType Directory -Force -Path 'data\sessions', 'data\webcam', 'logs' | Out-Null
Write-Host ''
Write-Host "Setup done. Python: $venvPy" -ForegroundColor Green
Write-Host "Run the tests with:  & '$venvPy' -m pytest backend" -ForegroundColor Green
Write-Host 'Start a session with:            powershell -ExecutionPolicy Bypass -File scripts\start.ps1' -ForegroundColor Green
