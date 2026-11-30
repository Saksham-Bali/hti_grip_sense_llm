# GripSense-LLM testbed: start backend, mock sensors and the Vite dev server (Windows PowerShell).
#   powershell -ExecutionPolicy Bypass -File scripts\start.ps1 [-Protocol v4|v3] [-Fast] [-NoMockECG] [-NoMockGaze] [-Gazepoint] [-Movesense]
# -Protocol v4 (default): the redesigned study (backend\main_v4.py). -Protocol v3: the previous platform (backend\main.py), unchanged.
# -Fast: short timers for testing (v4 only; recorded in session_meta.json). Never use it with participants.
# -Gazepoint: also start backend\gazepoint_lsl.py (Gazepoint Control -> LSL) and do not simulate gaze.
# -Movesense: also start backend\movesense_lsl.py (Movesense ECG chest strap over Bluetooth -> LSL), no simulated ECG.
# Each process logs to logs\. Press Enter in this window to stop everything.
param(
    [ValidateSet('v4', 'v3')][string]$Protocol = 'v4',
    [switch]$Fast,
    [switch]$NoMockECG,
    [switch]$NoMockGaze,
    [switch]$Gazepoint,
    [switch]$Movesense
)
if ($Gazepoint) { $NoMockGaze = $true }
if ($Movesense) { $NoMockECG = $true }
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
. (Join-Path $PSScriptRoot '_python.ps1')

$venvPy = Get-TestbedPython $Root
if (-not $venvPy) { Write-Host 'No Python env yet. Run scripts\setup.ps1 -Conda first.' -ForegroundColor Red; exit 1 }
Write-Host "Python: $venvPy"
if (-not (Test-Path 'frontend\node_modules\vite\bin\vite.js')) { Write-Host 'Frontend packages missing. Run scripts\setup.ps1 first.' -ForegroundColor Red; exit 1 }
# Portable Node.js shipped in tools\node is used when Node is not installed on this PC.
$PortableNode = Join-Path $Root 'tools\node'
if (-not (Get-Command node -ErrorAction SilentlyContinue) -and (Test-Path (Join-Path $PortableNode 'node.exe'))) {
    $env:PATH = "$PortableNode;$env:PATH"
    Write-Host "Using portable Node.js from tools\node"
}
$node = (Get-Command node -ErrorAction SilentlyContinue)
if (-not $node) { Write-Host 'Node.js not found on PATH.' -ForegroundColor Red; exit 1 }

# Warn (without printing anything from .env) when there is no Groq key.
$hasKey = $false
if (Test-Path '.env') { $hasKey = [bool](Select-String -Path '.env' -Pattern '^\s*GROQ_API_KEY\s*=\s*\S+' -Quiet) }
if (-not $hasKey) {
    Write-Warning '.env has no GROQ_API_KEY: v4 uses its prepared (validated) replies for everything; v3 ordinary replies will be "Sorry, could you rephrase that?".'
}

foreach ($port in 8000, 5173) {
    $busy = Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue
    if ($busy) {
        Write-Host "Port $port is already in use (PID $($busy[0].OwningProcess)). Is the testbed already running? Close it first." -ForegroundColor Red
        exit 1
    }
}

New-Item -ItemType Directory -Force -Path 'logs', 'data\sessions' | Out-Null
$stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
$procs = @()

function Start-Logged($name, $file, $argList, $dir) {
    $out = Join-Path $Root "logs\${name}_$stamp.log"
    $err = Join-Path $Root "logs\${name}_$stamp.err.log"
    $p = Start-Process -FilePath $file -ArgumentList $argList -WorkingDirectory (Join-Path $Root $dir) `
        -RedirectStandardOutput $out -RedirectStandardError $err -PassThru -WindowStyle Hidden
    Write-Host ("  {0,-8} PID {1,-6} log: logs\{0}_{2}.log" -f $name, $p.Id, $stamp)
    return $p
}

Write-Host 'Starting:' -ForegroundColor Cyan
$env:PYTHONUNBUFFERED = '1'
$env:PYTHONIOENCODING = 'utf-8'
$backendScript = if ($Protocol -eq 'v3') { 'main.py' } else { 'main_v4.py' }
if ($Fast) { $env:GRIPSENSE_FAST = '1' } else { Remove-Item Env:GRIPSENSE_FAST -ErrorAction SilentlyContinue }
Write-Host "Protocol: $Protocol ($backendScript)$(if ($Fast) { ', FAST TEST TIMERS' })" -ForegroundColor Cyan
$procs += Start-Logged 'backend' $venvPy @('-u', $backendScript) 'backend'

$ok = $false
for ($i = 0; $i -lt 60; $i++) {
    Start-Sleep -Milliseconds 500
    try { Invoke-RestMethod -Uri 'http://127.0.0.1:8000/api/health' -TimeoutSec 2 | Out-Null; $ok = $true; break } catch { }
}
if (-not $ok) { Write-Host 'Backend did not start. See logs\backend_*.err.log' -ForegroundColor Red }

if ($Gazepoint) {
    $procs += Start-Logged 'gazepoint' $venvPy @('-u', 'gazepoint_lsl.py') 'backend'
}

if ($Movesense) {
    $procs += Start-Logged 'movesense' $venvPy @('-u', 'movesense_lsl.py') 'backend'
}

if (-not ($NoMockECG -and $NoMockGaze)) {
    $mockArgs = @('-u', 'mock_sensors.py')
    if ($NoMockECG) { $mockArgs += '--no-ecg' }
    if ($NoMockGaze) { $mockArgs += '--no-gaze' }
    $procs += Start-Logged 'mock' $venvPy $mockArgs 'backend'
} else {
    Write-Host '  (no mock sensors: using real devices)'
}

# SPEC-GAP: Vite is started as `node node_modules/vite/bin/vite.js` (not `npm run dev`) so stopping it does not leave a child node process.
$procs += Start-Logged 'vite' $node.Source @('node_modules/vite/bin/vite.js') 'frontend'
$ok = $false
for ($i = 0; $i -lt 60; $i++) {
    Start-Sleep -Milliseconds 500
    try { Invoke-WebRequest -Uri 'http://127.0.0.1:5173/' -UseBasicParsing -TimeoutSec 2 | Out-Null; $ok = $true; break } catch { }
}
if (-not $ok) { Write-Host 'Vite did not start. See logs\vite_*.err.log' -ForegroundColor Red }

$lan = (Get-NetIPAddress -AddressFamily IPv4 -ErrorAction SilentlyContinue |
        Where-Object { $_.IPAddress -notlike '127.*' -and $_.IPAddress -notlike '169.254.*' -and $_.PrefixOrigin -ne 'WellKnown' } |
        Select-Object -First 1).IPAddress

Start-Process 'http://localhost:5173/dashboard'
Start-Sleep -Milliseconds 800
Start-Process 'http://localhost:5173/'

Write-Host ''
Write-Host "GripSense-LLM testbed ($Protocol) is running." -ForegroundColor Green
Write-Host '  Participant page:  http://localhost:5173/'
Write-Host '  Dashboard:         http://localhost:5173/dashboard'
if ($lan) { Write-Host "  Dashboard (LAN):   http://${lan}:5173/dashboard" }
Write-Host '  Data folder:       data\sessions\'
Write-Host ''
Read-Host 'Press Enter to stop everything'

Write-Host 'Stopping...'
try { Invoke-RestMethod -Method Post -Uri 'http://127.0.0.1:8000/api/end_session' -TimeoutSec 10 | Out-Null } catch { }
Start-Sleep -Seconds 1
foreach ($p in $procs) {
    if ($p -and -not $p.HasExited) { & taskkill /PID $p.Id /T /F | Out-Null }
}
Write-Host 'Stopped.' -ForegroundColor Green
