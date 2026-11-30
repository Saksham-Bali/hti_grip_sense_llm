# Which Python the testbed uses (dot-sourced by setup.ps1 and start.ps1). First match wins:
#   1. $env:GRIPSENSE_PYTHON (full path to a python.exe)
#   2. the conda env "gripsense" (created by: scripts\setup.ps1 -Conda), whether or not it is activated
#   3. .venv\Scripts\python.exe (created by: scripts\setup.ps1 without -Conda)
$CondaEnvName = 'gripsense'

function Get-CondaExe {
    if ($env:CONDA_EXE -and (Test-Path $env:CONDA_EXE)) { return $env:CONDA_EXE }
    foreach ($base in @("$env:USERPROFILE\miniconda3", "$env:USERPROFILE\anaconda3", "$env:LOCALAPPDATA\miniconda3",
                        "$env:LOCALAPPDATA\anaconda3", "$env:ProgramData\miniconda3", "$env:ProgramData\anaconda3")) {
        $exe = Join-Path $base 'Scripts\conda.exe'
        if (Test-Path $exe) { return $exe }
    }
    return $null
}

function Get-CondaEnvPython {
    if ($env:CONDA_DEFAULT_ENV -eq $CondaEnvName -and $env:CONDA_PREFIX) {
        $p = Join-Path $env:CONDA_PREFIX 'python.exe'
        if (Test-Path $p) { return $p }
    }
    $conda = Get-CondaExe
    $dirs = @()
    if ($conda) { $dirs += (Join-Path (Split-Path -Parent (Split-Path -Parent $conda)) "envs\$CondaEnvName") }
    $dirs += "$env:USERPROFILE\.conda\envs\$CondaEnvName"
    foreach ($d in $dirs) {
        $p = Join-Path $d 'python.exe'
        if (Test-Path $p) { return $p }
    }
    return $null
}

function Get-TestbedPython([string]$Root) {
    if ($env:GRIPSENSE_PYTHON -and (Test-Path $env:GRIPSENSE_PYTHON)) { return $env:GRIPSENSE_PYTHON }
    $c = Get-CondaEnvPython
    if ($c) { return $c }
    $v = Join-Path $Root '.venv\Scripts\python.exe'
    if (Test-Path $v) { return $v }
    return $null
}
