$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Venv = Join-Path $Root ".venv"
$PythonExe = Join-Path $Venv "Scripts\python.exe"
$KnightsExe = Join-Path $Venv "Scripts\knights.exe"

if (-not (Test-Path $KnightsExe)) {
    if (Get-Command py -ErrorAction SilentlyContinue) {
        & py -3.11 -m venv $Venv
    } else {
        & python -m venv $Venv
    }
    if ($LASTEXITCODE -ne 0) { throw "Could not create the Python 3.11 environment." }
    & $PythonExe -m pip install --upgrade pip
    if ($LASTEXITCODE -ne 0) { throw "Could not install pip." }
    $Wheel = Get-ChildItem (Join-Path $Root "wheels\*.whl") | Select-Object -First 1
    if ($null -eq $Wheel) { throw "The Knights Python wheel is missing." }
    & $PythonExe -m pip install $Wheel.FullName
    if ($LASTEXITCODE -ne 0) { throw "Could not install the Knights Python package." }
}

$env:KNIGHTS_EXECUTABLE = $KnightsExe
& (Join-Path $Root "knights-provider-ui.exe")
exit $LASTEXITCODE
