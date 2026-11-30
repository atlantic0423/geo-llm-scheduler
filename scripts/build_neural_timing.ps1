param(
    [string]$Python = 'D:/Anaconda3/envs/study/python.exe',
    [string]$MSVC = 'D:/VSBuildTools/VC/Auxiliary/Build/vcvars64.bat',
    [string]$BuildDirectory = 'build/neural_timing'
)
$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
$build = Join-Path $repo $BuildDirectory
Push-Location $repo
try {
    $env:DISTUTILS_USE_SDK = '1'
    $env:MSSdk = '1'
    $script = Join-Path $PSScriptRoot 'build_neural_timing.py'
    $buildTemp = Join-Path $build 'temp'
    $line = 'call "{0}" && "{1}" -B "{2}" build_ext --build-lib "{3}" --build-temp "{4}"' -f $MSVC,$Python,$script,$build,$buildTemp
    cmd.exe /d /c $line
    if ($LASTEXITCODE -ne 0) { throw "Native build failed with exit code $LASTEXITCODE" }
} finally {
    Pop-Location
}
