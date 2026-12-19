$ErrorActionPreference = "Continue"
$root = Split-Path -Parent $PSScriptRoot
$out = Join-Path $root "probe_out.txt"
"=== python candidates ===" | Out-File $out -Encoding UTF8
$candidates = @(
    "C:\msys64\usr\bin\python.exe",
    "C:\msys64\ucrt64\bin\python.exe",
    "C:\msys64\mingw64\bin\python.exe",
    "C:\Python314\python.exe",
    "C:\Python313\python.exe",
    "C:\Python312\python.exe",
    "$env:LOCALAPPDATA\Programs\Python\Python313\python.exe",
    "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe",
    "$env:LOCALAPPDATA\Programs\Python\Python311\python.exe"
)
foreach ($c in $candidates) {
    if (Test-Path $c) { "FOUND $c" | Out-File $out -Append -Encoding UTF8 }
}
"=== path python ===" | Out-File $out -Append -Encoding UTF8
& cmd /c "where python 2>&1" | Out-File $out -Append -Encoding UTF8
"=== venv python tags ===" | Out-File $out -Append -Encoding UTF8
& "$root\venv\bin\python.exe" -c "import sys, platform, sysconfig; print(sys.version); print(platform.platform()); print(sysconfig.get_platform()); print(sys.implementation.cache_tag)" 2>&1 | Out-File $out -Append -Encoding UTF8
"=== uv ===" | Out-File $out -Append -Encoding UTF8
& cmd /c "where uv 2>&1" | Out-File $out -Append -Encoding UTF8
"=== done ===" | Out-File $out -Append -Encoding UTF8