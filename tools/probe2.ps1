$ErrorActionPreference = "Continue"
$root = Split-Path -Parent $PSScriptRoot
$out = Join-Path $root "probe2_out.txt"
$uv = "C:\Users\drsof\.local\bin\uv.exe"
"=== uv version ===" | Out-File $out -Encoding UTF8
& $uv --version 2>&1 | Out-File $out -Append -Encoding UTF8
"=== uv python list ===" | Out-File $out -Append -Encoding UTF8
& $uv python list 2>&1 | Out-File $out -Append -Encoding UTF8
"=== existing venv site-packages ===" | Out-File $out -Append -Encoding UTF8
Get-ChildItem "$root\venv\lib" -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Name | Out-File $out -Append -Encoding UTF8
"=== done ===" | Out-File $out -Append -Encoding UTF8