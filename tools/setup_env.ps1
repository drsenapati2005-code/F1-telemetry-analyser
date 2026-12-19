$ErrorActionPreference = "Continue"
$root = Split-Path -Parent $PSScriptRoot
$out = Join-Path $root "setup_out.txt"
Set-Location $root

$py = "C:\Users\drsof\AppData\Roaming\uv\python\cpython-3.14.7-windows-x86_64-none\python.exe"
"=== if py ok ===" | Out-File $out -Encoding UTF8
& $py -c "import sys; print(sys.executable)" 2>&1 | Out-File $out -Append -Encoding UTF8
"" | Out-File $out -Append -Encoding UTF8

"=== creating .venv ===" | Out-File $out -Append -Encoding UTF8
& $py -m venv .venv 2>&1 | Out-File $out -Append -Encoding UTF8
"" | Out-File $out -Append -Encoding UTF8

"=== installing into .venv ===" | Out-File $out -Append -Encoding UTF8
& "C:\Users\drsof\.local\bin\uv.exe" pip install --python ".venv\Scripts\python.exe" pandas numpy matplotlib fastf1 2>&1 | Out-File $out -Append -Encoding UTF8
"" | Out-File $out -Append -Encoding UTF8

"=== verify ===" | Out-File $out -Append -Encoding UTF8
& ".venv\Scripts\python.exe" -c "import pandas, numpy, matplotlib; print('pandas', pandas.__version__); print('numpy', numpy.__version__); print('matplotlib', matplotlib.__version__)" 2>&1 | Out-File $out -Append -Encoding UTF8
"=== done ===" | Out-File $out -Append -Encoding UTF8